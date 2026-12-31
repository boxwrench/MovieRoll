"""Usage: radiance_race.py race.so. Build race.so from radiance_shim.hip with Radiance's libr4d, abi and kernelcommon on the include path."""
import sys,torch,time,ctypes,comfy_kitchen as ck
L=ctypes.CDLL(sys.argv[1]); G='cuda';H=16;N=1620
p=lambda t:ctypes.c_void_p(None if t is None else t.data_ptr())
def go(n,f,ref=None):
    y=f();torch.cuda.synchronize();ts=[]
    for _ in range(8):
        torch.cuda.synchronize();s=time.perf_counter();y=f();torch.cuda.synchronize();ts.append(time.perf_counter()-s)
    e='' if ref is None else '  error %.2f%%'%(100*((y.float()-ref).norm()/ref.norm()).item())
    print(f'  {n:34s}{sorted(ts)[4]*1e3:8.2f} ms{e}',flush=True);return y
torch.manual_seed(0)
for T,K in((13*N,18*N),(21*N,26*N)):
    # smooth low-rank keys plus noise, so scores have structure
    b=torch.randn(64,H,128,device=G);mk=lambda n:(torch.einsum('nm,mhd->nhd',torch.randn(n,64,device=G)*.12,b)+.5*torch.randn(n,H,128,device=G))
    q,k,v=(mk(n).bfloat16().contiguous() for n in(T,K,K)); print('queries',T,'keys',K)
    ref=torch.cat([torch.nn.functional.scaled_dot_product_attention(*(a.float().transpose(0,1)[None] for a in(x,k,v)))[0].transpose(0,1) for x in q.split(2048)])
    cu=torch.tensor([0,T],dtype=torch.int32,device=G);cc=torch.tensor([0,K],dtype=torch.int32,device=G);st=ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    def r4(m):
        o=torch.empty_like(q);k8=ks=vs=None;vv=v
        if m>0:
            ks=(k.abs().amax(-1).float()/127);ks=torch.where(ks>0,ks,1.);k8=(k/ks[...,None]).round().clamp(-127,127).to(torch.int8)
        if m>1:
            vs=v.abs().amax(0).float()/448;vv=(v/vs).clamp(-448,448).to(torch.float8_e4m3fn)
        e=L.race(p(q),p(k),p(k8),p(ks),p(vv),p(vs),p(o),p(cu),p(cc),T,H,st);assert e==0,e
        r4.keep=(k8,ks,vs,vv);return o
    go('comfy-kitchen INT8 (current)',lambda:ck.int8_attention(*(a.transpose(0,1)[None].contiguous() for a in(q,k,v)))[0].transpose(0,1),ref)
    go('Radiance BF16',lambda:r4(0),ref);go('Radiance INT8 scores',lambda:r4(1),ref);go('Radiance INT8 scores + FP8 values',lambda:r4(2),ref)
