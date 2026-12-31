"""Time comfy-kitchen kernels against MovieRoll's current ones. Real INT8 weights, synthetic activations. Changes nothing."""
import time,statistics,torch,torch.nn.functional as F,comfy_kitchen as ck
from safetensors import safe_open
from movieroll.models.transformers.modules.triton_kernels import fused_int8 as f
from movieroll.models.autoencoders.streaming_kernels import _implicit,FMT
G='cuda'; torch.manual_seed(0)
def ms(fn,n=9):
    fn();fn();t=[]
    for _ in range(n):
        torch.cuda.synchronize();s=time.perf_counter();fn();torch.cuda.synchronize();t.append((time.perf_counter()-s)*1e3)
    return statistics.median(t)
rel=lambda a,b:((a.float()-b.float()).norm()/b.float().norm()).item()
def go(name,fn,ref=None):
    try:
        y=fn(); e='' if ref is None else ' err %.2e finite %s'%(rel(y.reshape(ref.shape),ref),bool(torch.isfinite(y).all())); del y
        t=ms(fn); print(f'  {name:26s}{t:8.2f} ms{e}',flush=True); return t
    except Exception as x: print(f'  {name:26s} FAILED {type(x).__name__}: {str(x)[:220]}',flush=True)
hip=[b for b,v in ck.list_backends().items() if v['available']]; print('backends',hip)
print('hip caps',[c for c in ck.list_backends()['hip']['capabilities'] if any(k in c for k in('linear','conv3d','attn','attention'))])
M=21*1620; tot={}
with torch.inference_mode(), safe_open('ckpts/movieroll/distilled/t2v-int8/model.safetensors',framework='pt') as d:
    for L in ('img_attn_qkv','img_attn_proj','img_mlp.fc1','img_mlp.fc2'):
        p='double_blocks.0.'+L+'.'; w=d.get_tensor(p+'weight'); n,k=w.shape
        l=f.INT8Linear(k,n,bias=p+'bias' in d.keys(),device=G,dtype=torch.bfloat16)
        for a,b in l.named_parameters(): b.copy_(d.get_tensor(p+a))
        x=torch.randn(1,M,k,device=G,dtype=torch.bfloat16)
        W=(l.weight.float()*l.weight_scale[:,None]); Wb=W.bfloat16()
        ref=torch.cat([F.linear(c.float(),W,None if l.bias is None else l.bias.float()) for c in x.split(6000,1)],1).bfloat16()
        print(L,k,'->',n,'rows',M)
        q,s=f.quantize_rowwise(x[0])
        r={'now':go('current INT8 (all)',lambda:l(x),ref),
           'quant':go('  of which quantize',lambda:f.quantize_rowwise(x[0])[0]),
           'ck':go('comfy-kitchen INT8',lambda:ck.int8_linear(x,l.weight,l.weight_scale[:,None],l.bias,torch.bfloat16),ref),
           'bf16':go('BF16 torch',lambda:F.linear(x,Wb,l.bias),ref)}
        for a,b in r.items():
            if b: tot[a]=tot.get(a,0)+b
        del x,ref,W,Wb,q,s,l; torch.cuda.empty_cache()
    print('TOTAL ms per block',{a:round(b,2) for a,b in tot.items()})
    for c,h,wd in ((128,480,864),(256,240,432),(512,120,216)):
        x=torch.randn(1,c,6,h+2,wd+2,device=G,dtype=torch.float16).contiguous(memory_format=FMT)
        w=(torch.randn(c,c,3,3,3,device=G)*.02).half().contiguous(memory_format=FMT); b=torch.zeros(c,device=G,dtype=torch.float16)
        print('VAE conv',c,h,wd); y=_implicit(w,b,x,None)
        go('current fused conv',lambda:_implicit(w,b,x,None)); go('comfy-kitchen fp16_conv3d',lambda:ck.fp16_conv3d(x,w,b),y); del x,w,y; torch.cuda.empty_cache()
    H=16
    for T,K in ((13*1620,18*1620),(21*1620,26*1620)):
        q=torch.randn(1,T,H,128,device=G,dtype=torch.bfloat16); k,v=torch.randn(2,1,K,H,128,device=G,dtype=torch.bfloat16)
        print('attention',T,'queries',K,'keys (random data, speed only)')
        go('INT8 dense (current)',lambda:ck.int8_attention(*(a.transpose(1,2) for a in(q,k,v))))
        for tau in (0.5,1.0): go(f'sol_attn tau={tau}',lambda:ck.sol_attn(q,k,v,tau=tau))
    print('sol available',ck.sol_attn_is_available(torch.device(G),128))
