import copy,time,statistics,torch,comfy_kitchen as ck
from safetensors import safe_open
from movieroll.models.transformers.modules.triton_kernels import fused_int8 as f8,fused_streaming as fs,rocm_fused as rf
G='cuda';torch.manual_seed(0);print('available',rf.available())
def ms(fn,c=15):
    fn();fn();t=[]
    for _ in range(c):
        torch.cuda.synchronize();s=time.perf_counter();fn();torch.cuda.synchronize();t.append((time.perf_counter()-s)*1e3)
    return statistics.median(t)
rel=lambda a,b:((a.float()-b.float()).norm()/b.float().norm()).item()
with torch.inference_mode(),safe_open('ckpts/movieroll/distilled/t2v-int8/model.safetensors',framework='pt') as d:
    Ls={}
    for L in('img_attn_qkv','img_attn_proj','img_mlp.fc1','img_mlp.fc2'):
        p='double_blocks.0.'+L+'.';w=d.get_tensor(p+'weight');l=f8.INT8Linear(w.shape[1],w.shape[0],bias=p+'bias' in d.keys(),device=G,dtype=torch.bfloat16)
        for a,b in l.named_parameters():b.copy_(d.get_tensor(p+a))
        Ls[L]=l
    norm=torch.nn.LayerNorm(2048,eps=1e-6,elementwise_affine=False).to(G)
    for F in(21,4):
        M=F*1620;x=torch.randn(1,M,2048,device=G,dtype=torch.bfloat16)*3+.2;h=torch.randn(1,M,8192,device=G,dtype=torch.bfloat16)
        sh,sc=torch.randn(1,F,6,2048,device=G,dtype=torch.bfloat16).mul_(.3).view(1,F,-1).chunk(6,-1)[:2]
        k=lambda l,x,a=None:ck.int8_linear(x,l.weight,l.weight_scale[:,None],l.bias,torch.bfloat16,input_act=a)
        T=[0,0]
        for L,l in Ls.items():
            c=copy.deepcopy(l)  # The Strix Halo kernel reorders the weight in place.
            if not rf.supports(M,l):print(M,L,'not tiled at this size');continue
            if L in('img_attn_qkv','img_mlp.fc1'):o=lambda:k(l,fs.affine(norm,x,sh,sc));n=lambda:rf.linear(c,*rf.norm_affine_quantize(norm,x,sh,sc,c))
            elif L=='img_mlp.fc2':o=lambda:k(l,h,'gelu_tanh');n=lambda:rf.linear(c,*rf.quantize(h,c,True))
            else:o=lambda:k(l,x);n=lambda:rf.linear(c,*rf.quantize(x,c))
            e=rel(n(),o());a,b=ms(o),ms(n);T[0]+=a;T[1]+=b;print(f'{M} {L:14s} now {a:6.2f}  merged {b:6.2f}  difference {e:.1e}',flush=True)
        print(f'{M} total          now {T[0]:6.2f}  merged {T[1]:6.2f}',flush=True)
