"""Time each step of one denoiser block with MovieRoll's and comfy-kitchen's kernels."""
import sys,time,statistics,torch,types,comfy_kitchen as ck
from torch import nn
from safetensors import safe_open
import movieroll.models.transformers.modules.packed_inference as pi
from movieroll.models.transformers.modules.triton_kernels import fused_int8 as f, fused_streaming as fs
G='cuda';torch.manual_seed(0)
def ms(fn,n=9):
    fn();fn();t=[]
    for _ in range(n):
        torch.cuda.synchronize();s=time.perf_counter();fn();torch.cuda.synchronize();t.append((time.perf_counter()-s)*1e3)
    return statistics.median(t)
def go(n,fn):
    try: print(f'  {n:44s}{ms(fn):8.2f} ms',flush=True)
    except Exception as e: print('  ',n,'FAILED',type(e).__name__,str(e)[:300],flush=True)
rel=lambda a,b:((a.float()-b.float()).norm()/b.float().norm()).item()
with torch.inference_mode(), torch.autocast('cuda',torch.bfloat16), safe_open('ckpts/movieroll/distilled/t2v-int8/model.safetensors',framework='pt') as d:
    def layer(L):
        p='double_blocks.0.'+L+'.';n,k=d.get_slice(p+'weight').get_shape()
        l=f.INT8Linear(k,n,bias=p+'bias' in d.keys(),device=G,dtype=torch.bfloat16)
        for a,b in l.named_parameters(): b.copy_(d.get_tensor(p+a))
        return l
    qkv,proj,fc1,fc2=[layer(x) for x in ('img_attn_qkv','img_attn_proj','img_mlp.fc1','img_mlp.fc2')]
    T=13;M=T*1620;x=torch.randn(1,M,2048,device=G,dtype=torch.bfloat16)
    P=[torch.randn(1,T,2048,device=G,dtype=torch.bfloat16)*.1 for _ in range(6)]
    norm=nn.LayerNorm(2048,elementwise_affine=False,eps=1e-6).to(G); h=torch.randn(1,M,8192,device=G,dtype=torch.bfloat16)
    print('rows',M, 'dtypes scale',qkv.weight_scale.dtype,'bias',None if qkv.bias is None else qkv.bias.dtype)
    lin=lambda l,x,**k:ck.int8_linear(x,l.weight,l.weight_scale[:,None],l.bias,torch.bfloat16,**k)
    go('affine (norm+modulate)',lambda:fs.affine(norm,x,P[0],P[1]))
    go('add (gate+skip) PyTorch',lambda:fs.add(x,P[2],x))
    go('gelu PyTorch',lambda:nn.functional.gelu(h,approximate='tanh'))
    go('gelu+quantize Triton',lambda:f.gelu_quantize(h))
    for n,l,i in(('qkv',qkv,x),('proj',proj,x),('fc1',fc1,x),('fc2',fc2,h)):
        go(n+' current, no gate',lambda:l(i)); go(n+' ck',lambda:lin(l,i))
    go('fc2 current fused gelu+gate',lambda:fc2.forward_quantized(*f.gelu_quantize(h),(1,M),gated_residual=(P[5],x)))
    go('fc2 ck input_act gelu',lambda:lin(fc2,h,input_act='gelu_tanh'))
    go('fc2 ck act + separate gate',lambda:fs.add(lin(fc2,h,input_act='gelu_tanh'),P[5],x))
    def split(l,i,g,**k): return torch.cat([ck.int8_linear(a,l.weight,l.weight_scale[:,None],l.bias,torch.bfloat16,residual=r,residual_scale=g[0,t],**k) for t,(a,r) in enumerate(zip(i.split(1620,1),x.split(1620,1)))],1)
    go('fc2 ck per-frame fused gate+act',lambda:split(fc2,h,P[5],input_act='gelu_tanh'))
    full=lambda g:lin(fc2,h,input_act='gelu_tanh',residual=x,residual_scale=g)
    go('fc2 ck fused, one gate for all',lambda:full(P[5][0,0]))
    torch.cuda.empty_cache()
    a=fc2.forward_quantized(*f.gelu_quantize(h),(1,M),gated_residual=(P[5],x)); print('  err sep %.1e split %.1e'%(rel(fs.add(lin(fc2,h,input_act='gelu_tanh'),P[5],x),a),rel(split(fc2,h,P[5],input_act='gelu_tanh'),a)))
