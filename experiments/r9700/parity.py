"""Fused kernels vs PyTorch reference on random weights. No checkpoint needed."""
import torch
from movieroll.models.transformers.modules.triton_kernels import fused_int8 as f
from movieroll.models.autoencoders.streaming_kernels import _implicit, FMT
import comfy_kitchen
torch.manual_seed(0); G='cuda'
rel=lambda a,b:((a.float()-b.float()).norm()/b.float().norm()).item()
with torch.inference_mode():
    for k,n in ((2048,2048),(2048,6144),(2048,8192),(8192,2048)):
        w=torch.randn(n,k,device=G)*.02; s=w.abs().amax(1)/127
        l=f.INT8Linear(k,n,bias=True,device=G,dtype=torch.bfloat16)
        l.weight.copy_((w/s[:,None]).round().clamp(-127,127).to(torch.int8)); l.weight_scale.copy_(s); l.bias.copy_(torch.randn(n,device=G)*.01)
        x=torch.randn(1,1620,k,device=G,dtype=torch.bfloat16); y=l(x)
        xs=x[0].float().abs().amax(1,keepdim=True)/127; q=(x[0].float()/xs).round().clamp(-127,127)
        ref=((q@l.weight.float().T)*xs*l.weight_scale.float()+l.bias.float())
        assert torch.isfinite(y).all() and not f._FAILED_GEMM
        e=rel(y[0],ref); print('INT8 linear',k,n,'rel error %.2e'%e); assert e<5e-3
    c=torch.randn(3,128,3,3,3,device=G)*.05; b=torch.randn(3,device=G)*.01; x=torch.randn(1,128,3,66,98,device=G)
    W=torch.zeros(128,128,3,3,3,device=G); W[:3]=c; B=torch.zeros(128,device=G); B[:3]=b
    y=_implicit(W.half().contiguous(memory_format=FMT),B.half(),x.half().contiguous(memory_format=FMT),None)[:,:3]
    r=torch.nn.functional.conv3d(x.cpu(),c.cpu(),b.cpu()).to(G); print('RGB conv',tuple(y.shape),tuple(r.shape),'rel error %.2e'%rel(y,r)); assert rel(y,r)<5e-3
    q=torch.randn(1,8,1620,128,device=G,dtype=torch.bfloat16); k,v=torch.randn(2,1,8,4000,128,device=G,dtype=torch.bfloat16)
    y=comfy_kitchen.int8_attention(q,k,v); r=torch.nn.functional.scaled_dot_product_attention(q.float(),k.float(),v.float())
    print('INT8 attention rel error %.2e (random data)'%rel(y,r)); assert torch.isfinite(y).all()
