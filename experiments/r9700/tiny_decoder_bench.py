"""Decode one saved latent with the full decoder, taehv1_5_super and taehv1_5. Usage: latents.pt taehv_dir out_dir"""
import sys,time,json,types,importlib.util,logging,torch,torch.nn.functional as F
L,D,O=sys.argv[1:4]
sp=importlib.util.spec_from_file_location('taehv',D+'/taehv.py');tm=importlib.util.module_from_spec(sp);sp.loader.exec_module(tm)
from movieroll.utils.streaming_video_writer import FragmentedMP4Writer
z=torch.load(L,map_location='cpu',weights_only=True);print('latents',tuple(z.shape),z.dtype,'std %.2f'%z.float().std())
G='cuda'
def run(name,gen):
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();s=time.perf_counter();w=None;n=0;px=[]
    for p in gen():
        assert torch.isfinite(p).all(); n+=p.shape[2]
        if w is None:w=FragmentedMP4Writer(f'{O}/{name}.mp4',(p.shape[-1],p.shape[-2]),fps=24,async_write=True)
        w.write_chunk(p);px.append(p.float())
    w.close();print(f'{name}: {n} frames, {time.perf_counter()-s:.2f} s with MP4, peak alloc {torch.cuda.max_memory_allocated()/2**30:.2f} GiB',flush=True);return torch.cat(px,2)
def tiny(ck):
    m=tm.TAEHV(f'{D}/{ck}.safetensors');del m.encoder;m=m.to(G,torch.float16).eval().to(memory_format=torch.channels_last)
    def gen():
        mem={};first=True
        with torch.inference_mode():
            for c in z.split(4,2):
                x=c[0].transpose(0,1).to(G,torch.float16)
                for i,b in enumerate(m.decoder):
                    if isinstance(b,(tm.MemBlock,tm.SuperMemBlock)):
                        prev=mem.get(i,torch.zeros_like(x[:1]));mem[i]=x[-1:].clone();x=b(x,torch.cat((prev,x[:-1])))
                    else:x=b(x)
                x=m.postprocess_output_frames(x)
                if first:x=x[m.frames_to_trim:];first=False
                yield (x.transpose(0,1)[None]*2-1).cpu()
    return gen
def full():
    from movieroll.models.autoencoders.streaming_decode import StreamingChunkDecoder
    from movieroll.models.autoencoders.vae_loader import load_vae
    vae,*_=load_vae('fp16','ckpts/vae',logger=logging.getLogger(),device='cpu',streaming=True)
    vae.encoder=None;vae.decoder.to(G);assert vae.enable_fast_decode(conv_mode='fp16')
    def gen():
        with StreamingChunkDecoder(vae,vae_dtype=torch.float16,device=torch.device(G),max_chunk_size=1) as d: yield from d.iter_decode(z)
    return gen
P={}
for n,f in(('full',full),('super',lambda:tiny('taehv1_5_super')),('small',lambda:tiny('taehv1_5'))):
    g=f(); P[n]=run(n,g)
    if n!='full':
        run(n,g); e=((P[n]-P['full'])/2).pow(2).mean();print('  PSNR against full %.1f dB, mean level %.3f vs %.3f'%(-10*e.log10(),P[n].mean(),P['full'].mean()))
