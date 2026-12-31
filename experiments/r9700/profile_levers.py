"""PROF=pass: time per kind of forward pass and how far the last step's K/V are from the history pass. PROF=op: time per operation."""
import sys,os,time,runpy,atexit,collections
sys.path.insert(0,os.getcwd())
import torch
import movieroll.models.transformers.movieroll_transformer as mt
import movieroll.models.transformers.modules.packed_inference as pi
import movieroll.pipelines.movieroll_dmd_pipeline as dp
from movieroll.models.transformers.modules.triton_kernels import fused_streaming as fst
M=os.environ['PROF'];T=collections.OrderedDict();kind=['?'];P=[c for c in vars(dp).values() if isinstance(c,type) and hasattr(c,'_forward_window')][-1]
sy=torch.cuda.synchronize
def add(k,dt):
    e=T.setdefault(k,[0,0.]);e[0]+=1;e[1]+=dt
def wrap(o,n,tag,timed=True):
    g=getattr(o,n)
    def w(*a,**k):
        if tag in('window','history','rebuild'):
            old=kind[0]
            if not(tag=='history' and old=='rebuild'):kind[0]=tag
        if timed:sy();s=time.perf_counter()
        y=g(*a,**k)
        if timed:sy();add(tag if M=='pass' else (kind[0],tag),time.perf_counter()-s)
        if tag in('window','history','rebuild'):kind[0]=old
        return y
    setattr(o,n,w)
if M=='pass':
    fw=P._forward_window;seen=[0]
    def f2(self,**k):
        n=len(k['noisy_t'])
        if n>=20 and not seen[0]:seen[0]=1;print('LEVER window timesteps',[round(float(t)) for t in k['noisy_t'][::4]],flush=True)
        return fw(self,**k)
    P._forward_window=f2
wrap(P,'_forward_window','window');wrap(P,'_encode_clean_chunk_kv','history');wrap(P,'_kv_recompute','rebuild')
if M=='op':
    if True:
        names={'_kitchen_linear':'INT8 matrix','_gate_add_':'gate+add','_sparse_attention':'sparse attention'}
        for n,t in names.items():wrap(pi,n,t)
        ck=pi._rocm_int8_attention();
        import comfy_kitchen
        def ia(*a,**k):
            sy();s=time.perf_counter();y=ck(*a,**k);sy();add((kind[0],'dense attention'),time.perf_counter()-s);return y
        pi._rocm_int8_attention=lambda:ia
        for n,t in{'affine':'norm+scale','qkpack':'split+norm+rope+pack','add':'text gate+add','affine_quantize':'text quantize'}.items():wrap(fst,n,t)
        fb=pi.forward_packed_block
        def f(*a,**k):
            sy();s=time.perf_counter();y=fb(*a,**k);sy();add((kind[0],'WHOLE BLOCK'),time.perf_counter()-s);return y
        mt.forward_packed_block=f
elif M=='out':
    from movieroll.models.transformers.modules.kv_cache import KVCacheManager as K
    L=collections.defaultdict(list)
    def add(k,dt):L[k].append(dt*1e3)
    wrap(K,'update_kv_cache','kv write');wrap(K,'get_kv_cache','kv read');wrap(mt,'forward_packed_block','block');wrap(mt,'prepare_packed_context','context')
    TC=[c for c in vars(mt).values() if isinstance(c,type) and hasattr(c,'_prefetch_kv')][-1];pk=TC._prefetch_kv
    def pf(self,*a):
        g=pk(self,*a)
        while True:
            sy();s=time.perf_counter()
            try:y=next(g)
            except StopIteration:return
            sy();add((kind[0],'kv prefetch wait'),time.perf_counter()-s);yield y
    TC._prefetch_kv=pf
    for m in('_block_vec',):wrap(TC,m,'block_vec')
    tf=TC.forward
    def fwd(self,*a,**k):
        for n in('img_in','txt_in','byt5_in','rope_resampler','final_layer','time_in'):
            m=getattr(self,n,None)
            if m is not None and not hasattr(m,'_lv'):
                m._lv=1;wrap(m,'forward',n) if hasattr(m,'forward') else wrap(type(m),'__call__',n)
        sy();s=time.perf_counter();y=tf(self,*a,**k);sy();add((kind[0],'TRANSFORMER'),time.perf_counter()-s);return y
    TC.forward=fwd
    def rep():
        for k,v in L.items():
            if len(v)>60:
                per=54;c=[sum(v[i:i+per]) for i in range(0,len(v),per)];print('LEVER',k,'per pass ms',[round(x) for x in c])
            else:print('LEVER',k,'per call ms',[round(x) for x in v])
    atexit.register(rep)
else:
    order={};last={};err=collections.defaultdict(list);cur=[None];pl=pi._project_linear;fb=pi.forward_packed_block
    def f(block,*a,**k):
        cur[0]=order.setdefault(id(block),len(order));return fb(block,*a,**k)
    mt.forward_packed_block=f
    def p2(layer,norm,x,*a):
        y=pl(layer,norm,x,*a);i=cur[0]
        if i in(0,10,26,40,53) and y.size(-1)==3*2048 and y.size(1)>=6480:
            kv=y[0,:6480,2048:].float()
            if kind[0]=='window':last[i]=kv.clone()
            elif kind[0]=='history' and i in last:
                for j,n in((0,'K'),(1,'V')):
                    a_,b_=last[i][:,j*2048:(j+1)*2048],kv[:,j*2048:(j+1)*2048]
                    err[i,n].append(((a_-b_).norm()/b_.norm()).item())
        return y
    pi._project_linear=p2
def out():
    for k,(n,s) in T.items():print('LEVER',k,'calls',n,'total %.2f s'%s,'each %.2f ms'%(s/n*1e3))
    if M=='pass':
        for k,v in sorted(err.items()):print('LEVER reuse error block',k,'mean %.0f%%'%(100*sum(v)/len(v)),'n',len(v))
    print('LEVER end',flush=True)
atexit.register(out);sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')
