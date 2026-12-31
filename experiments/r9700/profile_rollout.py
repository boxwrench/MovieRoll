"""Run generate_movieroll.py with per-pass timing. DEC is a comma list: prof (per-operation times), text (trim padded
text rows), kvgpu (keep the KV cache on the GPU). Pass the usual generate_movieroll.py options."""
import sys, os, time, runpy, atexit, collections
sys.path.insert(0, os.getcwd())
import torch
F = set(filter(None, os.environ.get('DEC', '').split(',')))
import movieroll.models.transformers.movieroll_transformer as mt
from movieroll.models.transformers.modules.kv_cache import KVCacheManager
info = {}
fpb = mt.forward_packed_block
def fpb2(block, img, txt, context, *a, **k):
    if txt is not None:
        info['txt rows/valid'] = (max(txt.shape[1], info.get('txt rows/valid', (0,))[0]), context[2])
        n = max(512, context[2])
        if 'text' in F and txt.shape[1] > n: txt = txt[:, :n].contiguous()
    return fpb(block, img, txt, context, *a, **k)
mt.forward_packed_block = fpb2
if 'kvgpu' in F:
    init = KVCacheManager.init_kv_cache
    def init2(self, *a, **k):
        self.offload_to_cpu = False; return init(self, *a, **k)
    KVCacheManager.init_kv_cache = init2
if 'prof' in F:
    import comfy_kitchen as ck, movieroll.models.transformers.modules.packed_inference as pi
    from movieroll.models.transformers.modules.triton_kernels import fused_int8 as f8, fused_streaming as fst
    prof = collections.defaultdict(lambda: [0, 0.0])
    def wrap(o, n, tag, rows):
        g = getattr(o, n)
        def w(*a, **k):
            r = rows(a); torch.cuda.synchronize(); t = time.perf_counter(); y = g(*a, **k); torch.cuda.synchronize()
            e = prof[(tag, r)]; e[0] += 1; e[1] += time.perf_counter() - t; return y
        setattr(o, n, w)
    wrap(ck, 'int8_linear', 'ck', lambda a: (a[0].size(1), *a[1].shape))
    wrap(f8.INT8Linear, 'forward_quantized', 'now', lambda a: (a[1].size(0), *a[0].weight.shape))
    wrap(ck, 'int8_attention', 'attn', lambda a: (a[0].size(2), a[1].size(2)))
    if os.environ.get('MOVIEROLL_ROCM_ATTENTION') == 'unsloth': wrap(pi, '_unsloth_attention', 'attn', lambda a: (a[0].size(2), a[1].size(2)))
    wrap(pi._backends, '_attention', 'text attn', lambda a: a[0].size(1)); wrap(pi, '_gate_add_', 'gate add', lambda a: a[0].size(1))
    wrap(f8, 'gelu_quantize', 'gelu quant', lambda a: a[0].size(1)); wrap(f8, 'quantize_rowwise', 'quant', lambda a: a[0].size(0))
    wrap(fst, 'affine_quantize', 'affine quant', lambda a: a[1].size(1))
    wrap(pi, '_sparse_attention', 'sparse', lambda a: (a[0].size(1), a[1].size(1)))
    wrap(fst, 'affine', 'affine', lambda a: a[1].size(1)); wrap(fst, 'add', 'add', lambda a: a[0].size(1))
    wrap(fst, 'qkpack', 'qkpack', lambda a: a[0].size(1))
    def pr():
        total = collections.defaultdict(float)
        for (tag, _), (_, t) in prof.items(): total[tag] += t
        for tag, t in sorted(total.items(), key=lambda x: -x[1]): print('DEC ledger', tag, '%.2f s' % t)
        print('DEC ledger all passes %.2f s, itemized %.2f s' % (sum(t for *_, t in log), sum(total.values())))
        for (tag, r), (n, t) in sorted(prof.items(), key=lambda x: -x[1][1])[:16]: print('DEC prof', tag, r, 'calls', n, 'avg ms %.2f total s %.2f' % (t / n * 1e3, t))
    atexit.register(pr)
T = next(c for c in vars(mt).values() if isinstance(c, type) and c.__module__ == mt.__name__ and 'kv_recompute' not in c.__name__.lower() and hasattr(c, '_block_vec'))
fw = T.forward; log = []
def fw2(self, x, *a, **k):
    torch.cuda.synchronize(); t = time.perf_counter(); y = fw(self, x, *a, **k); torch.cuda.synchronize()
    log.append((x.shape[2], bool(k.get('return_kv')), time.perf_counter() - t)); return y
T.forward = fw2
def rep():
    print('DEC', sorted(F), info)
    print('DEC denoise passes (latent frames: s)', ' '.join(f'{n}:{t:.2f}' for n, kv, t in log if not kv))
    print('DEC cache passes', ' '.join(f'{n}:{t:.2f}' for n, kv, t in log if kv))
    print('DEC sums denoise %.2f cache %.2f' % (sum(t for _, kv, t in log if not kv), sum(t for _, kv, t in log if kv)), 'peak alloc GiB %.2f' % (torch.cuda.max_memory_allocated() / 2**30))
atexit.register(rep)
sys.argv = ['generate_movieroll.py'] + sys.argv[1:]
runpy.run_path('generate_movieroll.py', run_name='__main__')
