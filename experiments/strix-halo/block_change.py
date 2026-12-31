"""How much does each block's contribution change for the same frame between two denoising steps? Values are the size of the
change divided by the size of the contribution. Near 0 means the block could be reused. Pass generate_movieroll.py options."""
import collections
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())
import torch

import movieroll.models.transformers.movieroll_transformer as mt

TOKENS = 1620
previous, change, state = {}, collections.defaultdict(list), {"start": 0, "pass": 0}
packed, forward = mt.forward_packed_block, None


def block_forward(block, img, txt, context, freqs_q, freqs_k, cache, cache_only, last, *args):
    if cache_only:
        return packed(block, img, txt, context, freqs_q, freqs_k, cache, cache_only, last, *args)
    out = packed(block, img, txt, context, freqs_q, freqs_k, cache, cache_only, last, *args)
    index = state["block"]
    state["block"] += 1
    residual = (out[0] - img)[0].unflatten(0, (-1, TOKENS))
    start, frames = state["start"], residual.size(0)
    if index in previous:
        old, old_start = previous[index]
        low, high = max(start, old_start), min(start + frames, old_start + old.size(0))
        if high > low:
            a = residual[low - start:high - start].float()
            b = old[low - old_start:high - old_start].to(a.device).float()
            size = (a - b).flatten(1).norm(dim=1) / a.flatten(1).norm(dim=1)
            change[index].append(size.cpu())
    previous[index] = (residual.cpu(), start)
    return out


mt.forward_packed_block = block_forward
Model = next(c for c in vars(mt).values() if isinstance(c, type) and c.__module__ == mt.__name__ and hasattr(c, "_block_vec"))
forward = Model.forward


def model_forward(self, *args, **kwargs):
    if not kwargs.get("return_kv"):
        state.update(start=kwargs.get("current_frame_index", 0), block=0)
    return forward(self, *args, **kwargs)


Model.forward = model_forward
sys.argv = ["generate_movieroll.py"] + sys.argv[1:]
try:
    runpy.run_path("generate_movieroll.py", run_name="__main__")
finally:
    print("CHANGE block: median, smallest over frames and steps")
    for index in sorted(change):
        values = torch.cat(change[index])
        print(f"CHANGE {index}: {values.median():.2f} {values.min():.2f}")
