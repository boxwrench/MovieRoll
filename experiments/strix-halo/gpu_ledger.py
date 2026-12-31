"""Run generate_movieroll.py and print where the GPU time goes. It records GPU events and never waits during the rollout.

Pass the usual generate_movieroll.py options. Phases are whole transformer calls. Operations never overlap each other, and
"not covered" is the rest of the phase, including any time the GPU waits for the CPU."""
import atexit
import collections
import functools
import os
import runpy
import sys

import torch

sys.path.insert(0, os.getcwd())
import comfy_kitchen as ck  # noqa: E402
import movieroll.models.transformers.modules.packed_inference as packed  # noqa: E402
import movieroll.models.transformers.movieroll_transformer as transformer  # noqa: E402
from movieroll.models.transformers.modules.triton_kernels import fused_int8, fused_streaming, rocm_fused  # noqa: E402

phases, operations, state = [], [], {"phase": "outside", "busy": False}


def mark():
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def timed(function, name, size):
    @functools.wraps(function)
    def run(*args, **kwargs):
        if state["busy"]:  # Part of an operation that is already timed.
            return function(*args, **kwargs)
        state["busy"], start = True, mark()
        try:
            return function(*args, **kwargs)
        finally:
            state["busy"] = False
            operations.append((state["phase"], state.pop("backend", None) or name, size(args), start, mark()))
    return run


def named(function, name):
    """Report which attention kernel ran."""
    def run(*args, **kwargs):
        state["backend"] = name
        return function(*args, **kwargs)
    return run


def patch(owner, attribute, name, size):
    setattr(owner, attribute, timed(getattr(owner, attribute), name, size))


chosen = packed._rocm_int8_attention()
if chosen is not None:
    label = "attention " + os.getenv("MOVIEROLL_ROCM_ATTENTION")
    packed._rocm_int8_attention = lambda: named(chosen, label)
packed._sparse_attention = named(packed._sparse_attention, "attention sparse")
patch(packed, "_attention", "attention sdpa", lambda a: (a[0].size(1), a[1].size(1)))
patch(packed, "_gate_add_", "gate and add", lambda a: a[0].size(1))
patch(rocm_fused, "linear", "matrix", lambda a: tuple(a[0].weight.shape))
patch(rocm_fused, "quantize", "quantize", lambda a: a[0].size(1))
patch(rocm_fused, "norm_affine_quantize", "norm and quantize", lambda a: a[1].size(1))
patch(ck, "int8_linear", "matrix kitchen", lambda a: tuple(a[1].shape))
patch(fused_int8.INT8Linear, "forward_quantized", "matrix triton", lambda a: tuple(a[0].weight.shape))
for name in ("affine", "add", "qkpack", "affine_quantize"):
    patch(fused_streaming, name, name, lambda a: next(x.size(1) for x in a if torch.is_tensor(x)))

model = next(c for c in vars(transformer).values() if isinstance(c, type) and "_forward_kv_recompute" in vars(c))
forward = model.forward


def phase_forward(self, *args, **kwargs):
    state["phase"] = "rebuild" if kwargs.get("kv_recompute") else "history" if kwargs.get("return_kv") else "denoise"
    start = mark()
    try:
        return forward(self, *args, **kwargs)
    finally:
        phases.append((state["phase"], start, mark()))
        state["phase"] = "outside"


model.forward = phase_forward


def report():
    torch.cuda.synchronize()
    total, covered = collections.Counter(), collections.Counter()
    table, sizes = collections.Counter(), collections.defaultdict(lambda: [0, 0.0])
    for phase, start, end in phases:
        total[phase] += start.elapsed_time(end) / 1e3
    for phase, name, size, start, end in operations:
        seconds = start.elapsed_time(end) / 1e3
        covered[phase] += seconds
        table[phase, name] += seconds
        sizes[name, size][0] += 1
        sizes[name, size][1] += seconds
    print(f"LEDGER rollout calls {sum(total.values()):.1f} s, first to last {phases[0][1].elapsed_time(phases[-1][2]) / 1e3:.1f} s")
    for phase, seconds in total.most_common():
        print(f"LEDGER {phase}: {seconds:.1f} s in {sum(p[0] == phase for p in phases)} calls, not covered {seconds - covered[phase]:.1f} s")
        for (p, name), s in table.most_common():
            if p == phase and s >= 0.05:
                print(f"LEDGER    {name:22} {s:7.2f} s")
    for (name, size), (count, s) in sorted(sizes.items(), key=lambda x: -x[1][1])[:18]:
        print(f"LEDGER size {name} {size}: {count} calls, {s / count * 1e3:.1f} ms each, {s:.1f} s")


atexit.register(report)
sys.argv = ["generate_movieroll.py"] + sys.argv[1:]
runpy.run_path("generate_movieroll.py", run_name="__main__")
