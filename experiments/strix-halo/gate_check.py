"""The matrix kernel with the gate and residual merged in, against separate BF16 steps. Bits must match. Prints times too."""
import statistics
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, ".")
from movieroll.models.transformers.modules import packed_inference as packed
from movieroll.models.transformers.modules.triton_kernels import rocm_fused, strix_linear

torch.manual_seed(0)
bad = 0


def ms(run):
    times = []
    for _ in range(9):
        torch.cuda.synchronize(); start = time.perf_counter(); run(); torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return statistics.median(times[2:]) * 1e3


with torch.inference_mode():
    for inputs, outputs, gelu in ((2048, 2048, False), (8192, 2048, True)):
        layer = SimpleNamespace(weight=torch.randint(-127, 128, (outputs, inputs), dtype=torch.int8, device="cuda"),
                                weight_scale=torch.rand(outputs, device="cuda") * 1e-3, bias=torch.randn(outputs, device="cuda"))
        layer.weight = torch.nn.Parameter(layer.weight, requires_grad=False)
        for rows, frames in ((1620, 1), (6480, 4), (8100, 5), (19440, 12), (21060, 13)):
            x = torch.randn(1, rows, inputs, device="cuda", dtype=torch.bfloat16)
            skip = torch.randn(1, rows, outputs, device="cuda", dtype=torch.bfloat16)
            # Like the rollout, where the gate is one of six parts of a wider tensor.
            gate = torch.randn(1, frames, 6 * outputs, device="cuda", dtype=torch.bfloat16).chunk(6, -1)[2]
            codes = rocm_fused.quantize(x, layer, gelu=gelu)
            apart = lambda: packed._gate_add_(strix_linear.linear(layer, *codes), gate, skip)
            merged = lambda: strix_linear.linear(layer, *codes, gate=gate, skip=skip)
            same = torch.equal(apart(), merged())
            bad += not same
            print("ok  " if same else "FAIL", f"{rows} x {inputs} -> {outputs}: apart {ms(apart):.2f} ms, merged {ms(merged):.2f} ms", flush=True)
sys.exit(bool(bad))
