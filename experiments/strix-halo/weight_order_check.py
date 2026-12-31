"""The Strix Halo kernel reorders a layer's weight in place. Check that other kernels still give the right answer afterwards."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from movieroll.models.transformers.modules.triton_kernels import strix_linear  # noqa: E402
from movieroll.models.transformers.modules.triton_kernels.fused_int8 import INT8Linear  # noqa: E402

torch.manual_seed(0)
bad = 0
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    for inputs, outputs in ((2048, 6144), (2048, 2048), (2048, 8192), (8192, 2048)):
        layer = INT8Linear(inputs, outputs, device="cuda", dtype=torch.bfloat16)
        layer.weight.copy_((torch.randn(outputs, inputs, device="cuda") * 30).clamp(-127, 127).to(torch.int8))
        layer.weight_scale.fill_(1e-3), layer.bias.zero_()
        x = torch.randn(1, 1920, inputs, device="cuda", dtype=torch.bfloat16)
        before = layer(x).float()
        strix_linear._pack(layer)
        error = ((layer(x).float() - before).norm() / before.norm()).item()
        bad += error > 1e-3
        print(f"{inputs}x{outputs} relative error after reordering: {error:.4f}")
sys.exit(bool(bad))
