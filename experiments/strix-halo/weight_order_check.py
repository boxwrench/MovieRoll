"""The Strix Halo kernel reorders a layer's weight in place. Check that other kernels still give the right answer afterwards."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from movieroll.commons.offload import _mark_streamed  # noqa: E402
from movieroll.models.transformers.modules.triton_kernels import strix_linear  # noqa: E402
from movieroll.models.transformers.modules.triton_kernels.fused_int8 import INT8Linear  # noqa: E402

SHAPES = ((2048, 6144), (2048, 2048), (2048, 8192), (8192, 2048))
torch.manual_seed(0)
bad = 0


def new_layer(inputs, outputs):
    layer = INT8Linear(inputs, outputs, device="cuda", dtype=torch.bfloat16)
    layer.weight.copy_((torch.randn(outputs, inputs, device="cuda") * 30).clamp(-127, 127).to(torch.int8))
    layer.weight_scale.fill_(1e-3), layer.bias.zero_()
    return layer


def fallback(layer):
    return layer


def move(layer):
    strix_linear._pack(layer.cpu().cuda())
    return layer


def save(layer):
    """A saved copy must work in a layer that was never reordered."""
    other = new_layer(layer.in_features, layer.out_features)
    other.load_state_dict({k: v.clone() for k, v in layer.state_dict().items()})
    return other


def load(layer):
    """Loading plain weights over reordered ones."""
    strix_linear.unpack(layer)
    plain = {k: v.clone() for k, v in layer.state_dict().items()}
    strix_linear._pack(layer)
    layer.load_state_dict(plain)
    strix_linear._pack(layer)
    return layer


def streamed(layer):
    """Block offload refills one buffer. Its layers must not use the kernel."""
    block = torch.nn.Sequential(layer)
    _mark_streamed(block)
    assert not strix_linear.supports(1920, layer)
    return layer


def replace_data(layer):
    """What offloading does when it swaps in a saved plain copy."""
    strix_linear.unpack(layer)
    plain = layer.weight.data.clone()
    strix_linear._pack(layer)
    layer.weight.data = plain
    strix_linear._pack(layer)
    return layer


with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    print("Strix Halo kernel available:", strix_linear.available())
    for step in (fallback, move, save, load, replace_data, streamed):
        for inputs, outputs in SHAPES:
            layer = new_layer(inputs, outputs)
            x = torch.randn(1, 1920, inputs, device="cuda", dtype=torch.bfloat16)
            before = layer(x).float()
            strix_linear._pack(layer)
            layer = step(layer)
            error = ((layer(x).float() - before).norm() / before.norm()).item()
            bad += not error < 1e-3
            print(f"{step.__name__:14} {inputs}x{outputs} relative error: {error:.4f}")
sys.exit(bool(bad))
