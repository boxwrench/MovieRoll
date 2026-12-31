# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results therefrom are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.
"""Merged input steps for the INT8 matrix kernels.

Each kernel writes INT8 codes straight into the layout that the matrix kernel reads, so the BF16 values in between never reach
memory. That is 128x128 tiles for comfy-kitchen on RDNA 4, rows for comfy-kitchen elsewhere, and packed order for our kernel on
Strix Halo. The launcher used here is private to comfy-kitchen. `available` checks for it.
"""

from functools import cache

import torch
import triton
import triton.language as tl

from movieroll.commons.kernels import kernel_device

from . import strix_linear
from .fused_int8 import libdevice, round_even
from .fused_streaming import _WIDTH, _affine_layout, _as_bf

TILE = 128
ROWS, TILES, PACKED = 0, 1, 2


@cache
def available():
    if not torch.version.hip or round_even is None:
        return False
    try:
        from comfy_kitchen.backends import hip
    except ImportError:
        return False
    return all(hasattr(hip, name) for name in ("_C", "_dl", "_stream", "_aligned", "_bias_operand", "_use_tiled_int8")
               ) and hasattr(hip._C, "int8_gemm_a_tiled128")


def _layout(rows, layer):
    if strix_linear.supports(rows, layer):
        return PACKED
    return TILES if _tiled(rows, *layer.weight.shape, layer.weight.device) else ROWS


def _tiled(rows, outputs, inputs, device):
    from comfy_kitchen.backends import hip
    return hip._use_tiled_int8(rows, outputs, inputs, device)


def supports(rows, layer):
    outputs, inputs = layer.weight.shape
    return inputs % TILE == 0 and rows > 8 and outputs > 64


@triton.jit
def _store_codes(x, Q, S, row, col, K: tl.constexpr, LAYOUT: tl.constexpr):
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 127., 1e-12)
    codes = tl.clamp(round_even(x / scale), -127., 127.).to(tl.int8)
    index = row * K + col
    if LAYOUT == 1:
        index = row // 128 * 128 * K + col // 128 * (128 * 128) + row % 128 * 128 + col % 128
    elif LAYOUT == 2:
        index = row // 16 * 16 * K + col // 16 * 256 + col // 8 % 2 * 128 + row % 16 * 8 + col % 8
    tl.store(Q + index, codes)
    tl.store(S + row, scale)


@triton.jit
def _quantize(X, Q, S, K: tl.constexpr, GELU: tl.constexpr, LAYOUT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, K)
    x = tl.load(X + row * K + col).to(tl.float32)
    if GELU:
        z = 0.7978845608028654 * (x + 0.044715 * (x * x * x))
        x = _as_bf(0.5 * x * (1. + libdevice.tanh(z)))
    _store_codes(x, Q, S, row, col, K, LAYOUT)


@triton.jit
def _norm_affine_quantize(X, SHIFT, SCALE, Q, S, STRIDE, TOKENS, K: tl.constexpr, LAYOUT: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, K)
    x = tl.load(X + row * K + col).to(tl.float32)
    x -= tl.sum(x, 0) / K
    x = _as_bf(x / tl.sqrt(tl.sum(x * x, 0) / K + 1e-6))
    index = row // TOKENS * STRIDE + col
    gain = _as_bf(1. + tl.load(SCALE + index).to(tl.float32))
    x = _as_bf(x * gain + tl.load(SHIFT + index).to(tl.float32))
    _store_codes(x, Q, S, row, col, K, LAYOUT)


def _buffers(rows, width, device):
    codes = torch.empty((-(-rows // TILE) * TILE, width), dtype=torch.int8, device=device)
    return codes, torch.empty(rows, dtype=torch.float32, device=device)


def quantize(x, layer, gelu=False):
    x = x.flatten(0, -2).contiguous()
    rows, width = x.shape
    codes, scales = _buffers(rows, width, x.device)
    with kernel_device(x):
        _quantize[(rows,)](x, codes, scales, width, gelu, _layout(rows, layer),
                           num_warps=8 if width > 4096 else 4)
    return codes, scales


def norm_affine_quantize(norm, x, shift, scale, layer):
    """Return None when the layout is not the one this kernel was written for."""
    if not (_affine_layout(x, shift, scale) and x.dtype == torch.bfloat16 and x.is_contiguous()
            and norm.eps == 1e-6 and norm.weight is None and norm.bias is None):
        return None
    codes, scales = _buffers(x.size(1), _WIDTH, x.device)
    with kernel_device(x, shift, scale):
        _norm_affine_quantize[(x.size(1),)](x, shift, scale, codes, scales, scale.stride(1),
                                            x.size(1) // scale.size(1), _WIDTH,
                                            _layout(x.size(1), layer), num_warps=4)
    return codes, scales


def linear(layer, codes, scales):
    if strix_linear.supports(scales.numel(), layer):
        return strix_linear.linear(layer, codes, scales)
    from comfy_kitchen.backends import hip
    outputs, inputs = layer.weight.shape
    rows = scales.numel()
    weight = hip._aligned(layer.weight)
    bias = None if layer.bias is None else hip._bias_operand(layer.bias, outputs, weight.device)
    out = torch.empty((1, rows, outputs), dtype=torch.bfloat16, device=weight.device)
    operands = (
        hip._dl(codes), hip._dl(weight), hip._dl(out.view(rows, outputs)), hip._dl(scales),
        hip._dl(layer.weight_scale.float().contiguous()), 1, None if bias is None else hip._dl(bias), rows, outputs,
        inputs, hip.DTYPE_TO_CODE[torch.bfloat16], hip._stream(codes),
    )
    if _tiled(rows, outputs, inputs, weight.device):
        hip._C.int8_gemm_a_tiled128(*operands, 0)
    else:
        hip._C.int8_gemm(*operands)
    return out
