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
"""Our INT8 matrix layer for Strix Halo (gfx1151), compiled from strix_linear.hip at first use."""

import ctypes
import os
from functools import cache
from pathlib import Path

import torch

DOWN, ACROSS, BLOCK = 2, 16, 64  # Waves per group down and across, and rows and outputs per wave.


@cache
def available():
    return bool(torch.version.hip) and os.getenv("MOVIEROLL_STRIX_LINEAR", "1") != "0" and (
        torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx1151")


def _check(code, what):
    if code:
        raise RuntimeError(f"{what} failed with HIP error {code}")


@cache
def _runtime():
    """The HIP library that PyTorch already loaded, and the runtime compiler next to it."""
    path = next(line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64" in line)
    compiler = next(iter(sorted(Path(path).parent.glob("libhiprtc.so*"))), "libhiprtc.so")
    return ctypes.CDLL(path), ctypes.CDLL(str(compiler))


@cache
def _kernel():
    hip, rtc = _runtime()
    source = Path(__file__).with_name("strix_linear.hip").read_bytes()
    program, size = ctypes.c_void_p(), ctypes.c_size_t()
    _check(rtc.hiprtcCreateProgram(ctypes.byref(program), source, b"strix_linear.hip", 0, None, None), "hiprtcCreateProgram")
    options = (ctypes.c_char_p * 4)(b"--offload-arch=gfx1151", b"-O3", b"-DDOWN=%d" % DOWN, b"-DACROSS=%d" % ACROSS)
    if rtc.hiprtcCompileProgram(program, len(options), options):
        rtc.hiprtcGetProgramLogSize(program, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value + 1)
        rtc.hiprtcGetProgramLog(program, log)
        raise RuntimeError("strix_linear.hip did not compile:\n" + log.value.decode(errors="replace"))
    _check(rtc.hiprtcGetCodeSize(program, ctypes.byref(size)), "hiprtcGetCodeSize")
    code = ctypes.create_string_buffer(size.value)
    _check(rtc.hiprtcGetCode(program, code), "hiprtcGetCode")
    module, kernel = ctypes.c_void_p(), ctypes.c_void_p()
    _check(hip.hipModuleLoadData(ctypes.byref(module), code), "hipModuleLoadData")
    _check(hip.hipModuleGetFunction(ctypes.byref(kernel), module, b"linear"), "hipModuleGetFunction")
    return kernel


def supports(rows, layer):
    outputs, inputs = layer.weight.shape
    # Block offload refills the same address with plain weights before every call, so those layers use the other kernels.
    return available() and not getattr(layer, "_weights_streamed", False) and rows > 8 and inputs % 128 == 0 and outputs % BLOCK == 0


def _pack(layer):
    """Store the weight as [16 outputs][input group][input half][output][8 inputs], in place, once.

    The mark is the address of the reordered tensor, so a weight that is loaded again is reordered again."""
    if getattr(layer, "_strix_packed", None) != layer.weight.data_ptr():
        outputs, inputs = layer.weight.shape
        packed = layer.weight.data.view(outputs // 16, 16, inputs // 16, 2, 8).permute(0, 2, 3, 1, 4)
        layer.weight.data.copy_(packed.reshape(outputs, inputs))
        layer._strix_packed = layer.weight.data_ptr()


def unpack(layer):
    """Put the weight back in plain order for another kernel."""
    if getattr(layer, "_strix_packed", None) == layer.weight.data_ptr():
        outputs, inputs = layer.weight.shape
        plain = layer.weight.data.view(outputs // 16, inputs // 16, 2, 16, 8).permute(0, 3, 1, 2, 4)
        layer.weight.data.copy_(plain.reshape(outputs, inputs))
        layer._strix_packed = None


def linear(layer, codes, scales, gate=None, skip=None):
    """codes are in the same order as the weight, padded to whole groups of rows.

    With gate (1, frames, outputs) and skip (1, rows, outputs), return skip + output * gate."""
    _pack(layer)
    outputs, inputs = layer.weight.shape
    rows = scales.numel()
    out = torch.empty((1, rows, outputs), dtype=torch.bfloat16, device=codes.device)
    weight_scale = layer.weight_scale.float().contiguous()
    bias = None if layer.bias is None else layer.bias.float().contiguous()
    gate_rows = 1
    if gate is not None:
        gate_rows = rows // gate.size(1)
        gate, skip = gate.float().contiguous(), skip.contiguous()
    values = [ctypes.c_void_p(None if t is None else t.data_ptr())
              for t in (codes, scales, layer.weight, weight_scale, bias, out, gate, skip)]
    values += [ctypes.c_int(n) for n in (rows, outputs, inputs, gate_rows)]
    arguments = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
    stream = ctypes.c_void_p(torch.cuda.current_stream(codes.device).cuda_stream)
    # Temporary scale and bias copies return to PyTorch's allocator, which keeps launch order on this stream.
    _check(_runtime()[0].hipModuleLaunchKernel(
        _kernel(), -(-rows // (BLOCK * DOWN)), -(-outputs // (BLOCK * ACROSS)), 1, 32 * DOWN * ACROSS, 1, 1, 0, stream,
        arguments, None), "hipModuleLaunchKernel")
    return out
