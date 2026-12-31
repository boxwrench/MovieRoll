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
#
# Modified in December 2026 by boxwrench to add AMD ROCm support. Not an official Tencent release.

"""Shared eligibility and device checks for optional consumer inference kernels."""

import torch


def optional_kernel_errors():
    """Import Triton only when classifying a failed optional kernel."""
    errors = (ImportError, OSError, RuntimeError)
    try:
        from triton.errors import TritonError
    except (ImportError, OSError):
        return errors
    return (*errors, TritonError)


def supports_inference_kernels(device):
    if torch.device(device).type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
        return False
    from movieroll.models.transformers.modules.triton_kernels import is_triton_enabled

    return is_triton_enabled()


# R9700 (RDNA 4) and Strix Halo (RDNA 3.5).
ROCM_KERNEL_ARCHES = ("gfx1201", "gfx1151")


def supports_rdna4_vae(device):
    """The fused VAE kernels contain no inline PTX. Used with FP16 only on the ROCm GPUs above."""
    device = torch.device(device)
    return (torch.version.hip is not None and device.type == "cuda"
            and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] in ROCM_KERNEL_ARCHES)


def kernel_device(x, *inputs):
    """Raw CUDA pointers and the launch stream must belong to the same GPU."""
    if not x.is_cuda or any(t is not None and t.device != x.device for t in inputs):
        raise ValueError("kernel operands must be on the same CUDA device")
    if torch.cuda.get_device_capability(x.device)[0] < 8:
        raise RuntimeError("consumer inference kernels require SM80 or newer")
    return torch.cuda.device(x.device)
