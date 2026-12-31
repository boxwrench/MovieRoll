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
# Added in December 2026 by boxwrench for AMD ROCm. Not an official Tencent release.

"""ROCm fallback for the streaming VAE using matrix multiplication over temporal windows."""

import torch
from torch.nn import functional as F


def temporal_conv(conv, x):
    if (conv.groups != 1 or conv.stride[0] != 1 or conv.dilation[0] != 1
            or conv.padding[0] != 0 or conv.padding_mode != 'zeros'):
        return conv(x)
    depth = conv.kernel_size[0]
    if any(conv.padding) or any(d != 1 for d in conv.dilation):
        return conv(x)
    # The streaming VAE pads before calling the convolution. Lay out
    # [time, height, width, channels] patches in the same order as the
    # flattened weights and limit temporary storage to one strip.
    kh, kw = conv.kernel_size[1:]
    sh, sw = conv.stride[1:]
    weight = conv.weight.permute(0, 2, 3, 4, 1).reshape(conv.out_channels, -1)
    patches = x.permute(0, 2, 3, 4, 1).contiguous().unfold(1, depth, 1).unfold(2, kh, sh).unfold(3, kw, sw)
    patches = patches.permute(0, 1, 2, 3, 5, 6, 7, 4)
    frames = []
    for frame in patches.unbind(1):
        rows = max(1, (64 * 1024**2) // (frame[0, 0].numel() * frame.element_size()))
        strips = [F.linear(strip.flatten(3), weight, conv.bias) for strip in frame.split(rows, dim=1)]
        frames.append(torch.cat(strips, dim=1).permute(0, 3, 1, 2))
    return torch.stack(frames, dim=2)
