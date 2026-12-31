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

"""Optional approximate decoder for HunyuanVideo 1.5 latents.

Architecture from TAEHV's `taehv1_5_super` (https://github.com/madebyollin/taehv), MIT License, Copyright (c) 2025
Ollin Boer Bohan. It takes the latents as the denoiser returns them, without the VAE scaling factor.
"""

import torch
from safetensors.torch import load_file
from torch import nn

LATENT_CHANNELS = 32
WIDTHS = (512, 256, 128, 64)
TIME_UPSCALE = (1, 2, 2)
PATCH = 2
# The first latent frame decodes to one video frame. The rest of its group is dropped.
STARTUP_FRAMES = 3


class MemoryBlock(nn.Module):
    """Residual block that also reads the previous frame."""

    def __init__(self, width):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(width * 2, width * 2, 7, padding=3, groups=width * 2, bias=False),
            nn.Conv2d(width * 2, width * 4, 1), nn.ReLU(inplace=True),
            nn.Conv2d(width * 4, width, 1, bias=False),
        )

    def forward(self, x, previous):
        return self.conv(torch.cat((x, previous), 1)) + x


class TimeGrow(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        self.conv = nn.Conv2d(width, width * stride, 1, bias=False)

    def forward(self, x):
        _, channels, height, width = x.shape
        return self.conv(x).reshape(-1, channels, height, width)


class TinyDecoder(nn.Module):
    """Decode `[1, C, T, H, W]` latents in slices, keeping the previous frame of every block between slices."""

    def __init__(self, path, device):
        super().__init__()
        layers = [nn.Conv2d(LATENT_CHANNELS, WIDTHS[0], 1, bias=False)]
        for width, following, stride in zip(WIDTHS, WIDTHS[1:], TIME_UPSCALE):
            layers += [MemoryBlock(width) for _ in range(3)]
            layers += [nn.Conv2d(width, following * 4, 3, padding=1), nn.ReLU(inplace=True), nn.PixelShuffle(2),
                       TimeGrow(following, stride)]
        layers.append(nn.Conv2d(WIDTHS[-1], 3 * PATCH ** 2, 3, padding=1))
        self.decoder = nn.Sequential(*layers)
        weights = {k: v for k, v in load_file(path).items() if k.startswith("decoder.")}
        for index, layer in enumerate(self.decoder):
            if isinstance(layer, TimeGrow):
                # Checkpoints may store more time steps than this decoder uses. The last ones apply.
                key = f"decoder.{index}.conv.weight"
                weights[key] = weights[key][-layer.conv.out_channels:]
        self.load_state_dict(weights)
        self.to(device, torch.float16).to(memory_format=torch.channels_last).eval().requires_grad_(False)
        self.device = torch.device(device)

    @torch.inference_mode()
    def iter_decode(self, latents, slice_frames=4):
        """Yield CPU pixel slices in [-1, 1], shaped `[1, 3, T, H, W]`."""
        if latents.ndim != 5 or latents.shape[0] != 1 or latents.shape[1] != LATENT_CHANNELS:
            raise ValueError(f"The tiny decoder needs [1, {LATENT_CHANNELS}, T, H, W] latents, got {tuple(latents.shape)}")
        memory = {}
        for start in range(0, latents.shape[2], slice_frames):
            x = latents[0, :, start:start + slice_frames].transpose(0, 1).to(self.device, torch.float16)
            for index, layer in enumerate(self.decoder):
                if isinstance(layer, MemoryBlock):
                    first = memory.get(index, torch.zeros_like(x[:1]))
                    memory[index] = x[-1:].clone()
                    x = layer(x, torch.cat((first, x[:-1])))
                else:
                    x = layer(x)
            x = nn.functional.pixel_shuffle(x, PATCH).clamp_(0, 1)
            if start == 0:
                x = x[STARTUP_FRAMES:]
            pixels = (x.transpose(0, 1)[None] * 2 - 1).cpu()
            if not torch.isfinite(pixels).all():
                raise FloatingPointError("The tiny decoder returned non-finite pixels; aborting video export")
            yield pixels
