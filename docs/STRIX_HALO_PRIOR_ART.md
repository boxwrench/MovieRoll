# Video generation on Strix Halo: what others have done

Surveyed 2026-12-31. All timings are the authors' own, on 128 GB Ryzen AI Max+ 395 machines. We have not reproduced the clip times.
Sizes, steps and what counts as total differ, so compare with care.

## Timings

| Project | Model and setup | Clip | Time |
|---|---|---|---:|
| [Unsloth Studio](https://github.com/unslothai/unsloth/pull/25694) | LTX-2.5 distilled, INT8, sound, 8 steps | 1280x704, 121 frames | **122 s** warm |
| **This branch** | MovieRoll distilled, INT8, sparse, no sound | 864x480, 129 frames | **214 s**, 225 s with loading |
| [Gufo PR 2024](https://github.com/gufo-org/gufo/pull/2024) (closed) | H3, BF16, 4 steps | 960x544, 124 frames | 185 s, denoising only |
| [Unsloth, sd.cpp](https://github.com/unslothai/unsloth/pull/27528) | H3 Q4 GGUF, 4 steps | 864x480, 124 frames | 277 to 283 s |
| [firemio, ComfyUI](https://zenn.dev/firemio/articles/minimax-h3-evo-x2-local?locale=en) | H3 INT8, 8 steps, Windows | 832x480, 124 frames | 285 s |
| [RiverFlash](https://github.com/BlackRiver-AI/RiverFlash/blob/main/hip/RESULTS.md) | H3 INT8, 2 steps, 20% sparse, 4 reference pictures | 832x480, **311 frames** | 318 s |
| [Unsloth](https://github.com/unslothai/unsloth/pull/26191) | H3 INT8, 20 steps | 864x480, 124 frames | 653 s, 28.0 s per step |
| [Engine lab](https://github.com/hyukudan/strix-halo-engine-lab/blob/main/docs/models/minimax-h3/README.md) | H3 INT8, 6 steps, sparse, one machine | 1344x768, 124 frames | 651 s |
| [LightX2V PR 1921](https://github.com/ModelTC/LightX2V/pull/1921) (open) | H3 BF16, 4 steps, sparse, first frame | 768x1344, 243 frames | 703 s |
| [Unsloth](https://github.com/unslothai/unsloth/pull/27437) | Wan 2.2 14B Q4, 4 steps | 832x480, 81 frames | 83.7 s per step |
| [kyuz0 toolbox](https://kyuz0.github.io/amd-strix-halo-comfyui-toolboxes/) | Wan 2.2 14B FP16, 4 steps, ComfyUI, February | see workflow | about 2,010 s |

## Custom engines

| Engine | What it is | Licence |
|---|---|---|
| [Gufo](https://github.com/gufo-org/gufo) | C++ and HIP. Best public log of what helped and failed on this chip | check before reuse |
| [RiverFlash](https://github.com/BlackRiver-AI/RiverFlash) | C++ and HIP, H3 only, from Sfumato's Tela | Business Source 1.1, so ideas only |
| [Engine lab](https://github.com/hyukudan/strix-halo-engine-lab) | C++ and HIP, one machine or two over USB4 | check before reuse |
| [h3-hrx](https://github.com/zacharydenton/h3-hrx) | Rust with Loom kernels, H3 | Apache 2.0 |
| [Unsloth Studio](https://github.com/unslothai/unsloth) | PyTorch with Triton kernels tuned for gfx1151. Closest to our stack | Repository Apache 2.0, but the INT8 attention files are marked AGPL-3.0, so we do not include them |

We found no custom Strix Halo engine for Wan or LTX. Both run through PyTorch or stable-diffusion.cpp. Nobody appears to have
ported MovieRoll.

## Kernel speed, trillion operations a second

Calculated from published or measured times, counting two operations per multiply-add. INT8 and BF16 rates are not the same work.

| Kernel | Rate |
|---|---:|
| Ours, comfy-kitchen INT8 attention, 32,400 x 47,024 | 27.6 |
| [Unsloth INT8 attention](https://github.com/unslothai/unsloth/pull/23556), 15,431 rows | 34.8 |
| Gufo BF16 attention, September, 37,716 rows | 37.5 |
| Ours, INT8 matrix layers inside a render | 26 to 36 |
| Engine lab INT8 matrix layers | 37 to 45 |

**This corrects our first reading that the kernels were near the chip's limit.** Unsloth's attention
kernel measured 13 to 28% faster than comfy-kitchen's on our machine. Its files are marked AGPL-3.0, so this branch does not include it.

## Lessons to reuse

- **Few steps and sparse attention** give the largest gains everywhere. Both change the picture.
- **Work in passes of a few thousand rows** so activations stay in the 32 MiB system cache (Gufo). Tested here with
  comfy-kitchen's kernels: slower at every size.
- **Fuse the steps around each layer:** normalize, scale, quantize, multiply, add the residual (Gufo, LightX2V, Unsloth).
- **Failed for Gufo:** skipping low-weight attention tiles, sharing products with the CPU, Strassen, larger attention tiles.
- **Winograd convolutions** halved Wan's decode for Unsloth. Our tiny decoder already takes only 2 s.

## Licences

The [MiniMax H3 licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) excludes the United States, the European Union,
the United Kingdom and South Korea. MovieRoll's excludes the European Union, the United Kingdom and South Korea.
