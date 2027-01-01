# MovieRoll on Strix Halo (work in progress)

Port of the [R9700 setup](AMD_R9700.md) to the built-in GPU of the Ryzen AI Max+ 395 (Radeon 8060S, gfx1151, RDNA 3.5).
It renders 5- to 45-second clips. Tuning continues. See the [plan](STRIX_HALO_PLAN.md).

Tested on one 128 GB machine with Linux. Timings below had the GPU power level set to `manual` and the fabric clock at its top level.

## Install

```bash
uv venv --python 3.12 .venv-rocm
uv pip install --python .venv-rocm/bin/python --no-deps \
  --index https://stable.repo.amd.com/rocm/whl-next/ --index-strategy unsafe-best-match \
  -r requirements-rocm-strix.txt
```

uv 0.14.0 rejects `rocm-sdk-core` 10.2.0 (`Invalid entry point name "amdclang++"`). uv 0.12.3 installs it.
Weights are the same as for the R9700. Run `scripts/run_strix_halo.sh 'prompt'`. It ignores other AMD GPUs.

## Presets

```bash
PRESET=fast scripts/run_strix_halo.sh 'prompt'
```

| `PRESET` | Steps | Attention computed exactly | Decoder | 5-second clip, in total |
|---|---:|---|---|---:|
| `quality` | 5 | all | full | 309 s |
| `balanced` | 3 | 50% of the history and image | tiny | 107 s |
| `fast` | 3 | 30% of the history and image | tiny | 92 s |

Dog prompt, 864x480, 129 frames, on a fresh install, kernels already compiled. `fast` is the median of three runs, `balanced` of two, `quality` one run. The full decoder takes about 100 s of `quality`;
`TINY=1 PRESET=quality` avoids that with a slightly softer picture. Without `PRESET` the script works as before:
5 steps and comfy-kitchen's sparse attention at 0.5.

`balanced` and `fast` need the separate **strix-attention** kernels (AGPL-3.0), built, in a folder next to this one or in `STRIX_ATTENTION`. They are not published yet.
`quality` uses them too when it finds them, and otherwise runs slower.

To render several prompts without loading the models again each time, pass a CSV with the columns `index`, `seed` and `prompt` in place of the prompt. Three clips took 271 s, against about 288 s one by one,
and were identical to separate renders. Videos are written at the end, after all the rendering.

Known problems:

- The subject or camera often drifts to the right, and the subject can leave the frame.
- `balanced` and `fast` change details, and sometimes what happens in a scene. Objects can appear twice or go missing.
- Three steps leave more of a fine line pattern in grass than five.
- Tested on one 128 GB machine. Image-to-video has not been tested on this chip.

## Results so far

`experiments/r9700/parity.py` passes: INT8 linear error 1.7e-3, RGB convolution 1.2e-3, INT8 attention 1.5e-2 on random data.

`experiments/strix-halo/layer_speed.py`, median, with an idle model server resident on the Strix Halo GPU:

| Step | R9700 | Strix Halo | Slower by |
|---|---:|---:|---:|
| INT8 linear 2048 to 6144 | 1.11 ms | 6.22 ms | 5.6x |
| INT8 linear 2048 to 8192 | 1.63 ms | 8.25 ms | 5.1x |
| INT8 linear 8192 to 2048 | 1.96 ms | 9.05 ms | 4.6x |
| INT8 linear 2048 to 2048 | 0.51 ms | 2.66 ms | 5.2x |
| INT8 attention 8100 x 8100 | 3.68 ms | 18.04 ms | 4.9x |
| INT8 attention 8100 x 24300 | 10.33 ms | 53.75 ms | 5.2x |
| Memory copy | 492 GB/s | 207 GB/s | 2.4x |

## First clips

129 frames, 864x480, seed 930, the duck prompt, sparse attention 0.5, tiny decoder. One run each:

| Run | Sampling | Decode + MP4 | Total with loading | Peak GPU memory |
|---|---:|---:|---:|---:|
| First run, compiles kernels | 213.3 s | 13.1 s | 244 s | 16.4 GiB |
| Warm, first version | 209.6 s | 3.7 s | 225 s | 16.4 GiB |
| Warm, text trim, merged inputs and our matrix kernel, the current default | 197.2 s | 2.1 s | 211 s | 15.5 GiB |
| Warm, history kept on the GPU (`VRAM_MODE=32gb`) | 210.0 s | 2.1 s | 224 s | 18.4 GiB |
| R9700, same prompt and seed | 34.6 s | 1.6 s | 47 s | 15.9 GiB |

The picture shows the same scene and motion as the R9700's, with small background differences (SSIM 0.80). No black frames.

## History rebuilds: a bug fixed on December 31

MovieRoll rebuilds its history at every prompt change and after 18 cached chunks. Before this fix, a rebuild read weights that our matrix kernel had
reordered, so the history was wrong. **If you made a Strix Halo clip with several prompts, or a single-prompt clip longer than about 12 seconds, with commit
b332309, update and render it again.** Short single-prompt clips are not affected.

Rebuilds also used PyTorch's slower attention. They now use the same kernels as the rest of the rollout. Two prompts, 129 frames, 3 steps, dense attention,
with an attention kernel that is not in this branch: 172.8 s to 115.1 s sampling. The two videos have an SSIM of 0.99. `MOVIEROLL_FAST_REBUILD=0` brings the old path
back. `experiments/strix-halo/weight_order_check.py` tests the fix.

## Fewer steps, sparse attention and memory

One run each, 864x480, December 31. "External" means attention kernels that are **not in this branch**, loaded with
`MOVIEROLL_ROCM_ATTENTION=external` and `MOVIEROLL_ATTENTION_MODULE=<module>`. With this branch alone, expect longer times.

| Clip | Steps | External attention | Sampling | Total |
|---|---|---|---:|---:|
| Duck, 129 frames | 5 | dense | 192.7 s | 207 s |
| Duck, 129 frames | 3 | dense | 111.6 s | 125 s |
| Duck, 129 frames | 3 | 30% exact | 86.1 s | 100 s |
| Dog, 129 frames | 3 | dense | 112.8 s | 126 s |
| Dog, 129 frames | 3 | 50% exact | 100.7 s | 114 s |
| Dog, 129 frames | 3 | 30% exact | 86.2 s | 100 s |
| Dog, 129 frames | 3 | 30% exact, history too | 79.7 s | 93 s |
| Robot, 721 frames, 4 prompts | 5 | dense | 1,411.6 s | 1,439 s |
| Robot, 721 frames, 4 prompts | 3 | dense | 782.9 s | 810 s |
| Robot, 721 frames, 4 prompts | 3 | 30% exact | 571.8 s | 599 s |
| Robot, 721 frames, 4 prompts | 3 | 30% exact, history too | 535.5 s | 563 s |

- **3 steps** is a recipe choice, not a faster kernel. Set `denoising_step_list` to `[1000, 600, 200]` and `window_size` to 3 in a copy of the
  checkpoint's `config.json`. `[1000, 700, 400]` left vertical lines in grass. 5 steps still has the cleanest fine texture.
- **`MOVIEROLL_ATTENTION_KEEP`**, for example 0.3, is passed to the external module as `keep`: the share of keys to compute exactly for noisy
  image queries. Text keys are always exact. `auto` uses a share per layer, which was no faster than 0.3 beyond noise. History stays dense. Stills of the dog and duck look equally clean, but details differ (SSIM 0.76 to 0.84).
- **`MOVIEROLL_HISTORY_KEEP`**, off by default, does the same for clean chunks entering the history. It saves about 5 s on a short clip. In our one long test a second robot
  appeared and a flower was missing, so we leave it off. One seed does not show whether this setting caused it.
- **`MOVIEROLL_MEMORY_SLACK_GIB`**, default 3, returns unused allocator memory while the history grows. Before it, a 30-second single-prompt clip peaked at 53.5 GiB here.
  On the R9700 the same growth filled the card, and the driver reset. `0` turns it off.
- The camera or subject often drifts to the right, at every step count.

## Where the time goes

Profiled runs, which add a few seconds:

| | Strix Halo | R9700 |
|---|---:|---:|
| Sampling, sparse attention 0.5 | 214.9 s | 35.9 s |
| Sampling, dense attention | 246.4 s | 43.2 s |
| Sparse attention, 32,400 x 47,024 tokens, per call | 354 ms | 55 ms |
| Dense attention, same size, per call | 452 ms | 76 ms |

Attention is about 60% of sampling. Dense attention reaches about 28 trillion operations a second and the matrix layers 26 to 36.
Other projects report 35 to 45 on this chip, so there is room to improve. See the [survey](STRIX_HALO_PRIOR_ART.md).

`MOVIEROLL_STRIX_LINEAR=0` switches our matrix kernel off. It reorders each weight in place at first use, so it needs the model to stay in
GPU memory, which is the default here.
