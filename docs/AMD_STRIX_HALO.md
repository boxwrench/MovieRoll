# MovieRoll on Strix Halo (work in progress)

Port of the [R9700 setup](AMD_R9700.md) to the built-in GPU of the Ryzen AI Max+ 395 (Radeon 8060S, gfx1151, RDNA 3.5).
**No full video has been rendered yet.** Only the kernels have been checked.

## Install

```bash
uv venv --python 3.12 .venv-rocm
uv pip install --python .venv-rocm/bin/python --no-deps \
  --index https://stable.repo.amd.com/rocm/whl-next/ --index-strategy unsafe-best-match \
  -r requirements-rocm-strix.txt
```

uv 0.14.0 rejects `rocm-sdk-core` 10.2.0 (`Invalid entry point name "amdclang++"`). uv 0.12.3 installs it.
Weights are the same as for the R9700. Run `scripts/run_strix_halo.sh 'prompt'`. It ignores other AMD GPUs.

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

## To do

- Render 129 frames and compare the picture with the R9700.
- Write the merged input kernels for the RDNA 3 matrix layout. They use the RDNA 4 layout, so `merged` currently falls back to
  comfy-kitchen's separate steps.
- Keep the history and weights in place. CPU and GPU share memory, so the offload copies are wasted.
- Compare with MiniMax H3 on the same machine.
