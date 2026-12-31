# R9700 experiment log

Work from 30 December 2026 on one Radeon AI PRO R9700 (gfx1201, 32 GB), PyTorch 2.14.0+rocm10.2.0, distilled INT8 T2V,
864×480 at 24 fps. Every timing is one run and includes model loading unless it says otherwise. Quality notes cover two scenes:
a rubber duck (seed 930) and a potter (seed 41).

## Result

| Step, 129-frame duck | Sampling | Decode + MP4 | Total | Peak card VRAM |
|---|---:|---:|---:|---:|
| First working ROCm 10.2 setup | 101.3 s | 113.8 s | 229.6 s | 19.3 GiB |
| Fused FP16 decoder | 101.3 s | 29.5 s | 145.6 s | 19.2 GiB |
| INT8 attention | 68.7 s | 29.5 s | 112.4 s | 18.4 GiB |
| Skipped tail chunks, fast last decoder layer | 53.3 s | 25.3 s | 92.5 s | 15.5 GiB |

| Step, 241-frame potter | Sampling | Decode + MP4 | Total |
|---|---:|---:|---:|
| All of the above | 109.8 s | 47.3 s | 172.7 s |
| comfy-kitchen matrix kernels | 95.8 s | 47.4 s | 158.1 s |
| Sparse attention, tau 0.5 (now the default) | 79.9 s | 47.5 s | 142.2 s |
| Sparse attention, tau 1.0 (not recommended) | 68.4 s | 47.5 s | 130.9 s |

## Current defaults

| Setting, 129-frame duck | Sampling | Decode + MP4 | Peak card VRAM |
|---|---:|---:|---:|
| Dense attention, full decoder | 45.4 s | 25.3 s | 16.4 GiB |
| Dense attention, tiny decoder | 46.7 s | 3.3 s | 16.4 GiB |
| Sparse 0.5, tiny decoder | 38.7 s, 38.8 s | 1.5 s, 1.3 s | 16.7-17.0 GiB |
| Plus merged input steps | 34.5 s, 35.1 s | 1.7 s, 2.1 s | 15.9 GiB |

The whole command took 47.4 s with the defaults and 85.0 s with the first row's settings.

## What helped

**Native allocator.** `expandable_segments:True` gave NaN latents and black video. Turning it off before Python starts fixed it. The
exact driver fault was not found.

**Fused FP16 decoder.** Upstream's decoder kernels contain no NVIDIA assembly but were switched off with the ones that do. Decoding
went from about 3.5 s to 0.9 s per latent frame. No 8-bit pixel differed by more than 2 levels on saved latents.

**INT8 attention.** Attention was about 62% of sampling. comfy-kitchen's INT8 attention was 1.87× faster on the largest calls, with
about 0.9% relative error. The same seed gives a slightly different video.

**Skipped tail chunks (`--trim-tail`).** The rolling window is kept full past the last requested chunk, and those extra chunks are
discarded: 10 of 50 chunk-passes at 129 frames, 10 of 25 at 49. Kept chunks attend to them, so skipping them is an approximation.
The duck's last 16 frames had about 12% less fine detail. A side-by-side viewing showed no visible difference.

**Last decoder layer.** The 128-to-3-channel convolution took 146 ms through MIOpen. Padded to 128 outputs, it runs on the fused
kernel. No 8-bit pixel changed by more than 1 level.

**comfy-kitchen matrix kernels.** Four image layers of one block, 34,020 rows:

| Kernel | Time | Relative error |
|---|---:|---:|
| MovieRoll INT8 (Triton) | 38.0 ms | 0.9% |
| BF16 `F.linear` | 27.8 ms | 0.3% |
| comfy-kitchen INT8 | 20.6 ms | 0.9% |

The first version made renders slower. The gate-and-add step after each layer took 0.8 ms alone but 14.6 ms in a rollout, where it
made large temporary tensors. MovieRoll's kernel fuses that step, so the cost had been hidden. An in-place version fixed it. Time new
kernels inside a rollout as well as alone.

**Where sampling time goes.** 129 frames, sparse attention, timed with synchronization after every operation (42.3 s in total):
sparse attention 18.0 s, matrices 10.1 s, normalize and scale 2.2 s, gate and add 1.2 s, projection split and rotary 0.9 s, and
history passes 6.5 s.

**Merged input steps.** On gfx1201 the input steps ran as separate passes: layer norm, scale and shift, then INT8 conversion, and GELU
through a 560 MB temporary. One kernel now does each group and writes the 128x128 tiles that comfy-kitchen's matrix kernel reads.
Four image layers at 34,020 rows went from 24.0 to 18.9 ms. Error against float weights was unchanged at 0.66-1.03%. Sampling fell
about 10%, from two alternating runs. The same seed gives a slightly different video.

## What needs judging by eye

**Sparse attention.** comfy-kitchen's `sol_attn` attends to selected 64-token blocks and pools the rest. Text is always attended
exactly, and clean history is written with dense attention. Relative error on sampled calls was about 9% at tau 0.5, against 0.8% for
dense INT8. Both potter clips moved less than the dense one. At 1.0 the fingers tangled near the end.
`images/sparse-10s.jpg` shows, from top to bottom: before the new kernels, new kernels, tau 0.5, tau 1.0.

**Tiny decoder (`--tiny-decoder`, on by default in the launcher).** [TAEHV](https://github.com/madebyollin/taehv) 9055eee has decoders for the
HunyuanVideo 1.5 latent format. One 241-frame potter latent, decoded to MP4:

| Decoder | Time | Peak allocated | SSIM / PSNR against full |
|---|---:|---:|---:|
| Full, fused FP16 | 48.3 s | 8.9 GiB | |
| `taehv1_5_super` | 2.4 s (7.6 s on the first run) | 0.7 GiB | 0.984 / 41.8 dB |
| `taehv1_5` | 2.2 s (4.4 s on the first run) | 0.4 GiB | 0.976 / 39.5 dB |

`taehv1_5_super` had about 5% less fine detail by Laplacian variance. One scene only.

## What did not help

| Idea | Outcome |
|---|---|
| Trim padded text rows (1,256 rows, 44 real) | Identical output, no speedup |
| Keep the KV cache on the GPU | Identical output, no speedup, 4.5 GiB more memory (tested together with the row above) |
| Fold the temporal convolution into conv2d | About 10% on the old decoder, replaced by the fused decoder |
| Two latent frames per decode chunk | No speedup, more memory |
| Reuse the last sampling step's K/V as history | Rejected without a render. That step sees the chunk at timestep 556 of 1000. Its K/V differed from the clean history by 44-135% over 28 chunks. The history pass is about 14% of sampling |
| History on the GPU, tested again with the faster kernels | Identical video, 38.6 s against 38.7 s, 2.2 GiB more memory |
| comfy-kitchen's resident tiled weights | Identical output, under 2% faster |
| comfy-kitchen's `residual` argument | Not merged on HIP, according to its source. Not timed |
| Radiance 2.14.0 RDNA 4 attention | Slower at these sizes. 34,020 queries by 42,120 keys, synthetic data: comfy-kitchen INT8 73.3 ms, Radiance INT8 scores 97.4 ms, INT8 scores with FP8 values 79.4 ms (its input conversion was done in PyTorch and is included) |
| comfy-kitchen `fp16_conv3d` in the decoder | About 10% faster than the fused kernel on its own. Not tried in a render |

## Long clips

One short prompt, before the comfy-kitchen matrix kernels:

| Frames | Sampling | Decode + MP4 | Total | Peak card VRAM |
|---|---:|---:|---:|---:|
| 241 (10 s) | 109.8 s | 47.3 s | 172.7 s | 22.3 GiB |
| 721 (30 s) | 364.5 s | 144.7 s | 523.6 s | 31.2 GiB |
| 1,441 (60 s) | 749.8 s | 300.0 s | 1,063.8 s | 31.2 GiB |

All frames were present and none were black. Sharpness fell by about half after 2 seconds, then held. The bowl's rim turned ragged
from about 15 seconds and had spikes by the end (`images/short-prompt-60s.jpg`).

**Prompt test.** The short prompt broke the repository's own [prompt guide](../../agent/streaming-video-prompt-rewrite/SKILL.md): about
30 words, a push-in camera and one action for a minute. `prompts/potter-6-events.json` has six events of about 10 seconds and passes
the guide's validator. `prompts/potter-1-detailed.json` holds only the first event for the full minute.

1,441 frames, seed 41, with the comfy-kitchen matrix kernels, one run each:

| Prompt | Sampling | Total | Peak card VRAM | Rim | Clay at the base |
|---|---:|---:|---:|---|---|
| Short (older kernels) | 749.8 s | 1,063.8 s | 31.2 GiB | Ragged from 15 s, spikes by 60 s | Not compared |
| One detailed prompt | 666.5 s | 981 s | 31.1 GiB | Smooth in sampled frames, small nick at 60 s | Ragged from about 35 s |
| Six events | 691.3 s | 1,013 s | 31.7 GiB | Smooth in sampled frames | Jagged from about 20 s, teeth by 60 s |

Both longer prompts kept most of their opening sharpness and held their colour. The single detailed prompt fixed the rim as well, so
the detail and fixed camera seem to matter more than changing events. The events were followed: sponge, wooden tool, leather, hands
away. In both clips the bowl widened at the base and the apron drifted from navy to teal. Neither prompt described the clay around
the base. This is one seed and one scene, judged from frames 5 seconds apart. Memory is close to the card's limit at this length.

## Prompt and subject tests

Current defaults, one clip each, judged from sampled frames. The 177-frame clips use seed 41 and took 64-65 s in total.

| Clip | Frames | Outcome |
|---|---:|---|
| Duck, short prompt | 241 | 85 s in total. The duck leaves on the right by about 4 s and returns facing left |
| Duck, detailed fixed-camera prompt | 241 | 86 s in total. The duck still leaves and returns, although the prompt keeps it centered |
| Bee in a crowd | 177 | Detailed bee and convincing crowd. The camera pulls back instead of tracking, and the bee is briefly missing |
| Anime duel | 177 | Clean, steady line art and both fighters keep their design. They swing in place more than they clash |
| Space station and nova | 177 | Sharp station with a turning ring. The star glows and flares but does not blow apart. The camera drifts in |
| "HELIOS" on the hull | 177 | Spelled correctly. The word turns out of view with the hull and returns intact |
| Three terminal lines | 177 | All three lines readable, including `01:0001:3450`. One phrase is repeated. The text is complete from the first frame instead of being typed |

**Image-to-video.** `distilled/i2v-int8` ran without code changes: 129 frames in 59 s, with 32.5 s of sampling. From a still of the duck it
matched the picture, then the duck swam almost out of frame by 5 s.

### Anime action, prompt and starting picture

Motion is the mean frame-to-frame change from one script. It counts camera movement and flicker too. Seed 41, one clip each.

| Clip | Frames | Sampling | Total | Motion |
|---|---:|---:|---:|---:|
| First duel prompt, mostly appearance | 177 | 51.4 s | 64 s | 4.92 |
| Action prompt with named moves | 177 | 51.5 s | 64 s | 9.71 |
| The same, dense attention | 177 | 62.2 s | 75 s | 10.02 |
| Three events | 177 | 58.1 s | 74 s | 7.95 |
| Action prompt, text only | 129 | 35.4 s | 48.6 s | 8.88 |
| Action prompt, image-to-video from a drawn key frame | 129 | 33.3 s | 57.2 s | 11.71 |

Naming the moves doubled the motion. Sparse attention was not the cause of weak action. The 177-frame runs misspelled the animator's
name (Yoshinari for Yoshinori Kanada). The 129-frame runs and the saved prompts have it right. Peak VRAM was 15.1 GiB for
image-to-video and 15.9 GiB for text-to-video. Image-to-video took about 9 s longer in total although sampling was shorter.

### MovieRoll, Paiton H3 and Paiton LTX-2.5

Same three prompts, no reference picture, seed 41, one clip each, one R9700 at 300 W. VRAM is the card's use sampled every 0.1 s.

| Model | Size, frames | Generation | Including loading | Peak VRAM |
|---|---|---:|---:|---:|
| MovieRoll INT8, current defaults | 864x480, 129 | 36.6-37.0 s | 48-50 s | 15.9 GiB |
| MiniMax H3 Turbo4 | 864x480, 124 | 29.3-29.6 s | 59 s | 24.9 GiB |
| LTX-2.5 distilled | 1280x704, 121 | 18.1-18.5 s | 50-51 s | 26.1-27.7 GiB |
| LTX-2.5 distilled | 896x512, 121 | 9.3 s | 42 s | 26.0 GiB |

MovieRoll's generation time is sampling plus decoding, because no server mode was tested. The others are full requests with the
model loaded, and they also make audio. H3's HTTP server requires a reference, but its `serve` mode accepted an empty list.

Judged from sampled frames: MovieRoll had the cleanest anime drawing, H3 and LTX had more action with smeared or broken shapes. H3 kept
the bee centered as asked, MovieRoll's bee left the frame, and LTX's bee looked soft and partly see-through. H3 typed all three text lines
correctly letter by letter. MovieRoll spelled them correctly with one repeated phrase and no typing. LTX misspelled them.

### Two renders at once

Two 129-frame processes on the one R9700, both with `--vram-mode 16gb`, seed 41, current defaults.

| Run | Sampling | Total | Peak VRAM |
|---|---:|---:|---:|
| One | 35.7 s | 50.3 s | 15.7 GiB |
| Two together | 74.2 s and 74.5 s | 92.4 s for both | 31.1 GiB |

Both clips were complete, without black frames or GPU errors. Two clips took 92.4 s instead of about 101 s in a row, 8% less, and the gain
is only overlapped loading. Sampling is limited by computation, so filling the memory with a second render does not speed it up.
The 16 GB mode saved almost no memory on a 129-frame clip.

### Subjects drift out of frame

Moving subjects often leave the frame, usually on the right, even when the prompt says the camera tracks them. Checked by eye on sampled frames.

| Test | Outcome |
|---|---|
| Upstream's own golden retriever example, seeds 41, 7 and 930, current defaults | The dog leaves on the right every time. It returns with seeds 7 and 930 |
| The same, seed 41, dense SDPA attention, Triton kernels, untrimmed | Leaves the same way |
| The same, seed 41, BF16 model on the older runtime | Leaves the same way (540 s) |
| Robot on a stone, own camera wording, current defaults or dense | Zooms in and slides out |
| The same with SDPA, Triton kernels, untrimmed | Zooms in, does not slide out |
| Robot, upstream's exact camera sentence, all three settings | Whole robot stays in view, small move to the right in each |

The speed changes and the INT8 conversion are not the cause. It was not compared with an NVIDIA card. Use the exact sentences from
`agent/streaming-video-prompt-rewrite/SKILL.md` ("The camera remains static, keeping <subject> centered."). The validator accepts other
wording that works worse. Prefer a subject that stays in place. The bee, first anime, fox and first robot prompts did not use them.

A 45-second fox clip (1,089 frames, six events, own wording) took 387.9 s of sampling, 10.3 s of decoding and 417 s in total, with a
25.6 GiB peak. Scenery and fur stayed stable, but the head was out of frame for most of it. The first robot clip took 386.3 s, 10.5 s and
416 s at 25.4 GiB and left the frame repeatedly.

### Second comparison round and the 45-second robot

The bee and anime prompts were rewritten with upstream's camera sentences and rerun on all three models, seed 41. LTX ran at 896x512, its
closest size to 864x480 (11% more pixels).

| Model | Generation | Including loading | Peak VRAM |
|---|---:|---:|---:|
| MovieRoll | 36.6-37.0 s | 48 s | 15.9 GiB |
| MiniMax H3 Turbo4 | 29.3-29.5 s | 58-59 s | 24.9 GiB |
| LTX-2.5 distilled | 9.3-9.8 s | 41-42 s | 26.0-27.8 GiB |

All three kept both anime fighters in frame. MovieRoll drew them cleanest but they mostly hold their stance. MovieRoll's bee still left on
the right after about 4 s, H3's stayed centered, and LTX's was soft.

The third 45-second attempt (robot, six events, upstream wording, 1,089 frames) took 388.6 s of sampling, 9.3 s of decoding and 417 s in
total, with a 25.4 GiB peak. The robot leaves the frame twice in the first 20 s and then stays. Scene and design are stable, no black frames.

## Still open

- An INT8 or FP8 version of the full decoder. It takes about a third of the total time when used.
- Sparse attention on more scenes.
- Repeated timings, other gfx1201 cards, longer image-to-video clips, and any NVIDIA regression check.

## Scripts

Run them from the repository root with the environment from the [setup guide](../../docs/AMD_R9700.md). Use nothing else on the card at
the same time. Set `PYTORCH_ALLOC_CONF=expandable_segments:False` and `PYTHONPATH=.` first.

| Script | Purpose |
|---|---|
| `parity.py` | Fused kernels against PyTorch on random weights. Needs no checkpoint |
| `kernel_bench.py` | Matrix, convolution and attention kernels, using the INT8 checkpoint |
| `block_pieces.py` | Each step of one denoiser block |
| `profile_rollout.py` | A real render with per-pass times. `DEC=prof` adds per-operation times |
| `profile_levers.py` | `PROF=op`, `pass` or `out`: time per operation, per kind of pass, or outside the blocks |
| `merged_inputs_bench.py` | Merged input steps against separate ones |
| `tiny_decoder_bench.py` | Full and tiny decoders on one saved latent |
| `radiance_shim.hip`, `radiance_race.py` | Radiance's attention kernel against comfy-kitchen's |
| `clip_stats.py` | Sharpness, motion and colour over a clip |
