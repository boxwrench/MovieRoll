# Strix Halo plan

**Goal:** make MovieRoll the best open option on Strix Halo for long single shots. Stay at 864x480.

**Why long shots:** LTX-2.5 makes a 5-second clip with sound in about 2 minutes, with twice the pixels
([survey](STRIX_HALO_PRIOR_ART.md)). MovieRoll will not win short clips. We found no other engine here making one continuous shot
beyond about 15 seconds.

**Method:** freeze a baseline, change one thing, compare the picture, keep failures. Mark every number measured, calculated or
inferred. Exact changes must give identical video. Approximate ones need a side-by-side.

**Baseline, measured:** duck, 129 frames, seed 930: 209.6 s sampling, 225 s total, 16.4 GiB. Repeat spread 0.2%.

H3 is compared through published numbers only. We do not run it here.

## Contributor ledger, measured

Sampling 208.8 s with profiling, sparse 0.5 and the separate attention kernel, before the merged input kernels. 203.9 s, or 98%, is itemized:

| Part | Time | Share |
|---|---:|---:|
| Sparse attention, windows of 16,000 tokens and up | 110.4 s | 53% |
| Matrix layers | 57.4 s | 27% |
| Dense attention | 21.4 s | 10% |
| Normalize, scale and shift | 7.1 s | 3% |
| Gate and add | 3.5 s | 2% |
| Query and key packing | 3.1 s | 1% |
| Text attention | 1.0 s | 0.5% |
| Not itemized | 4.9 s | 2% |

## Results

Duck, 129 frames, seed 930, 5 steps, one run each. "Sampling" leaves out loading, prompt encoding and decoding.

| Stack | Sampling | Total |
|---|---:|---:|
| Starting point | 209.6 s | 225 s |
| Trim padded text, 1,256 rows to 512 (44 real). Pixel-identical | 207.0 s | |
| Also merged input kernels, sparse 0.5 only from 16,000 tokens | 201.2 s | 215 s |
| **This branch: also our matrix kernel** | **197.2 s** | **211 s** |
| With a separate attention kernel, sparse 0.5 | 193.1 s | 207 s |
| With a separate attention kernel, full attention everywhere | 197.9 s | 211 s |
| The same with our matrix kernel | 192.7 s | 207 s |

The separate kernel started from Unsloth's INT8 attention, whose files are marked AGPL-3.0. It is not part of this repository and
is not published. `MOVIEROLL_ROCM_ATTENTION=external` with `MOVIEROLL_ATTENTION_MODULE` loads any attention module you install.

45-second shot, 1,089 frames, sparse 0.5, before the merged kernels: 2,833 s sampling, 2,869 s total, 25.1 GiB.

Recipe options change the picture and are not stack results: 4 steps with sparse 0.5 takes 154.8 s, top 30% took 192.9 s and top 20%
took 167.6 s with older kernels.

### Speed limit

`experiments/strix-halo/kernels/peak.hip` runs only the matrix instructions. With zeros it reaches 56 T ops/s at 2.9 GHz. With random
data our 85 W machine drops to 2.35 GHz and 43 to 44 T. Machines with a higher power limit should be faster. We have not tested one.

### Matrix layers, 34,020 rows

| Layer | comfy-kitchen | `strix_linear.hip` |
|---|---:|---:|
| 2,048 to 6,144 | 24.1 to 25.1 ms | 22.4 ms |
| 2,048 to 2,048 | 8.5 to 8.6 ms | 7.8 ms |
| 2,048 to 8,192 | 33.3 to 33.4 ms | 30.9 ms |
| 8,192 to 2,048 | 32.2 ms | 30.9 ms |

These times leave out quantizing the input. With it, the four layers take 88.0 ms, against 93.8 ms with merged inputs only and
107 ms with separate steps. Errors stay at 5e-4 to 1e-3. Rounding differs in the last digit, so the video is close to the earlier one
and not identical (SSIM 0.85 to 0.90).

### Failed

| Idea | Result |
|---|---|
| Matrix layers in passes of 1,024 to 16,384 rows | 1 to 20% slower |
| Reuse a block's output from the previous step | outputs change by 19 to 92%, median per block |
| Keep the history on the GPU | 210.0 s, no gain |

## Work list

| # | Lead | Kind | Status |
|---|---|---|---|
| 1 | Our matrix kernel, with codes and weights in its order | near exact | done |
| 2 | Full attention as the default, if its cost matches sparse 0.5 | better picture | possible with the separate kernel: 192.7 s. Not with comfy-kitchen's yet |
| 3 | One call for a whole block | exact | after 1 |
| 4 | Image-to-video, 64 GB machines, clean install | release | not started |
