# Strix Halo plan

**Goal:** make MovieRoll the best open option on Strix Halo for long single shots. Stay at 864x480.

**Why long shots:** LTX-2.5 makes a 5-second clip with sound in about 2 minutes, with twice the pixels
([survey](STRIX_HALO_PRIOR_ART.md)). MovieRoll will not win short clips. We found no other engine here making one continuous shot
beyond about 15 seconds.

**Method:** freeze a baseline, change one thing, compare the picture, keep failures. Mark every number measured, calculated or
inferred. Exact changes must give identical video. Approximate ones need a side-by-side.

**Baseline, measured:** duck, 129 frames, seed 930: 209.6 s sampling, 225 s total, 16.4 GiB. Repeat spread 0.2%.

## Contributor ledger, measured

Sampling 214.9 s with profiling: attention about 130 s, matrix layers and everything else about 85 s. The profiler prints only the 16
largest items, so the second part is not itemized yet.

## Work list

| # | Lead | Kind | Expected | Cheapest test |
|---|---|---|---|---|
| 1 | Full ledger that adds up to the total | attribution | none by itself | print every timed item |
| 2 | Matrix layers in passes of about 4,000 rows | exact | up to 18% of the widest layer | `layer_speed.py` at 4k, 8k, 32k rows |
| 3 | Unsloth's INT8 attention kernel (Apache 2.0) | near exact | up to 20% of dense attention | time both at 32,400 x 47,024 |
| 4 | Fused norm, scale and quantize for the RDNA 3 layout | exact | a few percent | port `rocm_fused.py` |
| 5 | Sparse top-k 20% as in RiverFlash, against our threshold | approximate | large | one duck render, side by side |
| 6 | Reuse blocks that barely change between steps | approximate | unknown | log the change per block |
| 7 | 45-second robot render | baseline for the goal | 35 to 40 min | one run |

Order: 1, 2 and 3 first. They are quick and do not touch quality. Then 7, then 5 and 6.

## Results

| Test | Result | Status |
|---|---|---|
| Trim padded text, 1,256 rows to 512 (44 real) | Pixel-identical, 209.6 to 207.0 s, 1.3%. No gain on the R9700 | valid, small |
| History kept on the GPU | 209.6 to 210.0 s | no gain |
| Sparse attention off | 214.9 to 246.4 s, profiled | keep sparse on |
