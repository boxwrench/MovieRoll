# Strix Halo plan

**Goal:** the best open video option for Strix Halo owners. Stay at 864x480. Log every test, failures included.

**Starting point:** 3 min 33 s to generate a 5-second clip, 3 min 45 s with loading.

**Target to beat:** MiniMax H3 with 8-bit weights in ComfyUI. Published, 832x480, 5.2 s, models loaded:
[4.8 min at 8 steps](https://zenn.dev/firemio/articles/minimax-h3-evo-x2-local?locale=en). At 4 steps the same per-step time gives
about 3 min (estimate). So MovieRoll likely beats 8-step H3 and trails 4-step H3 on short clips. H3 stops at about 15 seconds.

## 1. Settle the comparison
- [ ] Run 4-step 8-bit H3 on the same machine with the duck, bee and terminal prompts. Record time, memory and picture.
- [ ] Render the 45-second robot. Expected 35 to 40 min, from the R9700's 6 min 38 s.

Decision: if 4-step H3 is faster and looks as good on short clips, aim this port at long clips.

## 2. Attention, about 60% of sampling
- [ ] Try sparse thresholds between 0.5 and 1.0 and compare pictures. 1.0 was too rough on the R9700.
- [ ] Use sparse attention for the clean-history passes and shorter windows, which are dense today.
- [ ] Test skipping history that barely changes the picture, starting with the 6 full-history blocks.

## 3. Repeated work
- [ ] Measure how much each block changes between denoising steps, then reuse the ones that hardly change.
- [ ] Try 4 denoising steps instead of 5. The model was distilled for 5, so quality may drop.

## 4. Smaller kernel gains
- [ ] Port the merged input kernels to the RDNA 3 matrix layout. Expected gain: a few percent.
- [ ] Profile the time not covered by attention and matrix layers.

## 5. Make it usable by others
- [ ] Test long clips on memory, and state whether 64 GB is enough.
- [ ] Test image-to-video.
- [ ] Clean install on a second machine, or a tester's report.

## Tried, no gain
- Keeping the history on the GPU: 210.0 s against 209.6 s. The offload copies are not a bottleneck, even with shared memory.
- Turning sparse attention off: 14% slower, so it stays on.
