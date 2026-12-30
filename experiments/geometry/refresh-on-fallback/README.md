# Refresh the proof during a necessary fallback

**A receiver direction that changed once turned an 18.74% loss into a 63.31% saving against direct evaluation.** When the old summary could no longer decide, the shader used the 64 taps it had to read anyway to update the summary. The next six batches skipped the entire filter. With alternating directions the very same update rule made every subsequent query fail the fast test.

[Earlier receiver-aligned proof](../receiver-plane/) · [Shader](refresh.slang) · [Host and independent state replay](refresh.cpp) · [Timings](results/timings.csv) · [Per-batch counts](results/check.csv) · [Registers](results/stats.csv)

## Avoid a separate first pass

For each tap compute $e=D(x,y)-bx-cy$ using the current integer receiver slopes. Compare it to the intercept $a$ and simultaneously retain its minimum and maximum. The first batch thus produces the exact passing count and a reusable four-word summary. These receiver-aligned slopes are integers, so the factor of seven used in the earlier general plane representation cancels.

Let $(b_0,c_0)$ be the stored slopes. For the current receiver, add the extrema of $(b_0-b)x+(c_0-c)y-a$ to the stored extrema. A nonnegative lower bound proves 64 passes. A negative upper bound proves zero. Otherwise count all taps. If the slope has changed, this fallback can also yield the new residual range. Substituting any such summary preserves correctness while base depth is fixed. The decision to replace one affects future cost.

Four policies use the same initial shader.

- **Fused** leaves the original summary in place.
- **Refresh** rewrites it on any unresolved query with changed slopes.
- **Threshold** requires at least one slope component to differ by three or more integer units.
- **Uniform** rewrites it only on a changed-slope fallback returning 0 or 64. If the identical receiver repeats, only those answers can be proved by the new summary. A change of intercept can make a previously mixed result uniform.

The last three include a compute barrier between successive batches even when no tile needs updating. Fused needs only the barrier after the first pass. All comparisons include setup.

## Eight-batch totals in microseconds

Every sequence starts cold. The separate build uses the original receiver-aligned construction. Five and Choose use the [robust depth fits](../receiver-plane/), independent of the first receiver.

| Path | Direct | Five | Choose | Separate | Fused | Refresh | Threshold | Uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stable | 1588.928 | 527.712 | 458.816 | 398.432 | 382.848 | 380.256 | 380.064 | 379.872 |
| Jump after one | 1588.608 | 713.664 | 645.312 | 1886.304 | 1686.272 | **582.848** | 583.424 | 584.000 |
| Mixed first view at new slope | 1588.704 | 898.496 | 830.944 | 1886.112 | 1685.248 | **582.400** | 583.360 | 767.968 |
| Jump after three | 1587.264 | 1084.224 | 1015.808 | 1885.760 | 1685.216 | 954.016 | 953.056 | 953.760 |
| Alternating | 1587.136 | 1270.560 | 1202.464 | 1143.264 | **1127.936** | 1811.296 | 1811.104 | 1131.552 |
| Drift | 1587.392 | 1003.136 | **961.888** | 1233.504 | 1177.984 | 1271.744 | 1181.920 | 1190.624 |
| Curved patches | 1587.296 | 1545.888 | 1488.192 | 1202.080 | **1121.344** | 1231.040 | 1124.864 | 1165.344 |
| Rough | **1586.848** | 2012.960 | 1944.288 | 1885.600 | 1684.352 | 1691.424 | 1690.848 | 1691.392 |

**After one jump**, refresh also beat the faster of the two robust fits by 9.68%. Its five launch medians spanned 581.728–583.200 μs. The pooled p95 was 585.184 versus 647.776 for Choose and 1,590.272 direct. All 131,072 tiles refreshed once. The next six batches proved 786,432 answers. No policy won at one use. The first tested win for refresh after this jump was four batches, 488.896 versus 797.088 μs. Two batches lost, 446.592 versus 401.760 μs.

**When direction alternated**, refresh performed 917,504 rewrites after the first batch and resolved zero queries early. It cost 14.12% more than direct. Threshold also rewrote every time, with a p95 of 1,905.952 μs. Uniform kept the original summary and recovered 393,216 early answers. The reason was visible in the first new observation. Each excursion to the other slope produced a mixed count. But on the mixed first view followed by a stable direction, Uniform waited one batch too long, losing 131,072 early answers.

**More successful proofs still do not guarantee a win.** On curved patches Uniform increased later early results from 402,399 to 450,558, but also wrote 152,025 new summaries. It took 1,165.344 μs versus 1,121.344 for Fused. With stable slopes Fused won by the second batch, 240.480 versus 401.984 μs. On rough depth no strategy earned back its cost.

## Reproduction and limits

Use `python bench.py --detail`. To run on hardware use an x64 MSVC developer prompt with `VULKAN_SDK` set and run `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the neighboring experiments and shared [generator](../paired-bounds/tiles.hpp).

- Each batch has 131,072 tiles. Inputs are immutable 32 MiB depth and 1.5 MiB of receiver planes per batch. Each summary occupies 2 MiB across the tiles. Each output batch uses 0.5 MiB. The base generator uses seed 783617 and the bad-origin fixture unless generating curved patches or rough depth. Jump starts with a (+5, −4) offset for one batch or three. Alternating applies that offset on odd batches. Preview also shifts the second intercept by 11 in the residual's direction, creating a mixed result before later uniform ones. Drift uses seed 7801 to perturb each slope component by −1, 0 or 1.
- GTX 970, driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 `-O3 -profile sm_6_6`, MSVC 14.44 `/O2 /arch:AVX2`. Workgroups have 128 threads. The first fused pass reported 26 registers, subsequent fixed queries 23, and updatable queries 30. No measured cache, traffic, occupancy or stall counters were available. A direct first batch alone still cost less than the fused one. Later policy labels on one-batch runs all dispatch the same first shader.
- Five shuffled launches, two warm-ups and nine measured rounds give 11,520 sequences. Each table value is the median of five launch medians. Pooled p95 uses nearest rank over 45 timings. GPU intervals include every dispatch, state write and required barrier. Initial uploads, readback and reference checks are separate. The row winners are comparisons in hindsight.
- All 15 modules passed SPIR-V validation. A separate synchronization validation run passed. The CPU checked 125,829,120 outputs and replayed 33,554,432 diagnostic entries including the exact decision to update or fall back. All final summary fields matched. Results assume fixed disjoint depth tiles. A changing base requires invalidation.

**Next test.** Use two stored directions or require repeated evidence of a change. Compare the extra reads, storage and synchronization with keeping a single anchor and a robust static fit.
