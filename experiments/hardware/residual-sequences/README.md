# When all four receivers are ready, share the loads

**Knowing when queries are available changed the winner.** With eight successive batches on Half, producing an exact four-bit map while answering the first batch cut **842.208 to 458.432 µs** on the GTX 970. That saves 45.57% with every build and dependency charged. With all eight available together, two direct groups of four took **299.008 µs**, a further 34.78% reduction. The direct groups needed no proof or extra storage for the depths.

On the repeat seed the respective times were 841.632, 459.008 and 298.432 µs. The two reductions against separate direct dispatches were 45.46% and 64.54%. All these comparisons won five of five launches on both seeds. They measure a synthetic batch sequence. Waiting for future work, combining different maps, generating the original depths, and rendering a complete frame are outside the experiment.

**Follow-up.** [Splitting receivers across GPU lanes](BATCHES.md) tests all widths through sixteen and chooses partitions from training measurements.

## Same input, two different decisions

Each batch requests 131,072 counts of 64 integer depth comparisons on the same 131,072 tiles. The receiver planes change each time. All methods start with the exact same 16 MiB array in the [previous two-row layout](../residual-packets/). A single pass can use it directly, or produce a 2 MiB proof and optionally 8 or 4 MiB of residuals. The input remains available to answer overflow tiles. No separate backup copy is needed.

- **One batch at a time.** Compare Direct, three separate producers and three producers that also answer the first batch. None needs a future receiver to answer a current one. This tests their GPU work in one command buffer. It does not measure CPU submission gaps, response latency between frames or the effect of unrelated draws between dispatches.
- **Several batches ready together.** Give direct evaluation a stronger control. One thread takes two or four independent receiver planes, loads each depth once and updates that many counters. Pairs consume a last odd batch singly. Fours use a pair, a single or both for the remainder. Every answer is still written in its original position. This assumes a common tile index and map across the group. It requires no sorting for these inputs.

### Half, in µs for the entire sequence

| Batches | Direct | Pairs | Fours | Separate 4-bit | Fused 16-bit | Fused 4-bit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 107.648 | — | — | 192.928 | 148.320 | 158.528 |
| 2 | 209.184 | 124.064 | — | 233.984 | 220.000 | 210.592 |
| 3 | 316.256 | 224.704 | — | 276.800 | 291.424 | 251.072 |
| 4 | 419.968 | 239.616 | 156.160 | 315.296 | 362.784 | 292.160 |
| 5 | 525.184 | 344.224 | 255.008 | 359.040 | 433.056 | 333.440 |
| 6 | 631.648 | 358.368 | 270.400 | 400.576 | 505.536 | 374.432 |
| 8 | 842.208 | 476.096 | 299.008 | 483.488 | 647.040 | 458.432 |
| 12 | 1,264.160 | 713.312 | 442.624 | 651.936 | 934.560 | 624.608 |
| 16 | 1,684.704 | 950.880 | 584.832 | 813.600 | 1,219.360 | 795.136 |

The fused four-bit path cost 47.27% extra at one batch. It still lost all five launches at two. At three it saved 20.61% over direct and 9.29% over a separate build and query. Putting the **same logical inputs** into whole subgroups moved its first win over direct to two batches, 201.568 against 208.992 µs. That is a 3.55% saving.

At eight batches the p95 fell from 848.704 µs direct to 465.408 µs fused four-bit and 306.080 µs grouped by four. Groups of four beat pairs by 37.20% at eight. A fifth batch is expensive because it triggers an extra complete depth pass. The pair path at three and the four path at five should prompt a test of other group widths.

### Eight batches across all surfaces

| Surface | Direct | Pairs | Fours | Fused 16 | Fused 8 | Fused 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thin | 842.112 | 476.320 | 298.944 | 459.424 | 459.424 | 426.016 |
| Half | 842.208 | 476.096 | 299.008 | 647.040 | 523.104 | 458.432 |
| Groups | 841.952 | 475.904 | 298.912 | 646.048 | 528.384 | 417.568 |
| All | 841.792 | 476.064 | 298.784 | 967.104 | 681.248 | 504.640 |
| Repeat | 841.632 | 476.576 | 298.432 | 646.720 | 523.712 | 459.008 |
| Edges | 841.920 | 476.288 | 298.976 | 647.488 | 611.648 | 601.760 |
| Bytes | 841.664 | 475.936 | 299.072 | 647.680 | 523.104 | 644.576 |
| Wide | 841.824 | 476.544 | 298.912 | 647.808 | 661.984 | 645.120 |

Among the nine methods, pairs won at two and three batches. Fours won at every tested length from four up. The corresponding method finished first in **320 of 320** matched launch comparisons across eight surfaces, eight multi-batch lengths and five launches. This is a result for the tested set. Other widths, orderings and devices could change it.

The earlier [overflow cases](../residual-packets/#storage-and-execution) change the answer when receivers arrive separately. On Edges the four-bit path saved only 7.06% against the fused 16-bit proof, down from 29.15% on Half. All unresolved tiles overflow four bits on Bytes. Here the eight-bit method beat four bits by 18.85%. On Wide both overflow and eight bits cost 2.19% extra against the fused 16-bit proof. On All the proof resolves nothing and the uncompressed fused path cost 14.89% above direct.

## Why the setup cost changed

The [producer](produce.slang) reads 64 original depths and finds the residual interval after subtracting an integer plane. As in the [earlier proof](../residual-packets/#exactness), an interval of width at most 15 fits in four bits after subtracting its lower bound. Every other tile stays in the original array. The first answer can be accumulated as the producer examines the depths. No first-batch query dispatch is needed then.

On Half the dedicated four-bit producer alone took 141.600 µs. Adding the first answer in that pass took it to 158.752 µs. Those isolated measurements use separate trials and no consumer barrier. The headline numbers use one interval around the entire sequence, including any producer-to-consumer dependency. Every subsequent dispatch writes a disjoint region.

The [compiler statistics](results/stats.csv) report 24, 39 and 62 registers for the single, pair and four direct kernels. The 16-bit, eight-bit and four-bit fused producers used 48, 96 and 96. Four receivers per thread save three passes over the logical depth array at a cost of more live values. The device supplied no per-pass DRAM, occupancy, latency or cache counters. Logical reads alone cannot establish the physical traffic saved.

## Reproduction and accuracy

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save new-results
```

Use Python 3.10+ for replay. To regenerate, use Windows with an x64 MSVC developer prompt and `VULKAN_SDK`. Recorded with MSVC 19.44, Slang 2026.23.1, Vulkan SDK 1.4.370.0 and GTX 970 driver 582.78. The [build](build.py) validates all twelve SPIR-V modules. A separate run used Vulkan synchronization validation.

The [shared fixture](../residual-packets/fixture.hpp) supplies the eight full-size inputs. The first batch matches the [original checks](../residual-packets/sustained/check.csv). Later batches cycle the receiver offset through −3, 3, −1, 1, −2, 2 and 0. They rotate the slope difference by a quarter turn each batch. The unresolved set stays fixed, checked against the integer interval on every batch. Half changes 979,496 answers between adjacent batches across the 16-batch stream. This deliberate control excludes churn in the fallback mask.

The [shared sequence generator](stream.hpp) prepares the reference. The [host](sequence.cpp) compares every returned count, including warmups and timed outputs after the ending timestamp, to independent 64-bit enumeration. The separate [check run](results/check.csv) starts with poisoned outputs and bounds, clears narrow slots, compares **533,725,184 answers** and checks all 480 produced maps against CPU bounds and packed words. Overflow positions retain zero in the check. The [query shader](../residual-packets/filter.slang) reads the original two-row array for these positions.

Five launches shuffle input order and method-length order. Each input receives 1,024 conditioning passes, two warmup rounds and five measured rounds. Use the median of five launch medians and p95 at sorted rank 24 of 25. The archive contains 15,400 complete sequence intervals and 1,200 isolated producer intervals. The latter use batch count zero for the producer-only trial, including its first answer when fused. Blank cells omit groups too large for the sequence.

[Reader and checks](bench.py) · [Regular sequences](results/smooth.csv) · [Overflow sequences](results/overflow.csv) · [Isolated producers](results/setup.csv)
