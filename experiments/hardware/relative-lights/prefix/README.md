# How much of an ordered light sum should we keep?

**A single 16-byte cache beat four independent caches by 26.27% when the moving lamp was in the last group.** Keeping the first 48 contributions and evaluating the last 16 took 361.408 µs vs 490.208 for Parts and 567.072 for direct evaluation. Put the moving lamp in the first group and keeping 48 cost 22.96% more than direct. Both comparisons against Direct held in all five launches.

This follow-up to [Experiment 68](../) varies the **order of the same light set**. It assumes order is supplied by the producer. No search, sort or reordering pass is priced. The numbers below are sustained GPU µs for eight frames of 65,536 samples, including all motion detection, dependencies, cache construction and refreshes.

| Case | direct | local | parts | head16 | head32 | head48 | adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| first | 567.552 | 735.552 | 473.280 | 671.168 | 696.224 | 697.888 | 763.200 |
| middle | 567.776 | 733.184 | 483.936 | 599.744 | 480.384 | 696.192 | 525.024 |
| last | 567.072 | 735.360 | 490.208 | 599.520 | 481.280 | 361.408 | 417.696 |
| outside | 568.480 | 730.944 | 526.304 | 606.432 | 481.504 | 359.360 | 418.112 |
| split | 567.904 | 731.456 | 641.056 | 635.040 | 590.400 | 699.232 | 612.992 |
| ride | 567.392 | 256.032 | 386.080 | 602.144 | 479.744 | 359.104 | 257.888 |
| cut | 567.680 | 323.168 | 434.880 | 612.320 | 509.216 | 405.920 | 326.656 |
| mask | 516.384 | 289.856 | 389.920 | 518.784 | 461.536 | 368.704 | 328.288 |
| chaos | 568.544 | 734.080 | 715.776 | 672.000 | 690.400 | 696.192 | 757.632 |

## Keeping the addition order

Each group contains 16 lamps. Head16, Head32 and Head48 cache the unscaled FP32 sum of the first one, two or three groups, then append the other contributions in their original order every frame. A record is a count and three FP32 components. The same 64-thread GPU detector as in the parent compares the lamp positions and colors inside each group. The shader checks each group's pivot against the point displacement and compares visibility with the last frame. The first failing group breaks the reusable prefix.

Adaptive starts by saving the entire field. For later frames it chooses the longest prefix compatible with the last step. An exact hit requires that the saved length and current length agree and that both are nonzero. On a length change it rebuilds, because the cache holds a single sum. After a correspondence reset it builds all four again. The first CPU replay incorrectly expected an empty cache after a reset. The independent decision check caught the discrepancy on frame five after Cut, with correct image values. The corrected replay now enforces the full rebuild and verifies every later refresh.

## Which candidate to test first

- First, Middle and Last swap lamp 19 with lamp 3, 35 or 51. The first two groups stay stable in Middle. Head32 saved 15.39% and Adaptive saved 7.53%. In Last, Adaptive saved 26.34% including the first length change. In First it lost 34.47%. Four independent records were more robust, saving 16.61% on First.
- Outside has one stationary external group at the end. Head48 saved 36.79%. On Ride the full list moves together and Local wins narrowly over Adaptive. Split moves the two halves in different directions. Even the best cache in this comparison lost to direct evaluation on Split. Independent chaotic changes also favored Direct.
- Every candidate matched the entire Direct FP32 image bit for bit for its input ordering. The independent double check had maximum absolute RGB error below 0.000000238. Reordering can change FP32 summation, so the assertion is within each row. The CPU replay checks exact per-sample refresh masks. The driver reported 32 registers for every shading variant.

## Reproduction

Run `python bench.py --detail` to read the checked-in results or `python bench.py --check-only` to compile and verify. Collect a new run with `python bench.py --run --save fresh` in an x64 MSVC developer prompt with `VULKAN_SDK` and `nvidia-smi.exe` on the path. Use NVIDIA adapter zero for Vulkan and sampling. This trial uses the [sustained protocol and hardware](../) only. Five launches each have two warmup rounds and five shuffled measured rounds. SPIR-V validation and a separate synchronization validation pass succeeded. Across 674 clock observations all reported P0. Median graphics readings reached 1,341 MHz in 44 of 45 case/launch windows. Memory medians were 3,505 MHz. Hardware cache and DRAM counters were unavailable.

[Shader](prefix.slang) · [Fixture and replay](study.cpp) · [Shared detector](../relative.slang) · [Reader](bench.py) · [Timing harness](../../temporal-field/sequence.hpp) · [Sampling](../../../clocked.py) · [Timings](results/timing.csv) · [Decisions and errors](results/check.csv) · [Registers](results/stats.csv) · [Clocks](results/clocks.csv)
