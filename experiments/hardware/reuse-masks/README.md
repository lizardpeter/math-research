# When does redistributing the remaining taps help?

**The same subgroup choices saved 34.50% on a 512 KiB depth set and cost 13.63% extra on 32 MiB.** Both ran the same eight-batch sequence of receiver masks. Each batch had exactly 12.5% unresolved queries. Both used eight consecutive taps per row, built the same bound once and included the cost of grouping lanes. Every answer matched direct enumeration.

The larger test also reversed the best choice of layout. With unresolved queries in groups of eight, keeping the supplied scalar layout beat paying to repack it by 16.10%. Scatter that same number of hard queries randomly and the in-place path cost 62.42% extra. The distribution of work changed the result even at a fixed depth size and fallback fraction.

[Generator and timed loops](sequences.cpp) · [New eight-word construction](build.slang) · [Subgroup shader](../gpu-fallback/lanes.slang) · [CPU controls](../shadow-packets/packets.hpp) · [Reader and model](bench.py) · [Mask census](results/check.csv) · [Pipeline statistics](results/stats.csv)

## Same inputs, two working sets

Each number is the complete time in μs for eight batches of 131,072 queries on the GTX 970. For each row the unresolved fraction is 4/32. The first three time columns start with the same scalar interleaving. Native builds a plane summary in place. Pack + branch combines conversion to groups of eight and summary construction in one dispatch. The last two start with eight-word depth supplied, but still build the summaries. Branch leaves each hard query on its original lane. Hybrid assigns 32 lanes to a single hard query, eight lanes per query for two through four, and otherwise uses the ordinary branch.

| Depth | Hard queries | Active groups of 32 per batch | Direct | Native | Pack + branch | Prepared depth, branch | Prepared depth, hybrid |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [512 KiB](results/gpu2048.csv) | Whole groups | 512 | 631.8 | 153.9 | 163.5 | 158.2 | 158.5 |
| 512 KiB | Groups of eight | 1,698.4 | 631.8 | 222.4 | 196.8 | 192.1 | 196.9 |
| 512 KiB | Random | 4,034.8 | 631.7 | 467.1 | 337.7 | 332.3 | 217.7 |
| 512 KiB | Four in each group | 4,096 | 631.6 | 493.0 | 340.6 | 336.4 | 155.3 |
| [32 MiB](results/gpu131072.csv) | Whole groups | 512 | 1,598.3 | 598.5 | 874.1 | 618.0 | 617.9 |
| 32 MiB | Groups of eight | 1,698.4 | 1,595.9 | 730.7 | 870.9 | 619.3 | 620.1 |
| 32 MiB | Random | 4,034.8 | 1,596.4 | 1,452.6 | 894.4 | 645.0 | 732.9 |
| 32 MiB | Four in each group | 4,096 | 1,595.2 | 1,509.5 | 894.3 | 644.3 | 797.3 |

The random case won all five small-set launches with hybrid and lost all five large-set launches. The respective pooled p95s for hybrid were 220.032 and 739.872 μs versus 335.488 and 651.264 μs for branch. Both [shaders](results/stats.csv) reported 32 registers. They made the same classifications on both sizes. On the smaller set each tile is revisited 64 times per batch. On the larger set it is visited once. Working set and within-batch reuse therefore change together. The measurements cannot isolate cache hits, bandwidth, latency or a single instruction as the cause.

**Test on new randomness.** On a second depth and receiver seed the 32 MiB random case took 1,594.464 μs direct, 1,452.224 μs native, 1,055.968 μs with four-word packing, 896.544 μs with eight-word packing and 983.136 μs when also redistributing lanes. At 50% hard queries, four-word packing took 1,790.464 μs against 1,597.152 μs direct. Eight-word packing took 1,434.336 μs. The four-word control uses the earlier query arithmetic as well as the earlier layout. Only the branch versus hybrid comparison keeps those eight-word inputs and the builder identical.

## AVX2 on the same receiver masks

The CPU starts with depth rows and three-word receiver records. All times below are μs for eight batches on an i7-6700K. Direct uses the stronger of the two measured row controls in these cases, an AVX2 comparison followed by a population count. Guard evaluates a scalar bound per query and uses vector fallback. Convert + SIMD includes conversion of the receivers on every batch. It tests eight different queries together, then assigns all eight lanes to a row of each unresolved tile. The last column shows the same implementation with receiver packets already supplied. All proof methods include one build.

| Depth | Placement at 12.5% | Active groups of eight | Direct | Guard | Convert + SIMD | Prepared receivers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [512 KiB](results/cpu2048.csv) | Whole groups of 32 | 2,048 | 6,788.6 | 5,785.5 | 3,116.2 | 1,731.2 |
| 512 KiB | Groups of eight | 2,048 | 6,874.7 | 6,036.8 | 3,320.1 | 1,876.0 |
| 512 KiB | Random | 10,768.5 | 6,830.8 | 7,430.8 | 4,088.8 | 2,684.2 |
| 512 KiB | Four per 32 | 11,550.3 | 6,822.6 | 7,493.7 | 4,008.6 | 2,596.9 |
| [32 MiB](results/cpu131072.csv) | Whole groups of 32 | 2,048 | 11,168.0 | 8,381.2 | 6,102.9 | 4,524.3 |
| 32 MiB | Groups of eight | 2,048 | 11,146.7 | 9,339.1 | 6,931.0 | 5,324.5 |
| 32 MiB | Random | 10,768.5 | 11,024.6 | 14,072.3 | 8,550.3 | 6,786.8 |
| 32 MiB | Four per 32 | 11,550.3 | 11,146.3 | 14,441.8 | 8,651.8 | 6,845.7 |

Even when the **same 2,048 CPU packets** contain work, changing where they lie costs time. A packet count misses locality between packets. With random masks, conversion plus SIMD saved 22.44% over direct on the larger set. On the second seed it saved 23.11%. At 50% random fallback on that second seed it took 14,395.2 μs against 11,296.1 μs direct.

For 12.5% random fallback, both the CPU path with conversion and the GPU path with fused eight-word packing first beat their direct controls at **four** of the tested counts 1, 2, 4 and 8 on 32 MiB. Both won from the first batch on 512 KiB. These observations held on both seeds.

## Can the number of active groups predict the right method?

This is a **replay using measured costs**. Predictor inputs come from the validation census of the whole sequence. Using those inputs online would require obtaining them and paying for the decision. No live choice or net runtime saving is claimed.

Train separately for each size, batch count, input representation and candidate using ten cases with full groups or an equal count per group. Test on groups of eight and two random seeds, each at four fractions and four lengths, for 48 decisions per row. Fixed chooses the lowest training mean at each size and length. Density fits a constant and the unresolved fraction by least squares. Busy adds the fraction of eight-lane CPU packets or 32-lane GPU groups with any unresolved work. Bins also supplies the fractions of GPU groups with exactly one or two through four unresolved queries. No irregular cases enter the fit.

Entries show how far the sum of chosen sequence medians exceeded the sum obtained by taking the fastest eligible measured implementation on each test. The sums weight long, expensive sequences more heavily. Lower is better.

| Starting representation | Size | Fixed | Density | Busy | Bins |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU rows | 512 KiB | 0.289% | 0.289% | 0.289% | — |
| CPU rows | 32 MiB | 7.226% | 0.904% | **0.443%** | — |
| GPU scalar | 512 KiB | 1.176% | 1.176% | 1.176% | **0.721%** |
| GPU scalar | 32 MiB | 7.569% | 5.258% | **2.052%** | 2.492% |
| GPU eight-word | 512 KiB | 0.619% | 0.619% | 0.619% | **0.168%** |
| GPU eight-word | 32 MiB | 0.669% | 0.103% | 0.103% | **0.039%** |

The extra bins helped on prepared depth. For large scalar input they made the replay worse. For large CPU rows, adding the busy fraction lowered misses from four to two. Counting every unresolved query before choosing a method risks spending most of the work twice. A useful next test is whether a previous batch's counts can predict the next one under abrupt shifts.

## Checks and reproduction

The [generator](sequences.cpp) pins three plane samples, forces positive and negative residuals on every tile and varies only receiver intercepts to obtain the requested exact fraction of mixed footprints. The depth stays fixed within a sequence. New masks are drawn each batch. For a given seed, location assignments are independent of the depth and receiver jitter, and the mask is identical at both working-set sizes. The primary seed is 714323. The second random seed is 908327. Full groups and even placement cover an average of 1, 4, 8 and 16 unresolved queries per 32. There are also zero and all-hard controls.

The separate check compares every prefix output for all eight GPU and five CPU implementations with 64-bit enumeration. It reads back the full converted depths, checks the 32-lane mapping and ballot population for every query, and compares the measured counts with the CPU masks. The recorded 352 census rows span 44 fixtures and eight batches. All eleven SPIR-V modules validated. Synchronization validation passed with the final harness. The two CPU direct controls use [the original AVX2 row code](../shadow-packets/packets.hpp) and [the shared population count](../simd-fallback/counts.hpp).

Run `python bench.py --detail` for the stored trials and fitted models. From a Windows x64 MSVC developer prompt with `VULKAN_SDK` set, use `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the neighboring studies for their kernel sources. Recorded with MSVC 19.44, Slang 2026.23.1, Vulkan SDK 1.4.370.0 and driver 582.78. The 57,200 complete sequence intervals have two warm-ups and five shuffled rounds over five launches. CPU and GPU timing never overlap. Each measurement includes setup needed by the algorithm, barriers and all result stores. Generation, persistent allocation, initial upload, verification and readback are excluded. Report median of launch medians and nearest-rank pooled p95 over 25 rounds. Hardware traffic, cache and occupancy counters were unavailable.
