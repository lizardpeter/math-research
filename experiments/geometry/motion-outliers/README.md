# When four movers invalidate a grid of 640 objects

**Checking four fast objects directly cut collision detection time by 66.41%.** The best earlier control needed 2,412.6 μs for 128 ticks. Isolating objects that broke the group bound took 810.3 μs. It did more pair checks but rebuilt the grid only 11 times instead of 39. When every object moved fast, the same policy lost 19.76%.

[Earlier collision study](../motion-expiry/) · [Generator and exception rule](trajectories.hpp) · [Local grid and tree](local.hpp) · [Driver](bench.cpp) · [Operation counts](results/counts.csv) · [Five timing files](results/)

## The exception rule

Each cube is 24 units wide. Two cubes overlap exactly when their centers differ by at most 24 on every axis. Include touching faces. At a build, retain all pairs with center distance at most $24+2h$ in the infinity norm. Keep the build positions $a_i$. For the current centers $p_i$, estimate a common translation $c$ by rounding the mean displacement on each axis.

An object is an exception if $\lVert p_i-a_i-c\rVert_\infty>h$. For two objects inside this limit, the change in their relative displacement obeys

$$
\lVert(p_i-p_j)-(a_i-a_j)\rVert_\infty
\le \lVert p_i-a_i-c\rVert_\infty+\lVert p_j-a_j-c\rVert_\infty\le 2h.
$$

Every overlapping pair of ordinary objects is therefore present in the retained list. This argument works for **any** common translation estimate. Bad estimates cost time by marking too many exceptions.

1. Classify all objects each tick. If the exception count exceeds the budget, rebuild immediately and answer from the new grid. The scan can stop at the first count above the budget.
2. Otherwise retest the old candidate pairs, skipping any pair involving an exception.
3. Scan each exception against all centers using AVX2. Exclude self and report pairs of two exceptions only in descending ID order. The method handles teleports without a speed proof. Each tick uses current positions.

The fixed comparison uses $h=12$ and a budget of 32, named `except32`. Variants test budgets 0, 4, 16, 32 and 96, plus radii 8 and 16 with budget 32. Outlier status is inferred from movement. The benchmark never passes the set of fast movers to a method.

## Timings

Microseconds per complete sequence, median of five launch medians. The control column takes the fastest of all-pairs AVX2, fixed grids every 1, 2, 4, 8 or 16 ticks, and relative displacement spread at padding 8, 16, 32 or 64. Each local index column also takes its fastest tested setting in hindsight. The exception column keeps the same setting throughout.

| Motion | Best control | Local grid | Dynamic tree | Except 32 | Saving vs control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Convoy, no fast movers | 705.0 | 1880.9 | 4417.6 | 743.6 | −5.48% |
| One fast | 1767.7 | 1900.5 | 4729.4 | 762.2 | 56.88% |
| Four fast | 2412.6 | 1925.4 | 4959.0 | 810.3 | 66.41% |
| Sixteen fast | 2626.3 | 2009.9 | 5005.5 | 976.6 | 62.81% |
| Sixty-four fast | 2633.9 | 2280.8 | 6355.5 | 2792.6 | −6.03% |
| All fast | 2627.6 | 5073.0 | 21763.3 | 3146.9 | −19.76% |
| Fast group changes | 2529.7 | 1848.9 | 3824.8 | 1005.8 | 60.24% |
| Dense, four fast | 8885.3 | 14209.9 | 19759.2 | 7998.6 | 9.98% |
| Forced teleports | 903.2 | 1896.1 | 4626.0 | 758.5 | 16.02% |
| Changing group and teleports | 2826.6 | 1894.1 | 4218.8 | 1052.4 | 62.77% |

The fixed exception policy won all five launch comparisons on each of its seven winning paths and lost all five on the other three. With four fast movers, its launch medians spanned 803.5–814.3 μs versus 2,403.9–2,464.6 for the earlier spread rule. With 64 fast movers, raising the budget to 96 cut the time to 1,658.7 μs. The fixed budget of 32 caused 54 builds. The larger one needed only 11. With all movers fast, even budget 96 needed 64 builds and did no separate scans on the remaining ticks.

**A caution about counting work.** Four fast objects made the exception method visit 311,615 pair slots, including slots checked for exclusion and the full vector scans. The spread control visited 123,682. Repeated grid setup and irregular cell traversal can cost more than extra independent comparisons on contiguous arrays. The timings do not identify a cache hit rate or how much of the difference comes from any one instruction.

## Does staggering help the slowest tick?

Local methods maintain one stored position per object relative to the current rounded centroid. A move farther than $h$ from that position triggers removal and reinsertion. An optional proactive schedule also refreshes objects with $(t+i)\bmod k=0$ for period $k$. The same triangle inequality applies to the individual stored centers because each is within $h$ of the current position in this shared coordinate system. Every refresh removes old incident pairs from both adjacency lists. Query the updated index for neighbors within $24+2h$, add each pair to both lists and test current positions once per pair after all moves.

The dynamic grid searches 27 cells. The dynamic binary bounding volume tree chooses siblings by the increase in bounding box area, refits ancestors and rotates using child heights. Both use the same pair maintenance. A mobile object can move across multiple cells in one tick. In the four-fast case the reactive grid recorded 2,191 bin changes at radius 12.

| Four fast movers | Total μs | Tick p95 μs | Startup μs | Max after startup μs | Worst observed μs | Most objects reinserted after startup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spread 32 | 2412.6 | 57.7 | 61.1 | 87.8 | 210.2 | Full build |
| Except 32 | 810.3 | 46.2 | 50.9 | 61.0 | 112.2 | Full build |
| Local grid | 1995.3 | 25.9 | 61.7 | 65.4 | 169.0 | 396 |
| Grid staggered every 8 | 2922.2 | 29.1 | 62.8 | 38.7 | 141.6 | 83 |
| Tree | 5378.5 | 64.8 | 308.0 | 313.5 | 395.3 | 396 |
| Tree staggered every 8 | 8526.9 | 79.1 | 307.8 | 116.7 | 525.0 | 83 |

Local rows here all use $h=12$. Staggering lowered the typical maximum after startup but raised total cost. It nearly doubled insertions from 5,497 to 10,955. The largest single tree observation got worse despite the lower typical maximum. Timings include possible OS interruptions. This is one tree implementation on small equal-sized cubes. It does not settle other scales or highly variable object sizes.

## Verification and reproduction

Run `python bench.py --detail` to inspect the archive. To recompile and time on an AVX2 machine, use `python bench.py --run fresh` in an x64 MSVC developer prompt. Keep the [shared controls and oracle](../motion-expiry/motion.hpp) beside this study.

- Each fixture uses 640 cubes and 128 discrete ticks. The first six take the [earlier generator](../motion-expiry/) with seed 60763 and replace the first indicated number of trajectories by speed-eight paths. Shared translation is three units per tick along x. Independent motion reflects inside a 768-unit box or 240 units for the dense case. The last four paths use seed 300614. The changing set of 16 fast movers rotates every 16 ticks. Teleports force a new contact every 11 ticks. Bounds on unannounced steps and the expected contacts at teleport destinations are checked.
- At each validation tick, a separate scalar interval oracle examines all 204,480 unordered pairs. All 27 methods must reproduce the sorted IDs and multiplicities at every tick on all ten traces. Validation checks tree links and bounding boxes, grid occupancy and all reset paths. Matching local grid and tree policies must agree on contacts, insertions, peak candidate count and the largest number of updates after startup. Occupancy checks and reference sorts are excluded from timings.
- Windows x64, i7-6700K, one thread, MSVC 14.44 `/O2 /arch:AVX2 /EHsc /std:c++17`. Five processes use shuffle seeds 30541–30545, two warm-up rounds including validation, then seven timed rounds. Each process shuffles the path and method order. The archive contains 9,450 sequences. Each total includes reset, index updates, pair generation, vector scans, output and timing calls. Vector capacity persists across rounds. Initial trajectory generation is separate. Report the median of the five within-launch medians for each metric. Tick p95 is rank 122 of 128. Worst is the largest single tick across all rounds and launches for that cell.
- Coordinates are three arrays of signed 32-bit integers. Each axis of one frame occupies 2,560 bytes. The exception scan uses unaligned loads in groups of eight with no tail. MSVC output includes `vpsubd`, `vphaddd`, `vpabsd`, `vpmaxsd`, `vpcmpgtd` and `vmovmskps`. Tree nodes and grid lists require indirect accesses. Each pair ID is four bytes, stored twice in the local adjacency representation. Counts exclude spare capacity and allocator overhead. No hardware cache, bandwidth or stall counters were available.

**Next test.** Measure whether a recent count of exceptions can select a budget without oscillating when group membership changes. Include larger populations, unequal extents and repeated motion bursts before adopting a fixed rule.
