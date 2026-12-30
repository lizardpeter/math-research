# Which way should an AVX2 vector point?

**Use the eight lanes for separate queries while proving which ones are easy. For an unresolved query, give all eight lanes to adjacent samples of that one tile.** With one unresolved lane per packet on the 32 MiB surface, this took 572.6 μs. Gathering across queries on the identical row-major layout took 2970.6 μs. Giving the eight-query implementation interleaved depth in advance reduced its time to 1825.6 μs. Neither the expensive gather nor the extra work on resolved lanes paid off on this i7-6700K.

**A second result came from inspecting the assembly.** One construction of a 16-bit vector wrote half of a stack temporary and loaded a full vector from that location. Requesting a blend instead removed the stack reference. On the smaller surface, with one fallback per packet, time fell from 251.9 to 192.3 μs. That is a 23.66% drop with the same data, math and filter decisions. The p95 went the other way, from 297.5 to 322.5 μs. The effect was much smaller on the large surface.

## Selected measurements

Microseconds for 131,072 queries. The **blend** columns use biased 16-bit depth and explicit register construction. The first six cost columns assume the input is already represented as required. The last column includes converting the entire row surface before running the same proof and narrow filter. Plane summaries are prebuilt throughout.

| Original size | Pattern | Hard per eight | Rows 32 | Gather 32 | Interleaved packet | Blend 16 | Direct 32 pop | Direct 16 blend | Convert + blend |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 KiB | Blocks | 1 | 194.8 | 283.2 | 245.8 | 165.0 | 844.0 | 663.4 | 174.9 |
| 512 KiB | Even | 1 | 239.0 | 1701.1 | 771.7 | 192.3 | 847.3 | 665.6 | 209.1 |
| 512 KiB | Even | 4 | 604.5 | 1701.1 | 768.9 | 428.4 | 847.4 | 669.2 | 442.4 |
| 512 KiB | Even | 8 | 892.6 | 1702.1 | 770.1 | 711.8 | 857.0 | 664.4 | 722.0 |
| 32 MiB | Blocks | 1 | 411.0 | 533.7 | 686.9 | 352.8 | 1409.8 | 924.3 | 2321.7 |
| 32 MiB | Even | 1 | 572.6 | 2970.6 | 1825.6 | 495.6 | 1394.9 | 925.0 | 2467.6 |
| 32 MiB | Mixed | 1 | 626.0 | 2341.9 | 1695.3 | 507.4 | 1394.8 | 928.4 | 2463.8 |
| 32 MiB | Blocks | 4 | 925.9 | 1637.7 | 1061.9 | 675.3 | 1397.3 | 935.7 | 2620.3 |
| 32 MiB | Even | 4 | 1347.5 | 2957.3 | 1838.4 | 832.7 | 1371.1 | 930.4 | 2768.6 |
| 32 MiB | Even | 8 | 1490.8 | 3006.6 | 1843.3 | 1003.2 | 1386.7 | 927.9 | 2941.0 |

- **Reassigning lanes has a crossover.** On the small input with every query unresolved, the original interleaved packet beat rows by 122.5 μs. On the large input it lost by 352.5 μs. A rule that selected gathers for fully unresolved packets still cost 2964.5 μs there. The dense 16-bit override did better on the large grouped one-in-eight case, taking 322.2 μs. It lost on evenly distributed six-in-eight, at 1014.0 μs against 942.3 μs for narrow.
- **Charge the producer.** At four unresolved per eight on the large surface, blend saved 38.20% against 32-bit rows and 10.50% against direct 16-bit blend. Its launch medians ranged from 822.9 to 845.2 μs, with p95 of 916.6 μs. Direct blend ranged from 909.7 to 933.8 μs, with p95 of 1027.7 μs. Charging for conversion increased the proof path to 2768.6 μs. Single-use conversion erased the benefit on the large input.
- **Keep a direct control.** With seven unresolved lanes on the large even case, blend took 943.4 μs against 931.4 μs for direct blend. With eight it lost all five launches. Even without a proof, the narrow direct input helped there, taking 927.9 μs against 1386.7 μs for the improved 32-bit direct control. Converting first took 2878.3 μs.

## Why check the assembly?

The two narrow forms add a vertical increment to the high eight lanes only. In the [source](simd.cpp), one combines two 128-bit halves with `_mm256_set_m128i` and the other uses `_mm256_blend_epi32` with a constant mask. MSVC emitted a 128-bit zero store and a 256-bit read of the temporary for `resolve<3>`. In `resolve<7>` it used `vpblendd` without a YMM stack reference. Both functions name 12 distinct YMM registers. This temporary could introduce a dependency. The timing and static instructions do not identify a stall or prove a register-pressure spill.

The small one-in-eight case favored the blend on all five launches. Applying the same change to the direct kernel saved only 0.88% there, winning three launches. On the large one-in-eight proof it changed 498.9 to 495.6 μs. The benefit depends on how often the compiler constructs the vector and how much other work surrounds it.

[Assembly counts](results/assembly.csv) distinguish static instruction sites from dynamic iterations. The gather loop has eight `vpgatherdd` sites, repeated across eight rows. Both narrow variants have four 16-bit vector comparisons, two mask extractions and a population count for a fallback tile. The stack census only sees explicit YMM operands referencing `rsp`. It cannot exclude other spills or register moves.

## The experiment

Every method returns 131,072 exact counts of successful comparisons in an 8×8 filter. The [shared generator](../shadow-packets/packets.hpp) supplies ramp depths with noise. The new [host](simd.cpp) changes only the intercept of the receiver plane. Low and high extrema of depth minus the two slope terms let the generator put each query on the desired side of the proof threshold. This lets the same physical depth data exercise different fallback counts. A separate 64-bit enumeration checks all answers.

In every group of 64 queries, $8k$ are unresolved. For **even**, each set of eight has exactly $k$ unresolved lanes, placed randomly. For **blocks**, the first $k$ sets are fully unresolved. For **mixed**, shuffle those $8k$ unresolved lanes among all 64 positions. For $k=1$ the first two layouts force 100% and 12.5% of packets into fallback respectively. [Histograms](results/check.csv) give the number of packets with 0 through 8 unresolved lanes. The 2,048-tile footprint is traversed 64 times per batch with changing receiver intercepts. The large footprint visits each tile once.

### What occupies an AVX2 register?

The plane proof handles eight queries together, just as in the [earlier comparison](../shadow-packets/). A valid proof gives 0 or 64. The remaining mask tells the kernel where exact evaluation is needed. All implementations use the same original output order, with no separate compaction or scatter pass.

| Column | Exact evaluation after the proof |
| --- | --- |
| `rows` | Iterate set bits. Assign eight lanes to neighboring samples of one query, accumulate vertically and sum across lanes. |
| `gather` | For each of 64 positions, gather the corresponding word from eight row-major tiles. All eight lanes participate whenever one needs fallback. |
| `switch` | Gather only for a full mask. Iterate set bits otherwise. |
| `pop` | Like rows, but pack 32-bit comparison signs into bytes, extract two 32-bit masks and count the failures with one population count. |
| `narrow` | Read 16 biased 16-bit words per vector. Two rows per load and four loads per tile. Pack the comparison signs as above. |
| `blend` | Same as narrow, using an explicit blend to add the odd-row offset. |
| `dense` and `dense16` | Recompute all eight in row order when more than four are unresolved. The remaining packets use the rows or narrow path. |
| `hybrid` and `packet` | Original row fallback and original interleaved eight-query fallback. Only packet requires the alternative depth layout. |
| `direct32`, `directPop` and `direct16` | No proof. Corresponding row summation, 32-bit mask counting and 16-bit mask counting. |
| `directBlend` | The direct 16-bit filter with the explicit register blend. |
| `packProof`, `packDirect`, `packBlend` and `packDirectBlend` | Include converting the entire 32-bit row surface once, followed by narrow, direct16, blend or directBlend respectively. |

### Narrow without changing a comparison

Given integer $0\le d\le65535$, store $d-32768$ as a signed 16-bit value. Subtraction by the same constant is monotone. For receiver $a+bx+cy$ check the extrema

$$
0\le a+7(\min(b,0)+\min(c,0)),\qquad
a+7(\max(b,0)+\max(c,0))\le65535.
$$

Then all 64 thresholds are representable with that bias. Intermediate AVX2 word additions and multiplies compute low bits modulo 65536. The final value at each comparison is representable and the signed comparison is correct. The mask reductions operate only on zero or −1, so the saturating packs retain every sign. The layout of those signs is immaterial for population counts. The packed **depth** values still have to be restored to row order after conversion.

The timed inputs satisfy these domain conditions by construction. There is no per-query range test in the timed loop. For arbitrary inputs the producer must guarantee the range, guard it, or use a wider path. Saturating an out-of-range depth can change the answer. The test checks 10,000 additional receiver configurations at the two limits, out-of-range neighbors, equality, and crossings of 32767/32768. The plane proof itself stays in the original 32-bit arithmetic range on these synthetic ramps.

### What is timed

- The original row and interleaved depth buffers are 512 KiB or 32 MiB. Narrow depths use 256 KiB or 16 MiB. Each proof uses 16 bytes per tile for the plane summary. Each batch reads 1.5 MiB of receiver parameters and writes 512 KiB of results. These are logical sizes. The harness keeps additional reference copies.
- The proof studies assume the summary is ready. The [earlier build study](../shadow-reuse/) measures its construction for other implementations. The two conversion controls include a separate pass reading all 32-bit depths and writing all packed words. Their destination is preallocated. Allocation, input generation, domain checks, output poisoning and reference checks are outside the clock.
- A single thread uses AVX2 and POPCNT on an i7-6700K. There are no tails because both the tile count and query count are multiples of eight. Offsets modulo 64 are recorded for the depth buffers. Cache-hit, bandwidth and stall counters were unavailable. The working-set comparisons cannot attribute a change to a particular cache level.
- Five process launches use seeds 41120 through 41124 for mask placement, receiver offsets and order. Each launch shuffles fixtures, and shuffles implementations independently in each of two warm-ups and nine measured rounds. This mixes placement variation with timing variation. Each result is the median of five launch medians in microseconds. Pooled p95 uses nearest rank over the 45 measurements.

## Reproduce

Use `python bench.py --detail` for the [small](results/small.csv) and [large](results/large.csv) trials. To repeat the tests, keep the adjacent packet study. Use a Windows x64 MSVC developer prompt, set `VULKAN_SDK` for the shared header and import library and run `python bench.py --check-only` or `python bench.py --run --save fresh`. The benchmark makes no Vulkan calls. The recorded build used MSVC 19.44 `/O2 /arch:AVX2 /std:c++17 /FA`. Compiler listing syntax may change across versions. Only per-function counts from the listing are retained.

**Verification.** All 24,300 measured batches passed the reference comparison, as did warm-ups and the separate check launches. The 32-bit depth addresses were 32 bytes past a multiple of 64. Packed addresses were either at a multiple of 64 or 32 bytes past it. This test leaves summary construction and range certification to the producer. The next comparison should time a producer writing narrow words and a summary directly, with wide exceptions for out-of-range tiles.
