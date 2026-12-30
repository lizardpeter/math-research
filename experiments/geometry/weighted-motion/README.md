# Projecting two moving blockers and counting weighted taps

**The proof still saved 33.38% with projection, overlap and one summary build included.** On a GTX 970 the fast-moving ramp took 1,118.592 μs versus 1,679.040 μs for eight direct batches. A single batch lost. The shortcut also lost on rough depth. Reusing the previous coverage weights lost even with every possible cache hit.

[Earlier supplied masks](../masked-depth/) · [Shader](weights.slang) · [Driver and reference](weighted.cpp) · [Timings](results/timings.csv) · [Checks](results/check.csv) · [Registers](results/stats.csv)

## What gets projected

Each 8×8 footprint has two assigned, axis-aligned rectangles. A rectangle stores its local origin, extent, depth coordinate and velocity in two 32-bit words. At batch $t$ advance its position by $t$ times its velocity and project the resulting coordinates to $(X+Z,Y-Z)$. All coordinates are integers in eighths of a tap. Tap centers are $(8x+4,8y+4)$. Left and top edges include ties. Right and bottom edges exclude them. The first tap index at or beyond edge $a$ is $\lfloor(a+3)/8\rfloor$ clipped to [0,8]. The CPU reference instead tests the original edges against each center translated back into the rectangle's local coordinates.

This is a controlled depth perturbation. Coverage by A lowers the base depth by 24, coverage by B lowers it by 48, and B takes priority at an overlap. The base stays fixed. Each tap passes when the perturbed depth is at least the receiver plane. Weights are the outer product of $[1,2,3,4,4,3,2,1]$ with itself. Sum passing weights to get an integer in [0,400].

All paths compute motion and coverage on the GPU. The input already associates a pair of rectangles with each footprint. No global geometry binning, general perspective rasterization, shared texture update, or resolution of arbitrary layers is measured. The output is a weighted comparison for one footprint per query.

## Two ways to compute the same coverage

**Separable prefix.** For the first $n$ taps use $P(n)=n(n+1)/2$ up to four and $P(n)=20-P(8-n)$ thereafter. Multiply the two axis sums to get a rectangle weight $W$. Empty sides have zero length. The deep weight is $W(B)$. The open weight is

$$
400-W(A)-W(B)+W(A\cap B).
$$

The remainder belongs only to A. This handles an overlap once even when one rectangle contains the other.

**Bit planes.** Project the same geometry into two 32-bit words per rectangle. For the union and for B, intersect the mask with each of the five bit planes of the fixed tap weights. Count the set bits and multiply each count by its bit value. This generalizes to arbitrary fixed five-bit weights with new constants. Here both methods use identical separable weights.

**Cached prefix.** Store the eight clipped edges as eight four-bit fields, plus two weights in a second word. Recompute and overwrite on batch zero or a changed key. Equal keys imply identical masks for both blockers. Different keys can describe identical empty masks, causing safe extra invalidation. Each subsequent batch waits for preceding state accesses. Receivers still change, so the final visibility decision is always recomputed.

## Proof and direct fallback

Use the [plane residual bounds](../masked-depth/) on seven times the *base* depth minus seven times the receiver depth. Denote the conservative interval by $[L,H]$. The three thresholds are 0, 168 and 336. Within a class of positive weight, $L$ at least the threshold proves every tap passes. An $H$ strictly below it proves they all fail. If even one present class remains ambiguous, run the entire direct filter. Otherwise add the proven passing weights. A zero-weight class places no restriction. The reusable base summary never depends on blocker positions. Changing the base would require a rebuild.

## Eight batches with the build charged

Microseconds per sequence. Each batch has 131,072 queries. The table fixes the faster direct loop and shows all three proofs with unrolled fallback. The reader also compares the best tested version of each side in hindsight.

| Surface | Motion | Direct | Prefix | Bit planes | Cached prefix |
| --- | --- | ---: | ---: | ---: | ---: |
| Ramp | Still | 1678.912 | 1119.552 | 1117.888 | 1131.680 |
| Ramp | Slow | 1678.912 | 1118.976 | 1118.848 | 1194.944 |
| Ramp | Fast | 1679.040 | 1118.592 | 1119.680 | 1194.656 |
| Mixed | Still | 1678.848 | 1130.304 | 1130.080 | 1142.784 |
| Mixed | Slow | 1678.976 | 1129.856 | 1129.664 | 1205.184 |
| Mixed | Fast | 1678.368 | 1130.560 | 1130.400 | 1205.952 |
| Rough | Still | 1680.416 | 2012.672 | 2013.088 | 2086.016 |
| Rough | Slow | 1680.704 | 2013.120 | 2013.952 | 2122.624 |
| Rough | Fast | 1680.608 | 2013.952 | 2013.664 | 2131.648 |

- **Cache tradeoff.** Across 917,504 transitions, the still, slow and fast cases had 917,504, 608,281 and 68,976 valid keys. The slow case had 29,063 conservative invalidations. The fast case had 139,917. Even on the still ramp, cached prefix was 1.08% slower than recomputation. On the fast ramp it cost 6.80% more. Both include the barriers actually required by each path.
- **Tail and setup.** On the fast ramp the prefix launch medians ranged from 1,116.992 to 1,119.840 μs with pooled p95 of 1,127.680 versus direct p95 of 1,683.456. The mixed fast prefix p95 rose to 1,310.528. A single fast ramp batch with its build took 355.584 versus 216.512 μs. Eight with a prebuilt summary took 888.832 μs. No single-use proof won.
- **Where the proof fails.** The fast ramp resolved 917,538 of 1,048,576 queries early. Of these 730,319 returned a partial sum. Yet 32,152 of 32,768 consecutive 32-query groups still needed fallback. On rough fast depth just 162 queries resolved. Even the best looped proof cost 19.59% more than direct with a build.
- **Code generation.** Unrolling the direct row loop raised reported registers from 45 to 128 and slightly increased time. Unrolling the prefix fallback raised registers from 45 to 54 and helped on the ramp. Prefix and bit planes were close enough here that the small difference between them is a weak basis for choosing one. Cache hits above refer to the application key, with no hardware cache, traffic, stall or occupancy counters available.

## Reproduce

Run `python bench.py --detail` to read the results. Run `python enumerate_rects.py` with NumPy to check all 4,100,625 ordered clipped rectangle pairs, bit plane constants, projection ties and interval boundary cases. Keep the [shared stream](../../hardware/shadow-updates/stream.hpp) and [Vulkan driver](../../hardware/shadow-reuse/device.hpp) in place. In an x64 MSVC developer prompt with `VULKAN_SDK` set, use `python bench.py --check-only` or `python bench.py --run --save fresh`.

- Inputs use the earlier 32 MiB tiled ramp and rough generators. Mixed offsets the ramp receiver by a repeating sequence of −46, −24, 12, 34, 0, 0, 0, −24 shifted one place each batch. Geometry uses MT19937 seed 250173. The slow case uses planar velocity components of −1, 0 or 1. Fast uses −8, 0 or 8 and depth velocity of −1, 0 or 1. Every path reads the same 2 MiB geometry input, 12 MiB of receivers for eight batches and writes 4 MiB of answers. Proof storage is 2 MiB plus 1 MiB for the optional cache. Buffers are persistent. Initial uploads, validation and readback are outside the GPU interval.
- GTX 970, driver 582.78, MSVC 14.44 `/O2 /arch:AVX2`, Vulkan SDK 1.4.370.0 and Slang 2026.23.1 `-O3 -profile sm_6_6`. Workgroups have 128 threads. Each of five shuffled launches uses two warm-ups and nine measured rounds. Report the median of launch medians and the nearest-rank p95 of 45 observations. The suffix `U` in the CSV means unrolled. The 9,720 timed sequences include all required builds, reads, classification, state updates, barriers, fallback and writes.
- The 12 SPIR-V modules passed validation. A separate run with synchronization validation passed. The checked run compared 160,432,128 outputs with a 64-bit CPU reference. Separate audit shaders checked weights, classification, valid keys and exact early answers on another 28,311,552 queries. The fast path had 154,834 overlapping footprints, 426,734 transitions gaining coverage and 640,074 losing coverage per surface. A single transition can do both.

**Next test.** Sweep the base summary itself. Compare plain depth extrema, a plane, their intersection and ways of fitting that plane that survive bad corner samples.
