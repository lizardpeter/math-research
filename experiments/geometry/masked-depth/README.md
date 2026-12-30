# Can a proof return a partially shadowed answer?

**Yes. A single interval can be inconclusive even when the exact number of passing taps is known.** With a moving diagonal edge on our sloped fixture, a single interval resolved zero queries early. Treating covered and uncovered taps separately returned the exact partial count for 917,504 of 1,048,576 queries. On a GTX 970, building the summary once and running eight batches took **0.783 ms**, compared with **1.670 ms** for direct evaluation.

This is a query-only test. All candidates can reconstruct depth from a static base and a known mask. [Experiment 14](../../hardware/shadow-updates/) required a current depth map for other consumers. This study changes that requirement and gives the direct control the same freedom.

[Shader](mask.slang) · [Host reference and Vulkan timing](masked.cpp) · [Runner](bench.py) · [Timings in μs](results/timings.csv) · [Proof counts](results/check.csv) · [Register statistics](results/stats.csv)

## A proof with two classes

Let $D_i$ be the base depth minus the receiver depth at tap $i$. An 8×8 filter counts positions for which $D_i\geq0$. An occluder reduces depth by an amount $\delta_i$ between 24 and 26 on $k$ covered positions, and leaves the others alone. Suppose the existing plane summary gives $L\leq D_i\leq H$ across the whole filter.

**If $L\geq0$ and $H<24$, the answer is exactly $64-k$.** Every uncovered position passes. Every covered position fails, even at the smallest reduction. The strict upper comparison matters. At $D_i=24$ and $\delta_i=24$ a covered position would still pass.

For example, let every base difference be between 8 and 16. With the edge $x+y<6$ for integer $0\le x,y\le7$, the mask covers $6+5+4+3+2+1=21$ positions. The union interval is $[-18,16]$, which crosses zero. Splitting on the mask returns **43 of 64** without reading individual base depths. No assumption about the arrangement of the base differences is needed.

The original proof still handles fully passing or failing filters. In the split version, a failed test falls back to all 64 comparisons. The code stores bounds at scale seven and uses integer thresholds 0, 168 and 182. A more general version could sum the sizes of several disjoint classes with independently decisive bounds.

## Measuring the change

Each row is a GPU time in microseconds for eight batches of 131,072 queries, **including the one-time summary build** for either proof. All three methods use the same mask and the same fallback arithmetic. The direct path has no summary. The union test can return only zero or 64. The split test also accepts the partial-count proof above.

| Base surface | Moving mask | Direct | Union | Split | Split time saved vs direct |
| --- | --- | ---: | ---: | ---: | ---: |
| Ramp | Whole tiles | 1607.776 | 723.424 | 733.440 | 54.38% |
| Ramp | Diagonal | 1670.112 | 1935.424 | 783.136 | 53.11% |
| Ramp | Arbitrary bits | 1675.264 | 2036.896 | 896.480 | 46.49% |
| Near threshold | Whole tiles | 1610.048 | 914.944 | 917.088 | 43.04% |
| Near threshold | Diagonal | 1687.648 | 1936.000 | 1165.440 | 30.94% |
| Near threshold | Arbitrary bits | 1680.480 | 2038.112 | 1254.016 | 25.38% |
| Rough | Whole tiles | 1610.080 | 1937.664 | 1936.192 | −20.25% |
| Rough | Diagonal | 1687.392 | 1936.064 | 1936.928 | −14.79% |
| Rough | Arbitrary bits | 1680.608 | 2040.160 | 2039.040 | −21.33% |

On the ramp with a diagonal edge the split launch medians spanned 781.536–784.544 μs compared with 1654.144–1694.912 μs direct. Its pooled p95 was 788.352 versus 1703.424 μs. Even with 87.5% of queries solved early, 98.12% of 32-query groups still had a fallback. On near-threshold diagonals every group had at least one fallback, yet the split test resolved 52.47% of individual queries. The [eight-word layout](../../hardware/layout-search/) keeps each row of a single tile contiguous.

**Cases that lost.** Paying for the build on just one batch made the split method slower in all nine cases. The ramp diagonal took 309.088 μs versus 210.400 μs direct. With a prebuilt summary it took 549.344 μs over eight batches versus 1676.928 μs direct. Whole tiles need no partial-count rule and sometimes favored the simpler union test. Rough depth defeated both proofs, even with a prebuilt summary.

## Inputs, exactness and limitations

- The [base generator](../../hardware/shadow-updates/stream.hpp) supplies a 32 MiB immutable depth surface with 131,072 disjoint tiles. Receivers have per-tile slopes and moving intercepts. The near-threshold variant adds 12 to the receiver intercept for four of every eight queries. The rough case forces broad residual ranges.
- Whole-tile coverage uses the earlier 50% scattered transition pattern. The diagonal covers $x+y<c$ with $c$ between 3 and 11. The GPU counts using triangular numbers, reflecting the complementary triangle for large cutoffs. The third input supplies two 32-bit words per footprint and uses population counts. The actual depth reduction is $24+(x\bmod 2)+(y\bmod 2)$ on covered taps.
- The model assumes the base remains valid and the mask and shift bounds are trustworthy. A geometry change outside those bounds requires invalidation. The timed paths include mask reads, counting, proof evaluation, any full filtering, required barriers and output. They exclude obtaining masks or cutoffs from scene geometry, initial upload and downstream image reconstruction. Each batch uses 1.5 MiB of receiver inputs and 0.5 MiB of output. Masks use 0.5 MiB for the whole or diagonal tag, or 1 MiB for the arbitrary bits. The reusable plane summary occupies 2 MiB.
- The host enumerates all 64 comparisons with a 64-bit reference. Separate diagnostic shaders report individual decisions, including fallback, and every early answer is checked against that reference. The normal output checks cover 60,162,048 results across nine cases, three algorithms and three timing scopes. The decision audit covers another 18,874,368 entries. The host also checks every diagonal count for cutoffs 0 through 15 and 1,142,570 combinations of interval endpoints and coverage counts around the decision boundaries. All passed.
- Exactly counting an unweighted binary footprint is much narrower than filtering a real depth texture. Unequal weights require sums of the affected weights. Multiple overlapping blockers need an unambiguous partition or tighter interval reasoning. This test provides no image-quality or whole-frame claim for a game.

## Reproduce

Use `python bench.py --detail` to inspect the measurements. In an x64 MSVC developer prompt with `VULKAN_SDK` set, use `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the adjacent hardware studies for their shared source. See the [earlier setup](../../hardware/shadow-packets/#reproduce).

The 3,645 trials used a GTX 970, driver 582.78, MSVC 14.44 `/O2 /arch:AVX2`, Vulkan SDK 1.4.370.0 and Slang 2026.23.1 `-O3 -profile sm_6_6`. Sixteen SPIR-V modules passed validation. A separate synchronization validation run reported no errors. Each launch shuffled scene and method order, with two warm-ups followed by nine timed rounds. Reported times take the median of the five launch medians. Pooled p95 uses nearest rank over 45 observations.

The timing shader names in the driver file are `m` followed by mask index, method index and audit bit. Indices start at zero in the order shown above. Direct and split diagonal shaders used 32 and 31 reported registers. Both arbitrary-bit variants used 31 or 32. Workgroups contain 128 threads. No cache hit, stall, occupancy or DRAM counters were available.

**Next test.** Generate coverage from projected dynamic geometry, charge for resolving overlapping masks, and compare exact weighted counts against direct texture sampling. Include a fallback whenever the depth perturbation cannot be bounded. Measure the single-use case as well as repeated queries.
