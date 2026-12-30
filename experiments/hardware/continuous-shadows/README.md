# 78 · Continuous soft shadows in perspective depth

**A lower bound on blocker depth can eliminate a 16-read search even when every light and shadow decision is still unresolved.** With 1,048,576 contact queries, the full filter cost 671.136 µs. Building a two-level range map and testing it cost 473.248 µs including the remaining filtering, a 29.49% saving. The same optimization cost 62.76% extra with only 131,072 queries. Reusing a valid summary reversed that loss.

This extends [the discrete-radius study](../shadow-intervals/) to continuous widths, perspective conversion, a tilted receiver plane, atlas margins and different sample counts. It contains three separate experiments. The initial comparison rebuilds or reuses a summary, the second measures partial updates after a depth change, and the third includes a GPU selector.

## What the bound proves

Write forward perspective depth as $D(t)=A-L/t$, with $A=f/(f-n)$ and $L=nA$ for near and far distances $0<n<f$. Let $z$ be the receiver distance, $B$ the arithmetic mean of accepted blocker distances, $s$ the source radius, $R$ the tile width in texels and $g$ the world width per unit depth. Before clamping, the penumbra radius in texels is

$$
w=\frac{sR(z-B)}{gzB}
  =\frac{sR}{g}\left(\frac{1}{B}-\frac{1}{z}\right)
  =\frac{sR}{gL}\left(D(z)-D(B)\right).
$$

For any nonempty subset of the search region, $D(B)$ is at least the minimum stored depth $d$. Therefore $sR(D(z)-d)/(gL)$ bounds the raw radius from above. This identity uses the projection of the distance mean. Averaging projected depths would change the algorithm. An empty subset already uses one texel. When the upper bound is at most one, both cases have exactly the same clamped radius. **pin** skips the search and performs the complete narrow filter with its original receiver plane.

For **hybrid**, let $U$ bound the clamped width including the one-texel minimum. The plane at the center includes the filter bias. Over the filter, its variation is at most $(|p_x|+|p_y|)U/R$ for slopes $p_x,p_y$ per unit UV. Project the extreme plane distances, clamp them to the depth domain and check the enclosing depth range. A minimum above the highest reference proves full light. A maximum strictly below the lowest reference proves full occlusion. When neither holds, still use the width test. Otherwise the original search and filter run.

### Sampling, precision and coverage

- The [reference](penumbra.slang) has a 4 × 4 blocker pattern, a continuously varying radius clamped to [1, 0.1R] texels and bilinear D32 comparison samples on two rings. Widths up to 2 use five taps, widths through 8 use sixteen and larger widths use thirty-two. The shadow reference varies at each tap. The empty case still filters.
- The [range kernels](levels.slang) gather 32 × 32 extrema with subgroup operations and shared atomics, then reduce 4 × 4 records into 128 × 128 extrema. The smaller and larger grids occupy 32 KiB and 2 KiB for a 2048² active area. The harness reuses larger existing buffer allocations.
- The [proof shader](limits.slang) covers the clamped center ±15 or ±63 texels by reading four records. These spans touch at most two records per axis. A search outside the supported range falls back. An additional margin covers the bilinear neighbors before claiming uniform visibility. Tiles are aligned, square and disjoint.
- A positive depth margin of 0.000008, a factor of 1.0001 and an additive 0.0001 texel widen the width estimate. The plane extent includes another 0.01 texel. These are numerical safeguards tested on this domain. The algebra is exact over real arithmetic. Other projection conventions, floating-point formats, depth ranges and reversed depth require new checks.
- [Exact rational checks](proof.py) covered 4,096 generated cases. The floor held in 1,111 and uniformity in 1,085. Substituting the midpoint for the minimum incorrectly fixed the radius in 27 cases. The script also enumerates every possible block alignment at the three tested tile sizes.

## Full rebuild and fixed atlas

Times in GPU µs. Four square tiles occupy the active area of a 2048 × 2048 D32 atlas. The **8** rows have 1,048,576 receivers and the **1** rows have 131,072. **full** has no summary. **pin** and **hybrid** include both summary kernels and barriers. **cached** runs the same hybrid kernel with the existing correct summary. **local** uses only the center's 32 × 32 record and **force** always uses radius one. Both are deliberately invalid controls.

| Input | full | pin | hybrid | cached | local | force |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| contact8 | 671.136 | 482.720 | 473.248 | 370.400 | 462.176 | 389.184 |
| thin8 | 670.208 | 481.856 | 478.144 | 375.584 | 475.584 | 388.928 |
| bands8 | 1032.928 | 1044.960 | 563.456 | 461.696 | 244.352 | 389.984 |
| medium8 | 1402.080 | 1506.944 | 1507.360 | 1403.488 | 1543.712 | 390.208 |
| broad8 | 2627.808 | 2507.456 | 2209.664 | 2539.008 | 2405.664 | 363.392 |
| rough8 | 1569.728 | 1673.120 | 1667.904 | 1569.760 | 1723.200 | 364.960 |
| edges8 | 1202.592 | 1300.800 | 1300.864 | 1197.344 | 1304.128 | 320.416 |
| threshold8 | 750.976 | 856.512 | 856.864 | 755.776 | 864.768 | 388.192 |
| small8 | 361.792 | 283.104 | 299.296 | 286.592 | 289.888 | 204.096 |
| mixed8 | 884.448 | 940.000 | 951.584 | 920.992 | 849.504 | 237.664 |
| large8 | 2744.608 | 2847.808 | 2841.504 | 2743.136 | 2470.464 | 386.208 |

| Input | full | pin | hybrid | cached | local | force |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| contact1 | 100.096 | 161.984 | 162.912 | 60.096 | 161.248 | 60.544 |
| thin1 | 100.544 | 161.920 | 163.168 | 60.384 | 161.952 | 60.800 |
| bands1 | 146.816 | 233.344 | 178.112 | 76.000 | 125.472 | 60.992 |
| medium1 | 196.768 | 298.240 | 298.624 | 196.416 | 303.616 | 61.312 |
| broad1 | 283.456 | 382.144 | 383.584 | 281.600 | 342.944 | 58.240 |
| rough1 | 222.944 | 324.800 | 326.144 | 222.816 | 329.984 | 59.456 |
| edges1 | 149.088 | 254.336 | 255.936 | 154.080 | 251.680 | 45.376 |
| threshold1 | 109.856 | 213.056 | 213.376 | 111.456 | 215.232 | 60.992 |
| small1 | 53.856 | 54.912 | 57.216 | 44.768 | 54.048 | 33.056 |
| mixed1 | 125.600 | 160.864 | 162.912 | 132.224 | 147.520 | 37.376 |
| large1 | 361.472 | 463.936 | 463.168 | 362.240 | 361.056 | 60.352 |

**hybrid** saved 29.49%, 28.66% and 45.45% on the large contact, thin and bands inputs, winning 5/5 launches each. Pooled p95 values were 474.944, 480.032 and 572.608 µs respectively. The corresponding direct p95 values were 678.688, 672.384 and 1,055.936 µs. On the large random-depth input it lost 6.25%. Registers reported for the direct, width-only and hybrid programs were all 40. The reduction programs reported 17 and 42.

The large **broad** input showed a 15.91% saving despite only 1,088 uniform decisions and 32 fixed widths. Cached execution reduced this to 3.38%. Timing differences here cannot be explained by proven skips alone. The cost of changing memory access order, GPU load or cache state was not isolated. Treat this case as unstable.

### Inputs and correctness

**contact** uses a rippled surface and nearby receivers. **thin** has fine occluders against a deeper plane. **bands** alternates wide near and far layers. **medium** has diagonal layers and **broad** has a deeper separation. **rough** randomizes the depth field. **edges** stresses tile seams and steep slopes. **threshold** puts blockers close to the width clamp, and **large** exceeds the search support of the coarser grid. **small** and **mixed** use 256 and 512 texels per tile respectively. All other tiles are 1024 across.

Every active range record was checked against a CPU scan of the underlying depth values. Diagnostic dispatches checked the width and every early visibility decision against the unmodified full GPU filter. Every valid query matched its full result bit for bit, across 12,976,128 query comparisons per method. This is equivalence to the defined sample pattern. No independent physical-lighting claim follows.

| Input | Fixed radius | Uniform light | Uniform dark | Intermediate visibility | Wrong local | Wrong forced |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| contact8 | 1048576 | 18210 | 36511 | 121376 | 0 | 0 |
| thin8 | 1048576 | 0 | 0 | 335007 | 0 | 0 |
| bands8 | 436176 | 436176 | 436180 | 60540 | 60540 | 60540 |
| medium8 | 0 | 0 | 0 | 1048114 | 0 | 1048114 |
| broad8 | 32 | 32 | 1056 | 517352 | 71220 | 517352 |
| rough8 | 0 | 0 | 0 | 1048309 | 0 | 1044552 |
| edges8 | 0 | 0 | 0 | 693351 | 0 | 638465 |
| threshold8 | 0 | 0 | 0 | 464896 | 0 | 106138 |
| small8 | 1048576 | 33711 | 888 | 379724 | 0 | 0 |
| mixed8 | 0 | 0 | 0 | 556908 | 10450 | 407733 |
| large8 | 0 | 0 | 0 | 999966 | 341529 | 999966 |

The fixed-radius and uniform counts can overlap. The [check records](results/check.csv) also report this intersection, tap counts and maximum and mean absolute errors. The narrow filter was necessary on 335,007 partially lit **thin** queries even though the search was redundant everywhere in that input. The incorrect center-only test changed 60,540 **bands** queries. The largest forced-radius error across **mixed8** was 0.8313 on a zero-to-one scale.

## Updating only what changed

The [refresh test](refresh.hpp) starts from a different prior frame for each column. Zero, one, two or four 1024² tiles were previously clear and now contain the current depth field. The harness captures both prior levels on the GPU, restores them before each trial, and times updating the changed rectangle plus the query dispatch. The current atlas is identical across methods. Restoring history is test setup and excluded. The update rectangle is supplied. Tracking and rendering changed geometry are outside the interval.

| Suffix | Queries |
| --- | ---: |
| 1 | 131,072 |
| 2 | 262,144 |
| 4 | 524,288 |
| 8 | 1,048,576 |

GPU µs in a new run. **reuse** has no changes. **four** rebuilds all four tiles.

| Input | full | reuse | one | two | four |
| --- | ---: | ---: | ---: | ---: | ---: |
| contact1 | 94.208 | 55.936 | 86.976 | 110.336 | 157.408 |
| contact2 | 174.208 | 97.248 | 128.448 | 151.712 | 198.624 |
| contact4 | 329.376 | 179.936 | 211.808 | 234.432 | 282.144 |
| contact8 | 646.720 | 350.240 | 380.640 | 403.680 | 450.976 |
| bands1 | 132.832 | 67.296 | 98.432 | 121.568 | 168.608 |
| bands2 | 242.944 | 117.184 | 148.000 | 171.360 | 217.984 |
| bands4 | 463.264 | 215.904 | 246.464 | 269.472 | 316.800 |
| bands8 | 908.160 | 412.160 | 442.976 | 466.752 | 513.696 |
| broad1 | 275.072 | 274.176 | 304.224 | 327.136 | 379.456 |
| broad2 | 529.984 | 526.016 | 549.536 | 578.144 | 624.256 |
| broad4 | 1205.024 | 1020.032 | 1046.016 | 1057.600 | 1112.800 |
| broad8 | 2684.000 | 2606.592 | 2430.688 | 2259.968 | 2315.936 |
| rough1 | 207.488 | 209.824 | 240.384 | 264.640 | 310.272 |
| rough2 | 384.320 | 386.528 | 417.376 | 439.840 | 487.872 |
| rough4 | 740.192 | 745.792 | 773.312 | 795.968 | 842.848 |
| rough8 | 1448.736 | 1453.792 | 1483.680 | 1506.880 | 1554.912 |

At the lowest count on **contact**, one changed tile won and two lost. With 262,144 queries two tiles won and four lost. With 524,288 all four won. The change in crossover matters for persistent atlases. Uniformly noisy depth never justified a refresh at these counts. Do not assume a linear per-tile cost on the broad case.

The test compared the refreshed ranges with a full rebuild at both levels and every output with the original shader. It also deliberately kept the stale levels. With all four tiles changed on **contact8**, stale bounds gave **651,314 wrong answers**. A cache requires reliable invalidation on redraws, clears or reassignments. These measurements cover aligned, contiguous rectangles only.

## Choosing a shader on the GPU

The [pilot](pilot.slang) samples 128 receivers and nine depths per receiver. It estimates whether widths will clamp or whether a region looks uniformly dark. At least 72 positive votes select the hybrid shader. **scaled** also requires at least one query per eight active texels. **sample** has no such size check. Both rules are heuristics chosen after the first experiments. They only choose a complete program. No estimated visibility is used as an answer.

The [driver](decide.hpp) charges for the pilot, the argument-buffer copy, memory barriers and all four indirect dispatches, including the zero-size commands for inactive paths. Readback checks the counts, the selected path and every output. Both controls in this run use direct dispatches. The two extra workloads keep the contact field through the first 1,229 or 384 columns, then switch to fine layers. They test a spatial mixture absent from the initial run.

| Input | Votes | Full | Hybrid | Sample | Scaled | Scaled saved | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| contact8 | 128 | 663.872 | 462.560 | 470.880 | 471.648 | 28.95% | 5/5 |
| thin8 | 128 | 661.216 | 462.304 | 472.672 | 472.672 | 28.51% | 5/5 |
| bands8 | 96 | 966.976 | 543.200 | 552.864 | 552.672 | 42.85% | 5/5 |
| medium8 | 0 | 1306.464 | 1412.224 | 1316.768 | 1319.744 | -1.02% | 0/5 |
| broad8 | 0 | 2595.328 | 2206.016 | 2836.448 | 2651.296 | -2.16% | 1/5 |
| rough8 | 0 | 1601.152 | 1704.288 | 1608.544 | 1613.120 | -0.75% | 0/5 |
| edges8 | 74 | 1111.232 | 1209.120 | 1225.312 | 1332.704 | -19.93% | 0/5 |
| threshold8 | 2 | 741.984 | 847.328 | 752.864 | 754.208 | -1.65% | 0/5 |
| small8 | 128 | 340.832 | 286.016 | 296.960 | 295.072 | 13.43% | 5/5 |
| mixed8 | 76 | 900.064 | 966.208 | 976.448 | 975.808 | -8.42% | 0/5 |
| large8 | 0 | 2680.320 | 2773.920 | 2691.392 | 2784.864 | -3.90% | 0/5 |
| patch8 | 77 | 917.664 | 849.440 | 860.960 | 859.424 | 6.35% | 5/5 |
| strip8 | 23 | 1200.992 | 1253.024 | 1215.936 | 1217.856 | -1.40% | 0/5 |

| Input | Votes | Full | Hybrid | Sample | Scaled | Scaled saved | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| contact1 | 128 | 97.536 | 160.448 | 171.584 | 112.416 | -15.26% | 0/5 |
| thin1 | 128 | 97.728 | 162.240 | 170.976 | 112.000 | -14.60% | 0/5 |
| bands1 | 93 | 140.128 | 175.232 | 185.088 | 152.896 | -9.11% | 0/5 |
| medium1 | 0 | 186.592 | 289.696 | 197.824 | 201.440 | -7.96% | 0/5 |
| broad1 | 2 | 285.376 | 390.240 | 297.440 | 299.584 | -4.98% | 0/5 |
| rough1 | 1 | 225.152 | 331.104 | 239.232 | 240.608 | -6.86% | 0/5 |
| edges1 | 69 | 139.072 | 245.568 | 150.944 | 151.680 | -9.07% | 0/5 |
| threshold1 | 2 | 107.264 | 210.080 | 118.976 | 117.856 | -9.87% | 0/5 |
| small1 | 128 | 51.168 | 55.296 | 64.608 | 64.512 | -26.08% | 0/5 |
| mixed1 | 72 | 128.512 | 164.896 | 177.056 | 178.240 | -38.70% | 0/5 |
| large1 | 0 | 356.832 | 452.736 | 368.288 | 368.544 | -3.28% | 0/5 |
| patch1 | 77 | 132.416 | 208.128 | 219.616 | 140.768 | -6.31% | 0/5 |
| strip1 | 23 | 166.624 | 259.616 | 177.344 | 176.768 | -6.09% | 0/5 |

The **scaled** rule saved 28.95% on **contact8** and 42.85% on **bands8**. It wrongly picked the hybrid on **edges8**, costing 19.93% above the direct reference, and on **mixed8**, costing 8.42%. The sample is a performance estimate. Its errors never changed a visibility value. On **contact1** a small workload may be better served by the original kernel without any pilot. Repeat with a margin for borderline votes and with realistic scheduling costs before selecting a default.

## Reproduce

A GeForce GTX 970 with driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V at SM 6.6 with -O3, and MSVC 19.44 with /O2 /arch:AVX2 /fp:precise were used. Each study ran five separate processes, two warm-up rounds and five measured rounds in different orders. Times are medians of the launch medians. Pooled p95 is rank 24 of 25. Wins count launches with a lower median than the direct control. The full reference receives the same query order and current depth as each candidate. GPU timestamps exclude input generation, staging, readback and diagnostic dispatches. All timed readbacks were checked. Validation was run separately, including SPIR-V and Vulkan synchronization checks. Register statistics are from an untimed run. GPU occupancy, cache hit rates and stall counters were unavailable.

Use Python 3.10+ to check the records. Rebuilding requires VULKAN_SDK and an x64 MSVC developer prompt. Use fresh output directories.

```text
python -B proof.py
python -B bench.py --detail
python -B refresh.py --detail
python -B decide.py --detail
python -B bench.py --check-only
python -B refresh.py --check-only
python -B decide.py --check-only
python -B bench.py --run --save rerun-main
python -B refresh.py --run --save rerun-updates
python -B decide.py --run --save rerun-selection
```

| Run | Code | Checks | Timing | Diagnostics |
| --- | --- | --- | --- | --- |
| Fixed atlas | [bench.py](bench.py) | [Results](results/check.csv) | [Times](results/timing.csv) | [Statistics](results/stats.csv) |
| Refresh | [refresh.py](refresh.py) | [Results](refresh/check.csv) | [Times](refresh/timing.csv) | [Statistics](refresh/stats.csv) |
| GPU selection | [decide.py](decide.py) | [Results](decision/check.csv) | [Times](decision/timing.csv) | [Statistics](decision/stats.csv) |

[Generators and checks](study.cpp) · [Image harness](../depth-textures/atlas.hpp) · [Shared build and replay](../../trials.py)
