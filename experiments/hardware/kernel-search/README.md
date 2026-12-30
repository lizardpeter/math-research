# 77 · Searching compiled lighting shaders on one GPU

**Walking the set bits of a visibility mask was the consistent result.** The selected shader took 325.120 µs across five held-out batches, compared with 404.672 µs for the hand-written grid and 379.552 µs for the same arithmetic using a fixed scan. These sums of per-case medians correspond to 19.66% and 14.34% less GPU time. This result assumes the visibility mask is already available.

## Search and selection

Use the [specialized regular grid](../differential-tiles/tiles.slang) from study 74 as the hand-written **grid** baseline. Every invocation computes one receiver, including its own material, RGB diffuse response, visibility and a sharp highlight. There are eight horizontal panels and sixteen quadrature points on each visible panel. The mask and light data use the same layout across all programs.

The [driver](bench.py) compiles 36 additional Slang programs, validates each SPIR-V module, checks all outputs against a separate CPU double-precision implementation and times the actual GPU pipelines. A failed correctness test aborts the run. Each tested variant fixes the grid to 4 × 4. The baseline also supports 2 × 2, so **v0000** isolates the effect of specializing this choice. A candidate name encodes four switches after the letter v.

| Digit | 0 | 1 | 2 |
| --- | --- | --- | --- |
| Light traversal | Scan eight and branch | Unroll scan with branches | Visit lowest set bit and clear it |
| Arithmetic | Divide projection by the fourth power of distance | Square a reciprocal | Collapse symmetric sample pairs |
| Axis | Columns along X | Columns along Y | |
| Summation | Accumulate four columns before final dot | Reduce each row first | |

The first three workloads select one program with the smallest sum of medians, using the name to break ties. The original baseline participates in the search. All five other workloads are excluded from selection. This is an offline ranking per GPU, driver and compiler. There is no per-frame timing or per-case choice of the winner.

### Why pairing looked promising

Let $s$ be the even part of squared distance, $t=2ya$ its signed displacement, $B$ the central projection and $u=n_y a$ its displacement. Adding the two symmetric terms gives

$$
\frac{B+u}{(s+t)^2}+\frac{B-u}{(s-t)^2}
=\frac{2[B(s^2+t^2)-2ust]}{(s^2-t^2)^2}.
$$

This replaces two divisions with one in the expression. It also introduces more products and a subtraction. Only the compiled timings determine the ranking. The denominator difference deserves additional precision tests near the emitter. All tested points are above the receiver horizon.

## Timing

GPU µs per 131,072 receivers. The first three rows are the calibration set. The last five are the held-out set.

| Input | grid | v0000 | v0010 | v1210 | v2010 | v2110 | v2201 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 86.816 | 81.504 | 81.440 | 81.344 | 79.584 | 80.288 | 81.056 |
| moving | 86.432 | 81.216 | 81.280 | 81.056 | 66.016 | 66.080 | 68.480 |
| scatter | 86.176 | 80.960 | 80.672 | 80.128 | 43.584 | 43.712 | 43.680 |
| near | 86.816 | 81.696 | 81.568 | 81.376 | 80.064 | 79.808 | 81.440 |
| offset | 64.256 | 60.768 | 60.672 | 56.416 | 43.584 | 43.840 | 43.872 |
| sparse | 81.088 | 75.808 | 75.616 | 71.808 | 42.208 | 42.240 | 42.368 |
| ragged | 85.536 | 80.160 | 80.032 | 80.992 | 79.168 | 79.200 | 79.616 |
| noise | 86.976 | 82.048 | 81.664 | 81.568 | 80.096 | 80.416 | 80.672 |

**flat** is dense. **moving** varies the set of visible lights in a pattern and **scatter** picks two distinct random lights per receiver. The held-out set includes a nearer light plane, a shifted setup with pairs shared in 8 × 8 regions, one random light with some groups entirely empty, one lane per 32 seeing all eight while the rest see zero or one, and noisy heights with differing emitter heights. The tests provide visibility as input. They exclude creating, ordering or storing a scene's light lists.

| Held out | v2010 saved vs grid | v2010 saved vs v0010 | v2010 p95 µs | Wins vs grid |
| --- | ---: | ---: | ---: | ---: |
| near | 7.78% | 1.84% | 89.984 | 4/5 |
| offset | 32.17% | 28.16% | 44.448 | 5/5 |
| sparse | 47.95% | 44.18% | 43.072 | 5/5 |
| ragged | 7.44% | 1.08% | 86.848 | 5/5 |
| noise | 7.91% | 1.92% | 88.768 | 5/5 |

The full search chose **v2010** at 189.184 µs across calibration, versus 259.424 µs for **grid**. The best variant using reciprocal multiplication cost 190.080 µs and the best using symmetric pairs cost 193.216 µs. The best fixed scan cost 243.392 µs and the best unrolled scan cost 242.528 µs. The reciprocal and pair rewrites did not improve the winning traversal enough to make them first choice.

A fixed scan may execute the body for each light that any lane needs. Walking the set bits instead bounds iterations by the longest active list in the subgroup, even if the light IDs differ. It also changes memory addresses across lanes. The **ragged** case exposes the cost of one long list. **v2010** only saved 1.08% there against **v0010**. The unrolled paired variant **v1210** was slower on **ragged** than the fixed scan **v0010**.

### Stability and compiler evidence

Re-ranking separately inside each launch gives **v2110**, **v2110**, **v2010**, **v2010**, **v2100**. Every launch selects the same traversal. Differences among the fastest arithmetic choices are too small to justify a universal ranking.

| Program | Reported registers | Reported binary size in bytes |
| --- | ---: | ---: |
| grid | 40 | 2816 |
| v0010 | 44 | 2304 |
| v1010 | 47 | 11776 |
| v1210 | 39 | 11200 |
| v2010 | 40 | 2368 |
| v2210 | 39 | 2240 |

The fewest registers and smallest binary both failed to predict the winner. The driver statistics contain an implausible local-memory field, which is preserved raw and excluded from interpretation. Register counts and code sizes alone do not establish occupancy, spills or cache efficiency.

All 296 input and program combinations passed. The largest absolute linear diffuse error was below 0.000000079 per channel. The highlight peak error was below 0.00000503, and the highlight outputs matched the hand-written baseline throughout. There is no second architecture result. Repeat the search when changing hardware, compiler, mask format or light data layout.

## Reproduce

The recorded platform was a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V with SM 6.6 and -O3, MSVC 19.44 with /O2 /arch:AVX2 /fp:precise. Each workgroup has 128 invocations. Driver diagnostics are optional when rerunning on another device.

Five process launches each shuffled the methods through two warm-ups and five measured rounds per input. Twelve baseline dispatches in a separate submission preceded each measured dispatch. Times are medians of the five launch medians. Pooled p95 is the 24th of 25 sorted values. GPU timestamps include loads, arithmetic, branching and output stores. They exclude the input generator, upload, readback and checking. Each timed output matched its own method's starting result byte for byte. A separate check run compared every result with double precision. SPIR-V validation and a separate run with Vulkan synchronization validation passed. Register counts come from a separate diagnostic run. Cache hit rates, bandwidth, occupancy and stalls were unavailable.

Use Python 3.10+ to read the archive. A rebuild requires an x64 MSVC developer prompt and VULKAN_SDK.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](search.slang) · [Inputs and reference](study.cpp) · [Reader](bench.py) · [Errors](results/check.csv) · [Timings](results/timing.csv) · [Statistics](results/stats.csv) · [Shared dispatch](../shader-probe.hpp) · [Build and replay](../../trials.py)
