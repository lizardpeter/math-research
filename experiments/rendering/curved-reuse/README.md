# Sharing eight colored lights over curved surfaces

**On a smooth curved receiver, four corner evaluations per 4×4 tile cut GPU shading time by 39.88%.** At eight lights the same shader was 35.18% slower on ripples. A single light always favored direct shading. A moving highlight and random normal detail stayed at full rate. The largest difference in the highlight channel against direct shading was zero across all tested pixels.

The practical finding is that a tile can preserve full-rate material detail and still share diffuse illumination on a surface whose depth changes at every pixel. The [geometric test](#why-curvature-changes-the-test) must account for how far the actual pixel lies from the interpolated surface. Under the right conditions that correction costs only integer operations.

## Isolated GPU measurements

Each time is in microseconds for 524,288 pixels on a GTX 970. Both methods were tested with and without unrolling. A preliminary launch motivated comparing unrolled direct to looped sharing throughout the main study. The full controls are below. The last column lists the slowest phase for those two methods, direct first.

| Profile | Lights | Pixels shared | Groups with fallback | Direct loop | Direct unrolled | Share loop | Share unrolled | Saving | Slowest phase |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 8 | 75.00% | 0.00% | 305.948 | 267.492 | 160.816 | 176.720 | 39.88% | 267.616 / 160.928 |
| Spikes | 8 | 73.44% | 16.67% | 305.956 | 267.536 | 202.556 | 220.372 | 24.29% | 267.680 / 202.656 |
| Wipe | 8 | 37.42% | 51.17% | 306.120 | 267.628 | 261.488 | 267.144 | 2.29% | 267.776 / 349.504 |
| Ripples | 8 | 17.56% | 100% | 306.012 | 267.600 | 361.736 | 363.284 | −35.18% | 267.712 / 361.824 |
| Steps | 8 | 0% | 100% | 306.308 | 267.832 | 349.620 | 345.708 | −30.54% | 267.904 / 349.856 |
| Smooth | 1 | 75.00% | 0% | 83.584 | 83.272 | 89.636 | 87.980 | −7.64% | 83.488 / 89.760 |
| Spikes | 1 | 73.44% | 16.67% | 83.556 | 83.240 | 92.200 | 90.468 | −10.76% | 83.360 / 92.288 |
| Wipe | 1 | 37.42% | 51.17% | 83.488 | 83.256 | 92.336 | 90.756 | −10.91% | 83.456 / 96.352 |
| Ripples | 1 | 65.46% | 33.33% | 83.592 | 83.268 | 95.084 | 93.272 | −14.19% | 83.424 / 95.232 |
| Steps | 1 | 0% | 100% | 83.596 | 83.272 | 96.388 | 94.848 | −15.75% | 83.424 / 96.544 |

- **One outlier pixel in 64 cost 41.740 μs.** Comparing smooth to spikes, only 1.56 percentage points of reuse disappeared. Yet one in six noncorner lane groups now needed the direct branch. On ripples every group needed it and many also interpolated. This case was slower than falling back everywhere.
- **The mean can hide a bad transition.** The eight-light wipe won on average in five out of five launches. Its pooled p95 rose from 275.232 to 349.920 μs. For smooth curvature the p95 fell from 276.672 to 170.048 μs. The five smooth launch means ranged from 267.288 to 283.396 μs direct and 160.728 to 170.144 μs with reuse.
- **Unroll decisions changed with evaluation frequency.** At eight lights unrolling saved 38.456 μs direct on smooth curvature and cost 15.904 μs with reuse. [Compiler-reported register counts](results/stats.csv) went from 38 to 48 direct and 48 to 56 shared. The data establish a timing change, without isolating register pressure as its cause.

[One-light trials](results/time1.csv) · [Eight-light trials](results/time8.csv) · [Quality and decisions](results/check.csv) · [Runner](bench.py) · [GPU benchmark](curved.cpp)

## Accuracy

The validation run compared all 167,772,160 pixel outputs against an independent double-precision CPU implementation using actual polygon edge angles. It recomputed every decision using moments of all four 3D displacements. All decisions agreed. At most $3\times10^{-5}$ absolute geometric error was allowed per linear diffuse channel. The measured peak diffuse error including shader arithmetic was $1.145\times10^{-5}$. The peak RGB error against the analytic result including the highlight was $1.674\times10^{-5}$. The largest RGB difference against the looped direct GPU path was $1.145\times10^{-5}$.

The highlight itself differed from its double-precision reference by up to $1.358\times10^{-5}$ even in direct shading. The moving lobe magnifies tiny normalization errors. The empirical release limits were $3.2\times10^{-5}$ for diffuse error and RGB difference against direct, $5\times10^{-5}$ for total RGB error, $1.8\times10^{-5}$ against reference gloss and $10^{-5}$ against direct gloss. These finite checks cannot certify other scenes, drivers or exposure curves.

## Why curvature changes the test

Let $p$ be the current surface point. Write $p_i$ for the four actual corner positions and $w_i$ for bilinear weights, all nonnegative and summing to one. For a light of area $A$ and minimum separation $d$, the [first experiment](../panel-irradiance/) bounds the field Jacobian by $2A/d^3$ and the quadratic Taylor remainder by $3A\|p_i-p\|^2/d^4$. Expand each corner about **the current pixel** and sum before taking norms. Per color channel the interpolation error is at most

$$
L\left\|\sum_i w_i(p_i-p)\right\|+Q\sum_i w_i\|p_i-p\|^2,\qquad
L=\sum_j 2 A_j c_j/d_j^3,\quad Q=\sum_j 3 A_j c_j/d_j^4.
$$

Here $c_j$ is the nonnegative radiance of light $j$ in that channel. Projecting onto the pixel's own unit normal and multiplying by reflectance in $[0,1]$ preserve the bound. The first term disappears when the actual position agrees with the bilinear reconstruction. In this orthographic test the discrepancy is entirely vertical. Even an isolated **interior** height spike can escape a check of the four corners alone.

[An independent NumPy check](bound.py) uses four other colored panels, a different pixel pitch and double precision. On 512 random tiles per shape, dropping the first term underestimated at least one pixel's error on 76 curved tiles and 511 rippled tiles. With the correction all tested bounds held. At a $10^{-5}$ tolerance the corrected bound admitted 112 rippled tiles, the looser bound using mean distance admitted zero and brute force found 323 safe. Those failures count underestimates of the mathematical bound. Perceptual error was outside the test.

## Making the geometric decision reproducible

- The [GPU test](curved.slang) uses an orthographic 1024×512 surface, pixel pitch $1/256$, with height $h/65536$ for integer $0\le h<65536$. The error contract concerns these stored positions. Sine waves move through eight phases. Other fixtures add ripples, alternating steps, a moving set of spikes at one pixel in 64, or a wipe from smooth to stepped.
- The [generator and reference](surface.hpp) supply the same packed normal and scalar reflectance to all variants. Each surface record occupies eight bytes. We vary two normal components per pixel over $[-0.18,0.18]$ before normalizing with a positive unit third component. Every emitter corner is above the local horizon because $2.5-0.18(4+1.825)>0$. There is no occlusion or clipping. The additional highlight is a moving normalized half-vector surrogate with a 256th-power lobe. Its evaluation, the material and the final normal projection stay at full resolution.
- All rectangles have area 0.4 and separation at least 2.5 over the entire interpolation segment. The smallest adjacent ray cosine exceeds 0.875 since normalized directions along a unit edge differ in norm by at most $1/2.5$. All variants use the [same cubic](../../approximation/polygon-edge/). The maximum sum of channel radiances is one or 4.75. Round the coefficients **up** to $L=1/16$ for one light or $1/4$ for eight, and $Q=5L/8$.
- Write $a_i=9w_i$, $u_i=h_i-h$, and $x,y\in\{0,1,2,3\}$ for the local pixel coordinates. Define $R=|\sum_i a_i u_i|$ and $S=\sum_i a_i u_i^2+9(65536)[x(3-x)+y(3-y)]$. The horizontal contribution follows by computing the second moment of a two-point distribution on 0 and 3. Use direct evaluation unless

$$
524288R+5S \le \left\lfloor \frac{72\cdot 65536^2 \cdot 0.00003}{L} \right\rfloor .
$$

- Before squaring, reject any absolute height difference above 2048 and use clamped operands for speculative arithmetic. Also reject $R>284$ before multiplying, with the product evaluated using the capped value. The raw $R$ is at most 589,815. The capped expression is below 350 million and fits signed 32-bit integers. The right-hand sides are 148434069 and 37108517. This exact gate bounds ideal diffuse interpolation. The cubic, FP32 arithmetic, highlight and downstream operations are separate sources of error.

## What the hardware paid for

A direct dispatch covers 16×8 pixels per workgroup. The adaptive method covers eight adjacent 4×4 tiles in a 32×4 strip. The first 32 threads evaluate all four corners of every tile and write nine RGB vector components and height per corner to 1,280 bytes of shared memory. After one barrier each of the other 96 threads tests its own interpolation error. Failed pixels evaluate all lights. A successful pixel projects each corner with **its own** normal and interpolates the projected values.

The percentages below count all pixels, including the 25% corner cost. The fallback group denominator is 12,288 noncorner sets of 32 consecutive local indices. These are calculated from the checked output tags and the specified lane mapping on a device with subgroup size 32. They are a model of branch participation. We did not measure active-lane, cache, DRAM, stall or occupancy counters. The driver reports a 64 GiB local-memory value even on the small direct shader, so that field cannot establish spills.

The input occupies 4 MiB, the float4 output 8 MiB. The output stores RGB and the highlight magnitude, with the latter's sign carrying the reuse bit. The same pipelines run for timing and verification. No intermediate image, saved history or separately computed curvature map is used. Timings include all reads from the resident surface, decisions, synchronization, fallback and output inside one compute dispatch. Excluded are generating and uploading the common surface, pipeline creation, readback and later rendering.

## Reproduce

Use `python bound.py` for the independent mathematical check, then `python bench.py --detail` for the archive. To build and check on Windows, use an x64 MSVC developer prompt with `VULKAN_SDK` set and run `python bench.py --check-only`. Use `python bench.py --run --save fresh` to rerun timing. Keep the neighboring [Vulkan harness](../../hardware/shadow-reuse/device.hpp) and its dependencies in place.

The recorded system used a GTX 970, driver 582.78, MSVC 14.44 `/O2 /arch:AVX2 /openmp`, Vulkan SDK 1.4.370.0 and Slang 2026.23.1 `-O3 -profile sm_6_6`. OpenMP is used for the offline CPU reference. All eight modules passed `spirv-val` for Vulkan 1.2. A separate run with synchronization validation was clean. An initial version emitted an integer dot-product capability the device configuration had not enabled. Componentwise integer products and sums fixed that before recording the data.

Five launches shuffled fixtures and, within each round, method order. Two warm-ups precede nine timed rounds for each case. For each of eight phases take the median of the five launch medians. Report the mean and maximum across those eight phase values, distinct from the pooled nearest-rank p95 over 360 samples. This is an isolated shading benchmark. A smooth average cannot establish a frame-time win on a full renderer.

**Next experiment.** On the ripples, try a pair of samples aligned with the direction of lower curvature. Check the error in the same world-space coordinates. Compare both orientations with the four-corner and direct methods, including a change of direction partway through the animation.
