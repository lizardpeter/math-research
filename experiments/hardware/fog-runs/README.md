# When can a fog shader skip the early-exit test?

**Prove the loop length first.** A subgroup-wide choice saved 9.38% on rays with an interior shadow and 9.50% under fractional visibility. It also won on dense fog by keeping a shorter fallback. Direct evaluation of a geometric sum at every change in visibility was slower on all ten sets.

## Measured work

A dispatch integrates 131,072 rays with 20 potential samples apiece. The profiles are synthetic. Visibility samples are provided in GPU memory, so every correct method pays for reading the values it uses. The study excludes the cost of producing or sampling a shadow map, lighting and compositing.

Medians in GPU µs. Each entry includes testing any condition used to choose a path.

| Input | march | ratio | unroll | closed | parts | wide | fixed | fixedRatio | hybrid | vote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| clear | 81.152 | 81.088 | 80.032 | 84.032 | 81.952 | 74.240 | 73.920 | 73.728 | 73.600 | 73.088 |
| block | 81.152 | 80.992 | 80.128 | 89.792 | 82.048 | 74.048 | 73.504 | 73.920 | 73.568 | 73.536 |
| dither | 81.056 | 81.120 | 80.384 | 102.720 | 82.368 | 74.208 | 74.016 | 74.176 | 73.536 | 73.504 |
| soft | 81.152 | 81.248 | 79.872 | 102.304 | 82.048 | 74.208 | 73.760 | 73.984 | 73.280 | 73.440 |
| flat | 83.200 | 80.960 | 80.608 | 87.072 | 82.112 | 74.496 | 73.696 | 74.176 | 73.472 | 73.408 |
| dense | 35.040 | 34.816 | 31.808 | 35.776 | 35.712 | 35.712 | 35.776 | 35.584 | 32.256 | 32.544 |
| mixed | 81.344 | 80.928 | 79.968 | 101.184 | 81.888 | 74.208 | 73.824 | 74.240 | 73.632 | 73.600 |
| border | 81.056 | 80.864 | 80.064 | 90.720 | 81.760 | 74.048 | 73.664 | 73.824 | 73.568 | 73.536 |
| patch | 81.120 | 81.024 | 80.096 | 116.672 | 98.912 | 84.896 | 84.640 | 84.064 | 82.240 | 80.512 |
| tiles | 70.560 | 70.368 | 68.864 | 87.040 | 71.232 | 63.200 | 63.584 | 63.520 | 63.104 | 63.264 |

Pooled p95 in µs and remaining controls. The final column gives the number of faster launch medians out of five for **vote** against **march**.

| Input | march p95 | vote p95 | constant median | all median | ends median, unsafe | vote wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| clear | 85.952 | 76.448 | 73.664 | 73.920 | 22.176 | 5/5 |
| block | 88.640 | 81.472 | 113.632 | 73.856 | 22.016 | 5/5 |
| dither | 83.872 | 74.048 | 113.920 | 73.600 | 85.664 | 5/5 |
| soft | 84.416 | 75.680 | 113.760 | 73.792 | 84.416 | 5/5 |
| flat | 88.160 | 74.688 | 113.760 | 73.792 | 21.664 | 5/5 |
| dense | 36.192 | 33.920 | 35.744 | 35.840 | 35.712 | 5/5 |
| mixed | 88.736 | 81.152 | 114.592 | 73.568 | 85.504 | 5/5 |
| border | 88.704 | 74.688 | 113.280 | 73.888 | 22.208 | 5/5 |
| patch | 88.928 | 82.240 | 131.008 | 84.032 | 101.120 | 5/5 |
| tiles | 78.592 | 64.896 | 93.248 | 63.776 | 72.992 | 5/5 |

- **march** evaluates the exponential density and transmittance at every step with an early exit. **ratio** advances density by multiplication. **unroll** also unrolls the loop while retaining each early exit.
- **closed** evaluates a geometric sum at changes in visibility. **parts** accumulates optical depth by recurrence and evaluates transmission at changes. **wide** unrolls that recurrence. **all** unrolls and evaluates transmission at every boundary. **constant** checks every visibility value first and applies the closed form only when all agree. A failed check can incur a second pass. **ends** is a deliberately invalid control that checks only endpoints.
- **fixed** and **fixedRatio** test an optical-depth bound before running the unrolled full-length loop. One recomputes density directly and one uses the ratio. When the bound fails, they fall back to a loop with early exits. **hybrid** unrolls that fallback as well. **vote** chooses the fixed path only if the bound holds for every active lane in its subgroup.

The **patch** set interleaves one dense ray with three thinner rays. **tiles** reorders exactly those inputs into contiguous ranges. In the first case the hybrid path cost 1.38% extra. In the second it saved 10.57%. Subgroup selection produced 0.75% and 10.34% savings respectively. The small patch margin is insufficient to count on in a different shader. Sorting is excluded.

The fixed path matched or beat the unrolled summation-by-parts variant on most sets. The main practical benefit comes from eliminating a loop-carried stopping decision when it is known to be redundant. The vote shader used 32 registers against 19 for the original march and 14 for the unrolled march. Consider pressure from other work in a real shader.

## Model and proof

At step i, optical depth is Dᵢ = b + a exp(−ih). The nonnegative coefficients include step length, and a incorporates any common jitter offset. The transmittance after n steps is Tₙ = exp(−ΣDᵢ), with T₀ = 1. The original march stops when T drops below 0.01 or after 20 steps. In real arithmetic the total optical depth satisfies

$$
\sum_{i=0}^{19}D_i \le 20\left(b+a\exp(\max(0,-19h))\right).
$$

If this upper bound is at most 4.59, every prefix has transmittance above 0.01 because 4.59 < ln 100. The margin is a practical floating-point precaution for this domain. The proof assumes the stated profile. Unmodeled fog banks, clipping, density clamps or a varying step length need separate bounds or fallback.

For an eligible ray and per-step visibility vᵢ, summation by parts yields

$$
\sum_{i=0}^{19} v_i(T_i-T_{i+1}) =
v_0 + \sum_{i=1}^{19}(v_i-v_{i-1})T_i - v_{19} T_{20}.
$$

For constant visibility this only needs the endpoints of transmission. But equal visibility at the endpoints cannot establish constancy. The shortcut failed on **all 131,072** rays with an interior blocker and reached absolute error 0.614. A proof from another data structure would be needed to skip interior visibility reads.

The geometric sum for n cells is nb + a(1−exp(−nh))/(1−exp(−h)). When |h| < 0.01 the shader uses nφ(nh)/φ(h) for the ratio, where φ(x) = (1−exp(−x))/x is expanded through degree five and φ(0) = 1. This avoids a vanishing denominator. The recurrence variants avoid this quotient entirely.

## Accuracy and limits

The reference sums the discrete cells in double precision, using expm1 for thin layers and the original cutoff. The absolute budget is 10⁻⁵ in normalized scalar scattered light. All twelve valid methods stayed below 3.48 × 10⁻⁶ across the ten fixtures. This comparison says nothing about error from approximating a continuous medium with 20 samples.

The **clear** input has constant visibility, **block** has a hidden interior, **dither** uses random binary shadows, **soft** changes fractional visibility at every step, **flat** includes zero and nearly zero slopes, **dense** stops after five samples, **mixed** interleaves four visibility patterns and **border** straddles the small-slope switch. The last two inputs stress adjacent rays with different stopping behavior.

**Next test.** Include shadow-map lookups and variable fog volumes. Test whether the extra registers cost more than the saved stopping decisions, especially on long frames.

## Reproduce

The recorded platform was a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V with SM 6.6 and -O3, MSVC 19.44 with /O2 /arch:AVX2 /fp:precise. Each workgroup has 128 invocations. The input is 23 FP32 planes totaling 11.5 MiB. The output is one 512 KiB plane. The vote method needs subgroup voting in compute shaders.

Five process launches each shuffled the methods through two warm-ups and five measured rounds per input. Twelve baseline dispatches in a separate submission preceded each measured dispatch. Times are medians of the five launch medians. Pooled p95 is the 24th of 25 sorted values. GPU timestamps include loads, arithmetic, branching and output stores. They exclude the input generator, upload, readback and checking. Each timed output matched its own method's starting result byte for byte. A separate check run compared every result with double precision. SPIR-V validation and a separate run with Vulkan synchronization validation passed. Register counts come from a separate diagnostic run. Cache hit rates, bandwidth, occupancy and stalls were unavailable.

Use Python 3.10+ to read the archive. A rebuild requires an x64 MSVC developer prompt and VULKAN_SDK.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](fog.slang) · [Inputs and reference](study.cpp) · [Reader](bench.py) · [Errors](results/check.csv) · [Timings](results/timing.csv) · [Statistics](results/stats.csv) · [Shared dispatch](../shader-probe.hpp) · [Build and replay](../../trials.py)
