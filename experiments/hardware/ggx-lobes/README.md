# Stable evaluation of smooth GGX highlights

**The largest improvement was numerical.** In the mirror stress test, measuring the perpendicular component directly reduced peak mixed error from 0.1601 to 0.00003781. The GPU took 78.720 µs versus 79.392 µs with the standard formula. That small timing difference is specific to this standalone implementation. A faster scalar shortcut missed nearly every deliberately aligned highlight at grazing incidence.

## Accuracy first

Each case has 131,072 receivers, eight lights and 1,048,576 scalar results. Each result is the specular contribution of a single unit-radiance light, including the incident cosine. The reference uses double precision, renormalizes the stored input vectors, and computes the masking term from the two Smith lambda terms. It shares the GGX and Schlick model with the shader.

The primary test is |GPU−reference|/(1+|reference|) ≤ 10⁻³. This limits absolute error near zero and approaches relative error on bright peaks. Counts above the limit follow.

| Input | standard | scalar | cross | length | frame | ratio | project | guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rough | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| satin | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| mirror | 99346 | 94645 | 0 | 0 | 0 | 0 | 0 | 0 |
| mixed | 24806 | 23436 | 0 | 0 | 0 | 0 | 0 | 0 |
| grazing | 97859 | 130718 | 40 | 39 | 39 | 39 | 0 | 0 |
| shift | 3584 | 3259 | 0 | 0 | 0 | 0 | 0 | 0 |
| skew | 95686 | 130651 | 5 | 5 | 5 | 5 | 0 | 0 |

The 10⁻⁴ secondary budget is stricter. The conditional correction still missed 4,462 grazing values and 2,540 in the additional skewed test. At grazing incidence, the reference reaches about 900,000 before exposure. Even small relative errors can represent hundreds of linear units. Check compressed highlights and temporal stability in an image before drawing conclusions about perception.

## GPU cost

Medians in microseconds. Every light normalizes its direction using the same per-receiver position and uniform emitter locations. The output retains every light separately, avoiding cancellation in a sum.

| Input | standard | fifth | merged | scalar | cross | length | frame | ratio | project | guard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rough | 79.840 | 79.424 | 80.256 | 76.640 | 81.216 | 78.368 | 80.096 | 79.392 | 84.736 | 83.936 |
| satin | 79.360 | 79.232 | 79.680 | 76.864 | 80.800 | 78.240 | 80.704 | 78.976 | 84.640 | 83.712 |
| mirror | 79.392 | 79.328 | 79.616 | 76.928 | 80.608 | 78.720 | 79.904 | 78.624 | 84.384 | 83.616 |
| mixed | 79.104 | 79.648 | 79.712 | 76.512 | 80.928 | 78.560 | 79.584 | 79.232 | 84.832 | 84.064 |
| grazing | 79.936 | 79.968 | 80.000 | 76.864 | 80.480 | 78.304 | 79.616 | 79.040 | 84.480 | 91.360 |
| shift | 79.488 | 79.424 | 79.488 | 77.024 | 80.864 | 78.592 | 80.288 | 79.168 | 84.480 | 83.808 |
| skew | 79.360 | 79.232 | 79.840 | 76.224 | 80.576 | 78.336 | 80.160 | 79.424 | 85.408 | 90.752 |

Pooled p95 in µs for selected methods.

| Input | standard | length | project | guard |
| --- | ---: | ---: | ---: | ---: |
| rough | 87.776 | 86.464 | 91.008 | 89.888 |
| satin | 80.864 | 79.712 | 89.856 | 87.040 |
| mirror | 80.544 | 80.128 | 90.816 | 85.408 |
| mixed | 87.584 | 86.656 | 86.560 | 91.616 |
| grazing | 85.184 | 79.616 | 91.584 | 93.920 |
| shift | 85.888 | 80.224 | 93.344 | 91.840 |
| skew | 81.792 | 85.664 | 92.896 | 98.752 |

The standard shader reported 32 registers. Length and both correction shaders reported 30. The scalar path used 29. Near grazing, the cheaper branchless projection cost 5.68% more than standard, whereas conditional correction cost 14.29% more. Selecting which individual light receives correction varies across neighboring lanes. No hardware branch counters were available.

## Why the formulas differ in FP32

For unit view and light directions V and L, set U = V + L, H = U/|U|, with unit surface normal N. Let b = roughness⁴. The GGX distribution uses the square of

$$
d = 1 + (b-1)(N\cdot H)^2.
$$

For a near-perfect highlight the two large terms nearly cancel. With roughness 0.045, b is only about 4.1 × 10⁻⁶. The subsequent reciprocal square amplifies the error. Let z = N·U and t = |N × U|². In the tested front-facing domain

$$
d = \frac{t+bz^2}{t+z^2}, \qquad V\cdot H=\frac{\sqrt{t+z^2}}2.
$$

Both numerator terms are nonnegative. The cross product computes small transverse displacement directly. In contrast, replacing |U|² by 2+2(V·L) and inferring displacement by subtraction is especially sensitive as V approaches −L.

- **standard**, **fifth** and **merged** evaluate the normalized half vector. The last two expand the fifth power, then combine denominators. Neither change addresses the cancellation.
- **scalar** uses the unit-vector shortcut. **cross** keeps a separate dot for Fresnel. **length** uses both identities above. **frame** measures transverse displacement in an orthonormal basis for upper-hemisphere normals. **ratio** squares the reciprocal ratio in the final expression.
- **project** exploits (V+L)·(V−L) = 0. With W = V−L, subtract W(U·W)/max(|W|²,10⁻¹⁰) from U to remove residual displacement from unequal rounded lengths. **guard** only does so for |U|² below 0.04. This cutoff is empirical. Near parallel directions, projecting unconditionally can amplify roundoff. It raised the mirror test's peak mixed error to 0.000661.

The generator includes rough and satin finishes, near-mirror receivers at roughness 0.045–0.12, a mixed set with every fourth receiver smooth, near-opposed light and view directions, changed angles and roughness, and a final skewed grazing case. Smooth samples aim the normal near the half vector of one of the eight lights. These frequencies are stress conditions. They provide no estimate of the proportion of real pixels affected. Degenerate half vectors, back-facing views, textures, anisotropy, multiple material lobes, and tone mapping lie outside this experiment.

**Next test.** Compare the length form for ordinary materials and projected correction for grazing-sensitive materials in a complete shader. Look for sparkling in moving specular peaks and check the fastest compiler output for each architecture.

## Reproduce

The recorded platform was a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V with SM 6.6 and -O3, MSVC 19.44 with /O2 /arch:AVX2 /fp:precise. Each workgroup has 128 invocations. Inputs comprise three 16-byte records per receiver and eight light records. Eight output planes contain 4 MiB of values.

Five process launches each shuffled the methods through two warm-ups and five measured rounds per input. Twelve baseline dispatches in a separate submission preceded each measured dispatch. Times are medians of the five launch medians. Pooled p95 is the 24th of 25 sorted values. GPU timestamps include loads, arithmetic, branching and output stores. They exclude the input generator, upload, readback and checking. Each timed output matched its own method's starting result byte for byte. A separate check run compared every result with double precision. SPIR-V validation and a separate run with Vulkan synchronization validation passed. Register counts come from a separate diagnostic run. Cache hit rates, bandwidth, occupancy and stalls were unavailable.

Use Python 3.10+ to read the archive. A rebuild requires an x64 MSVC developer prompt and VULKAN_SDK.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](lobe.slang) · [Inputs and reference](study.cpp) · [Reader](bench.py) · [Errors](results/check.csv) · [Timings](results/timing.csv) · [Statistics](results/stats.csv) · [Shared dispatch](../shader-probe.hpp) · [Build and replay](../../trials.py)
