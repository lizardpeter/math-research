# Bounding the glossy contribution of eight area lights

**A bright highlight can survive while the other seven lights are omitted.** With smooth receivers, a central light and seven off-axis panels, an angular bound reduced the median from 573.792 to 124.544 µs. It stayed within 0.00000519 of the reference in linear specular intensity. On rough receivers it omitted nothing and cost 8.08% extra.

The experiment concerns a single monochrome GGX specular lobe under horizontal square emitters. It evaluates a positive weighted sum of 1, 4 or 16 point samples per emitter. It isolates the arithmetic of the lobe and the decision. Apply other lighting components separately. Diffuse, multiple scattering, shadows, texture filtering and actual renderer light selection are outside the timed operation.

## Timing and coverage

GPU µs per 131,072 receivers and eight panels. Dispatches read the same geometry and materials. Each writes the final value and an eight-bit omission mask as two FP32 numbers. Every conditional variant computes its own bounds inside the timed shader.

| Input | full | peak | cheap | cone | budget | vote | unsafe |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ring | 575.136 | 600.064 | 82.272 | 63.392 | 60.992 | 84.416 | 63.360 |
| center | 573.792 | 594.752 | 150.432 | 124.544 | 129.696 | 150.816 | 124.032 |
| weak | 570.528 | 56.256 | 62.240 | 63.008 | 60.960 | 61.920 | 63.104 |
| rough | 574.528 | 599.520 | 620.928 | 620.960 | 621.664 | 619.520 | 614.752 |
| stripe | 571.104 | 591.264 | 608.096 | 608.832 | 597.760 | 614.208 | 485.824 |
| sorted | 572.864 | 597.664 | 215.424 | 196.000 | 195.456 | 214.816 | 193.600 |
| point | 69.344 | 73.440 | 63.424 | 63.424 | 61.280 | 62.272 | 63.744 |
| four | 170.208 | 184.000 | 62.016 | 62.432 | 60.736 | 61.728 | 62.880 |
| pile | 570.272 | 592.064 | 615.712 | 616.288 | 548.512 | 614.944 | 63.424 |
| wide | 574.720 | 594.752 | 620.544 | 620.576 | 621.440 | 618.944 | 620.288 |

The last column is an intentionally unsafe control. For the principal angular test, positive savings mean less time. Pooled p95 and launch wins compare the same two methods. The omission columns count receiver-panel pairs.

| Case | Cone omitted | Budget omitted | Cone saved | Full p95 | Cone p95 | Cone wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ring | 100.00% | 100.00% | 88.98% | 587.104 | 64.896 | 5/5 |
| center | 87.50% | 87.51% | 78.29% | 580.480 | 125.984 | 5/5 |
| weak | 100.00% | 100.00% | 88.96% | 589.376 | 64.704 | 5/5 |
| rough | 0.00% | 12.52% | -8.08% | 580.384 | 636.608 | 0/5 |
| stripe | 75.00% | 78.13% | -6.61% | 589.344 | 630.464 | 0/5 |
| sorted | 75.00% | 78.13% | 65.79% | 580.416 | 198.688 | 5/5 |
| point | 100.00% | 100.00% | 8.54% | 73.952 | 70.144 | 5/5 |
| four | 100.00% | 100.00% | 63.32% | 173.184 | 64.448 | 5/5 |
| pile | 0.00% | 12.50% | -8.07% | 578.208 | 627.392 | 0/5 |
| wide | 3.58% | 12.00% | -7.98% | 582.592 | 629.568 | 0/5 |

The **ring** case puts eight off-axis lights around a narrow lobe. **center** moves one to the middle. **weak** reduces the intensities. **rough** broadens the lobe. In **stripe**, every fourth receiver is rough. **sorted** is an exact permutation of those receivers into contiguous ranges. **point** and **four** repeat the off-axis geometry with new receivers and cheaper per-light sums. **pile** concentrates eight individually faint sources. **wide** uses larger panels, tilted views and a higher normal-incidence reflectance.

The same 75% of pairs were omitted in stripe and sorted, yet the angular check went from a 6.61% loss to a 65.79% saving. Sorting is excluded. All methods used 40 registers in the diagnostic build. The subgroup vote could not rescue the scattered input. When one lane requires a light, the whole subgroup may still need to execute that loop. The direct cost also matters. Savings ranged from 8.54% for one tap to 63.32% for four and 88.98% for sixteen in the off-axis cases.

## Bounding a light before evaluating its samples

Let N and V be the unit normal and view, v = N·V > 0, r the roughness in (0,1] and b = r⁴. For a contributing unit light direction L, define l = N·L > 0, H = normalize(V+L), and R = 2vN−V. Directions below the local horizon contribute zero. With q = 1−(N·H)², the isotropic GGX distribution is

$$
D = \frac{b}{\pi[b+(1-b)q]^2}.
$$

The [stable GGX implementation](../ggx-lobes/) evaluates the denominator using the transverse displacement. There are three useful inequalities.

1. **Reflection separation.** Since L = 2(H·V)H−V, the vector L−R equals 2(HHᵀ−NNᵀ)V. On the plane spanned by H and N the two nonzero eigenvalues of the difference of projectors have magnitude √q. Consequently q ≥ |L−R|²/4.
2. **Masking and Fresnel.** In the correlated Smith term, each square root √(b+(1−b)x²) is at least x for x in [0,1]. Including the incident cosine, the visibility factor is at most 1/(4v). Since V·H = |V+L|/2 ≥ (v+l)/2, Schlick reflectance with 0 ≤ f₀ ≤ 1 is at most F(v/2).
3. **Solid angle.** For a horizontal emitter of area A at height z above the receiver, the solid-angle weight of each area element is at most its area divided by z². This also applies to positive quadrature weights summing to A.

For the angular test, let c point to the panel center, d = |c|, C = c/d, and let a < d be its corner radius. All directions to the panel lie inside the cone of half-angle asin(a/d). The chord distance |L−C| is at most e = √2 a/d, using 1−√(1−x) ≤ x. Hence a lower bound on q is

$$
q_0=\tfrac14\max(0,|C-R|-e)^2.
$$

The resulting upper bound for nonnegative radiance I is

$$
B = \frac{IA\,b F(v/2)}{4\pi v z^2 [b+(1-b)q_0]^2}.
$$

**peak** sets q₀ to zero. **cheap** uses max(0, |C−R|²/8 − e²/4) to avoid the outer length calculation. **cone** uses the displayed bound. **vote** requires the cheap test to succeed for every active lane. These four divide the allowance equally among eight panel slots. **budget** deducts each skipped cone bound from a running balance. It can use spare capacity but introduces a dependency across lights.

## Error accounting

The omission target is 10⁻⁴ per receiver in linear, pre-exposure units. The shader assigns 0.000099 to these tests, leaving a small empirical margin. For nonnegative terms, the total omitted contribution cannot exceed the sum of their individual bounds in real arithmetic. This is an absolute limit. It deliberately allows the entire result of a very dim receiver to disappear. A real renderer must account for exposure, additional lobes, channel gains and accumulation with other approximations.

The **unsafe** control gives every panel the entire allowance. On the pile case that omitted all eight lights, exceeding the limit at every receiver with peak missing intensity 0.00028414. With shared accounting the running budget omitted one panel per receiver and peaked at 0.00003561. Equal shares omitted none there.

The independent CPU implementation computes every quadrature term in double precision, reads each GPU omission mask, and sums the omitted values. Every valid variant passed every fixture. The [error file](results/check.csv) separates missing intensity from FP32 error on retained terms and total absolute error against the full sum. The retained-term mixed budget is |Δ|/(1+|retained|) < 0.0002. These are finite numerical checks. The real-arithmetic proof does not cover arbitrary floating-point rounding or quadrature error against a continuous emitter.

**Next test.** Route already coherent smooth materials to the angular test and compare with direct shading on rough surfaces. Measure the cost of classification and ordering. Check the complete image after exposure and temporal filtering.

## Reproduce

The recorded platform was a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V with SM 6.6 and -O3, MSVC 19.44 with /O2 /arch:AVX2 /fp:precise. Each workgroup has 128 invocations. Inputs comprise three float4 records per receiver and 25 common records. The output occupies 1 MiB. Compute subgroup voting is required.

Five process launches each shuffled the methods through two warm-ups and five measured rounds per input. Twelve baseline dispatches in a separate submission preceded each measured dispatch. Times are medians of the five launch medians. Pooled p95 is the 24th of 25 sorted values. GPU timestamps include loads, arithmetic, branching and output stores. They exclude the input generator, upload, readback and checking. Each timed output matched its own method's starting result byte for byte. A separate check run compared every result with double precision. SPIR-V validation and a separate run with Vulkan synchronization validation passed. Register counts come from a separate diagnostic run. Cache hit rates, bandwidth, occupancy and stalls were unavailable.

Use Python 3.10+ to read the archive. A rebuild requires an x64 MSVC developer prompt and VULKAN_SDK.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](bounds.slang) · [Inputs and reference](study.cpp) · [Reader](bench.py) · [Errors](results/check.csv) · [Timings](results/timing.csv) · [Statistics](results/stats.csv) · [Shared dispatch](../shader-probe.hpp) · [Build and replay](../../trials.py)
