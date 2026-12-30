# Does a minimax polynomial beat the phase function?

**Keep the direct expression for eight samples on this device.** The lowest tested degree meeting the accuracy target took 23.232 µs, 11.35% more time than the direct 20.864 µs. Splitting even and odd terms still took 23.040 µs. Both lost in all five launches. Cubing a reciprocal square root saved 1.95% at 32 samples and lost 1.23% at eight.

## GPU time and numerical error

Microseconds per 131,072 outputs. The first two inputs use one cosine per output, evenly spaced over [−1,1] and [0.85,1]. The others average linear scans between random cosines using eight terms, 32 terms or 1–32 terms per invocation. The last input also changes the loop count within a subgroup.

| Input | divide | cube | power | poly5 | poly7 | poly9 | poly11 | split9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| one | 17.568 | 17.600 | 17.760 | 17.632 | 17.728 | 17.792 | 17.792 | 17.664 |
| forward | 17.504 | 17.664 | 17.824 | 17.600 | 17.600 | 17.504 | 17.696 | 17.760 |
| eight | 20.864 | 21.120 | 21.792 | 21.184 | 22.080 | 23.232 | 24.224 | 23.040 |
| long | 45.984 | 45.088 | 51.616 | 46.592 | 52.928 | 57.952 | 63.040 | 58.176 |
| varied | 51.040 | 49.856 | 56.608 | 51.328 | 58.016 | 63.296 | 67.616 | 62.240 |

Pooled p95 in µs for the principal candidates.

| Input | divide | cube | poly9 | split9 |
| --- | ---: | ---: | ---: | ---: |
| one | 18.080 | 17.952 | 17.984 | 17.952 |
| forward | 18.048 | 17.920 | 17.984 | 18.048 |
| eight | 21.504 | 21.408 | 23.680 | 23.456 |
| long | 46.208 | 45.280 | 58.272 | 58.336 |
| varied | 51.456 | 50.304 | 63.776 | 62.560 |

The CPU uses a double-precision reference for each output. The relative error limit is 10⁻⁴. Single-sample results below use the full cosine interval. A small error in the average alone could hide sample errors.

| Method | Maximum relative error | Over limit |
| --- | ---: | ---: |
| divide | 2.7553e-7 | 0 |
| cube | 4.4899e-7 | 0 |
| power | 3.6716e-7 | 0 |
| poly5 | 4.0954e-3 | 129007 |
| poly7 | 4.1935e-4 | 110840 |
| poly9 | 4.2059e-5 | 0 |
| poly11 | 4.2863e-6 | 0 |
| split9 | 4.2228e-5 | 0 |

All eight pipelines reported 14 registers. The experiments do not establish a cause for the time difference. A polynomial's dependent multiply-adds compete with hardware support for reciprocal square roots. Source-level operation counts alone cannot rank them.

## Approximation

At fixed anisotropy g = 0.3 the Henyey–Greenstein phase function is

$$
f(x) = \frac{0.91}{4\pi}\,(1.09-0.6x)^{-3/2}.
$$

The conventional path divides by d√d with d = 1.09−0.6x. Other controls cube an inverse square root or use a general power. The argument stays in [0.49,1.69]. All polynomial coefficients depend on g.

[The generator](fit.py) uses relative-error Remez exchange. At n+2 ordered nodes it solves for n+1 coefficients and an alternating relative error. The stationary points of P/f−1 satisfy

$$
(1.09-0.6x)P'(x)-0.9P(x)=0.
$$

This polynomial has degree n. The solver brackets and refines n extrema, adds the endpoints and repeats until the error alternates with a magnitude spread below 2 × 10⁻¹³. For degrees 5, 7, 9 and 11 the estimated peak relative errors are 0.00409535, 0.00041918, 0.00004179 and 0.00000409. This is a floating-point approximation to a minimax fit. Compiled FP32 is checked separately. Run `python -B fit.py --emit` to regenerate [the expressions](series.slang). Horner evaluation and a separate even/odd schedule share the degree-nine coefficients.

**Next test.** Put the reciprocal-cube expression in a complete lighting loop with shadow reads and variable anisotropy. Large g needs a fresh error analysis.

## Reproduce

The recorded platform was a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V with SM 6.6 and -O3, MSVC 19.44 with /O2 /arch:AVX2 /fp:precise. Each workgroup has 128 invocations. A 2 MiB input buffer and 512 KiB output buffer stay resident across dispatches. Each invocation writes a single mean.

Five process launches each shuffled the methods through two warm-ups and five measured rounds per input. Twelve baseline dispatches in a separate submission preceded each measured dispatch. Times are medians of the five launch medians. Pooled p95 is the 24th of 25 sorted values. GPU timestamps include loads, arithmetic, branching and output stores. They exclude the input generator, upload, readback and checking. Each timed output matched its own method's starting result byte for byte. A separate check run compared every result with double precision. SPIR-V validation and a separate run with Vulkan synchronization validation passed. Register counts come from a separate diagnostic run. Cache hit rates, bandwidth, occupancy and stalls were unavailable.

Use Python 3.10+ to read the archive. A rebuild requires an x64 MSVC developer prompt and VULKAN_SDK.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](phase.slang) · [Inputs and reference](study.cpp) · [Reader](bench.py) · [Errors](results/check.csv) · [Timings](results/timing.csv) · [Statistics](results/stats.csv) · [Shared dispatch](../shader-probe.hpp) · [Build and replay](../../trials.py)
