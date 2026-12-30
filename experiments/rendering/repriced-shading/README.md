# Is adaptive shading still worth it after simplifying the lighting formula?

**The faster direct shader won more often.** With the new arithmetic, sharing four corners saved another 15.22% on a smooth curve. Directional interpolation saved 5.31% on a wave that changed direction. On a surface with isolated spikes, four-corner sharing went from a 23.62% win to a 1.54% loss. The number of pixels it reused was identical.

Across these ten profiles weighted equally, full-rate A2121 was the best fixed method at 157.209 μs, down from 284.782 μs with the earlier direct shader. Picking the fastest improved method separately for each profile **in hindsight** would bring that mean to 152.001 μs. That leaves 5.208 μs, or 3.31%, for a selector to work with. This estimate assumes free, perfect knowledge of the profile. It is not a measured schedule or a limit on other algorithms.

**Recommendation for this fixture.** Start with the simplified full-rate formula. Try sharing when a producer already knows the surface is smooth or consistently directional. Refit the [selector costs](../../scheduling/live-choice/) before using them with the new shaders. The earlier score for a direct dispatch is now stale.

## Same-run GPU comparison

Every time is the mean in μs over eight phases of one synthetic 1024×512 profile. Original corners and original lines use the previous expression. The last three columns give every method the faster expression. The directional methods choose a local axis. The two improved adaptive columns use unrolled endpoint evaluation.

| Surface | Original direct | Original corners | Original lines | New direct | New corners | New lines |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 280.420 | 170.184 | 229.152 | 154.796 | **131.236** | 146.228 |
| Ripples | 288.472 | 322.792 | 235.356 | 159.204 | 206.144 | **148.164** |
| Axis change | 286.684 | 320.228 | 234.280 | 158.216 | 204.344 | **149.816** |
| Moving patches | 274.784 | 339.356 | 257.380 | **151.648** | 208.468 | 159.020 |
| Crossed waves | 267.668 | 363.584 | 356.204 | **147.872** | 214.340 | 209.004 |
| Steps | 307.648 | 405.580 | 353.288 | **169.724** | 230.276 | 205.224 |
| Spikes | 281.056 | 214.660 | 295.968 | **155.104** | 157.496 | 179.624 |
| Wipe | 284.532 | 280.008 | 285.568 | **157.124** | 176.280 | 172.124 |
| Rotating wave | 279.864 | 311.920 | 236.708 | 154.488 | 198.220 | **150.392** |
| Rings | 296.688 | 344.776 | 251.652 | 163.912 | 214.860 | **158.932** |

- **Equal reuse, different benefit.** On the smooth curve both corner shaders reused 393,216 pixels. Against their own direct baselines the benefit shrank from 39.31% to 15.22%. The new corner shader won all five paired launches and cut pooled p95 from 182.176 to 153.952 μs. Its five launch means ranged from 130.936 to 144.916 μs. Direct ranged from 154.448 to 171.560 μs.
- **The sign reversed on moving patches.** Local interpolation used to save 6.33%. The new unrolled local method lost 4.86% and raised p95 from 182.400 to 196.256 μs. With crossed waves the loss reached 41.34%. The new direct shader beat the best original method on every profile.
- **Unrolling changed the decision.** On the axis change the improved local shader took 170.468 μs with looped endpoints, slower than direct at 158.216 μs. Unrolling reduced it to 149.816 μs and lowered the peak phase from the direct 179.680 to 172.512 μs. The driver reported 48 registers for the faster variant and 40 for the slower one.
- **Track launch variability.** Absolute times vary across launches and earlier experiments. The relative saving from changing only the direct formula stayed between 44.75% and 44.83% across profiles in these shuffled runs. The experiment measures a single isolated shading pass.

[First five profiles](results/first.csv) · [Last five](results/second.csv) · [Decisions and errors](results/check.csv) · [Pipeline statistics](results/stats.csv) · [Runner](bench.py)

## How to read the comparison

Use the ten [earlier motion profiles](../directional-reuse/), eight phases per profile and the same eight colored lights. Use the [selected quadratic expression](../../approximation/panel-algebra/) at all rates. A corner or line endpoint must store the full incident vector, since each consuming pixel has its own normal. With the opposite-edge expressions $u,v$ and four edge weights $q_i$, that vector is

$$
\pi(hu,\ hv,\ 0.2\textstyle\sum_iq_i-xu-yv).
$$

The direct shader and the adaptive fallback can project immediately. The shared path still has to store the vector separately for each color, synchronize the workgroup, test the pixel and reconstruct. Each direct or fallback evaluation uses the unrolled expression. Two versions of the shared evaluations test whether unrolling those eight-light loops helps.

| Timing column | Method |
| --- | --- |
| `directUnroll` | Original direct shader with the earlier cubic |
| `tight` | Original four corners with the tightened geometric gate |
| `local` | Original per-tile direction choice |
| `directFast` | Full-rate A2121, frozen before this comparison |
| `cornerLoop`, `cornerUnroll` | Same four-corner rule with the new arithmetic |
| `rows`, `cols` | Fixed horizontal and vertical lines, new arithmetic and looped endpoint evaluation |
| `axisLoop`, `axisUnroll` | Same direction choice with the new arithmetic |

The shading gate, material record, moving highlight and logical 4 MiB input and 8 MiB output are unchanged. Each candidate reads current geometry only. All shader variants ran in the same shuffled rounds so a change in GPU clocks across studies cannot masquerade as the improvement from an expression.

## Verification and reproduction

The [shared host](../directional-reuse/lines.cpp) uses its `FACTORED_RUN` switch for this suite. The runner builds the [direct control](../../approximation/panel-algebra/algebra.slang) and supplies the [same weights](../../approximation/panel-algebra/weights.slang) to the [adaptive shader](../curved-reuse/curved.slang). The original methods are compiled with their original expressions. The validation pass independently evaluates the actual polygon angles and the height decisions on the CPU. Every selected-axis value also has to match its fixed-axis control within one millionth. The runner checks the previous [GPU error limits](../curved-reuse/#accuracy) and additionally enforces the full-rate shader's diffuse limit of $2\times10^{-7}$. These tests cover the given domain. They do not extend the geometric proof to FP32 rounding.

Run `python bench.py --detail` for the stored measurements. From a Windows x64 developer prompt with `VULKAN_SDK` set, run `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the neighboring studies for shared source. The system used an NVIDIA GTX 970, driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 `-O3 -profile sm_6_6` and MSVC 19.44 `/O2 /arch:AVX2 /openmp`. All ten SPIR-V modules passed validation. The separate synchronization validation run passed.

GPU timestamps cover one dispatch with reads, tests, any selection, shared memory, fallback and final stores. They exclude upload, readback, kernel compilation and downstream graphics. Five launches vary method and fixture order, with two warm-ups and nine measured rounds for each phase. The mean is over eight phase medians, each computed by taking the median of the five launch medians. The peak is the largest of those eight phase values. Pooled p95 takes nearest rank over 360 observations. Active-lane, memory bandwidth, cache and occupancy counters were unavailable.

All 419,430,400 pixel outputs in the validation set passed. The full-rate rewrite had a peak absolute diffuse error below 0.000000088. Across all methods peak diffuse error was 0.000013450 and peak total RGB error was 0.000017753, rounded upward. No highlight magnitude changed. The geometric decisions were identical for corresponding methods before and after the algebraic change.
