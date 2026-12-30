# Bounded temporal lighting on the GPU

**The packed predictor won when enough expensive work disappeared together.** At 64 lights Slow fell from 706.016 to 242.432 µs. With a different seed the saving was 65.59%. Reducing history from 48 to 16 bytes per sample saved 26.14% against full-precision Tangent on Slow. With just eight lights the faster direct shader beat every history method.

Each entry is GPU µs per **eight-frame sequence** of 256×256 samples. Both direct controls evaluate every frame. Loop iterates within each of four groups. Direct unrolls each group and was faster on all these inputs. All three cache variants use that same unrolled group evaluation on refresh.

| Case | loop | direct | hold | tangent | packed |
| --- | ---: | ---: | ---: | ---: | ---: |
| still | 833.792 | 705.536 | 240.736 | 328.576 | 242.752 |
| slow | 832.032 | 706.016 | 514.400 | 328.224 | 242.432 |
| repeat | 831.456 | 704.416 | 514.528 | 327.488 | 242.400 |
| thin | 236.544 | 171.808 | 232.320 | 307.168 | 195.840 |
| limit | 834.528 | 709.856 | 892.160 | 542.848 | 486.784 |
| fast | 832.544 | 706.656 | 892.640 | 839.392 | 823.968 |
| group | 1033.888 | 866.656 | 597.504 | 512.480 | 433.920 |
| spread | 832.448 | 706.464 | 770.784 | 857.184 | 816.288 |
| edit | 1030.336 | 868.160 | 719.424 | 551.712 | 478.016 |
| mask | 894.464 | 776.576 | 572.448 | 481.472 | 404.512 |
| cut | 836.928 | 708.448 | 508.576 | 393.504 | 316.544 |

## Repeat under sustained GPU load

A second run put 12 direct sequences before each timed sequence in a separate submission. On Slow, Packed saved 60.95% vs Direct in all five launches. Its p95 fell from 571.872 to 226.976 µs. The saving repeated at 61.07%. Thin lost 34.45%. Keeping the same number of replacements but changing their distribution from Group to Spread again reversed the result, from a 44.46% win to a 19.47% loss. [Sharing each refresh across four lanes](lanes/) addresses this specific failure. [Removing common motion](../relative-lights/) tests moving emitters.

| Case | loop | direct | hold | tangent | packed |
| --- | ---: | ---: | ---: | ---: | ---: |
| still | 667.232 | 566.176 | 225.632 | 307.968 | 220.736 |
| slow | 668.704 | 564.480 | 447.872 | 307.360 | 220.416 |
| repeat | 666.528 | 566.336 | 447.456 | 307.936 | 220.448 |
| thin | 162.368 | 120.192 | 187.424 | 261.280 | 161.600 |
| limit | 666.176 | 567.936 | 758.208 | 479.296 | 416.800 |
| fast | 670.144 | 566.432 | 754.240 | 715.232 | 689.216 |
| group | 671.680 | 568.000 | 422.240 | 385.632 | 315.456 |
| spread | 666.976 | 568.224 | 642.912 | 728.384 | 678.880 |
| edit | 665.472 | 565.792 | 505.216 | 403.968 | 336.000 |
| mask | 593.728 | 517.088 | 406.336 | 364.448 | 295.040 |
| cut | 671.200 | 567.040 | 437.408 | 354.688 | 278.432 |

The two runs have identical correctness records. There were 531 read-only clock samples during the sustained measurement windows, all in P0. The median graphics clock was 1,341 MHz in 54 of 55 case/launch windows. Memory medians were 3,505 MHz. These are coarse observations, not timestamps per instruction. The measured interval excludes conditioning in both protocols. Use `python steady.py --detail` to replay or `python steady.py --run --save fresh-steady` with `nvidia-smi.exe` and adapter zero matching Vulkan to collect.

[Reader](steady.py) · [Sampling code](../../clocked.py) · [Checks](steady/check.csv) · [Timings](steady/timing.csv) · [Clocks](steady/clocks.csv) · [Statistics](steady/stats.csv)

## What the shader does

The field is the mean of L weighted RGB terms `c / (1 + ‖p−l‖²)` over four groups of planar lights. Weights are in [0,1] with independent red and green and unit blue. A four-bit visibility mask gates whole groups. The current per-sample albedo, normal detail and a moving sharp term are always evaluated at full rate. The output is RGB plus the sharp term itself. This is a synthetic lighting pass with stable sample indices, precomputed visibility and a supplied discontinuity bit. It does not price motion-vector generation, reprojection, rasterization or producing occlusion masks.

Hold stores a grid position and FP32 color in 16 bytes. Tangent adds two FP32 RGB derivatives in aligned vectors for 48 bytes. Packed stores the position and three 32-bit words with 16 bits for each value and two signed 8-bit derivatives per channel. This uses 1 MiB of history against 3 MiB for Tangent. The first frame always builds history. A light edit flagged by the producer, a change in the sample's visibility bits or a discontinuity forces reevaluation. Other samples test displacement from the **last exact evaluation**. A prediction never advances this anchor.

## Error accounting

The [derivative bounds](../../engine/bounded-prediction/) apply per channel because each weight and the final diffuse gain are at most one. Hold accepts up to 3 grid units at scale 1/4,096, bounding real error by 3/4,096. Both first-order methods accept up to 110 units. Set h = 110/4,096. The Hessian norm is at most two, giving a Taylor remainder of at most h². Rounding each value to 16 bits and each derivative component to a multiple of 1/127 gives

```text
packed absolute error ≤ h² + sqrt(2)·h/254 + 1/131070
                      < 0.000879
test budget           = 1/1024
```

This bound covers real arithmetic and ideal quantization. Compiled FP32 is checked separately. All RGB channels on every trial are compared with an independent double sum. Maximum observed absolute errors were below 0.000000249 for direct, 0.000218 for Hold, 0.0000825 for Tangent and 0.000180 for Packed. The moving highlight was bit-identical to Direct for every method. Carrying frame zero forward unchecked would miss by 0.267 on Cut. A separate diagnostic run compares each GPU refresh decision to a CPU replay. Its counters are disabled during timing.

## Which work disappeared?

- Slow moves two grid units per axis per frame. Limit moves 55 per axis. Its second step from an anchor exceeds the threshold, forcing alternate refreshes. Fast moves 128 per axis. With no reuse Packed cost 16.60% extra.
- Group and Spread both replace 8,192 positions after frame zero on every frame. Both reuse 401,408 outputs. Group leaves 12,544 consecutive 32-lane blocks and 3,136 complete 128-thread workgroups entirely on the cheap path. Spread leaves zero of either. Packed went from saving 49.93% to costing 15.55% against the same-run Direct controls. Each comparison held across all five launches. This measures index patterns, not hardware lane utilization.
- Edit replaces one emitter on frames 3 and 6 and invalidates the entire field. Mask hides one group behind a moving boundary. Cut replaces all positions on frame 4. At rest Hold narrowly beat Packed. With only eight lights on Thin the cache overhead outweighed the savings.

Times include all eight dispatches, seven dependencies, field builds, history accesses, branch decisions and final writes. Inputs are GPU-resident. Upload and test readback are excluded. Launch times varied substantially. On Slow the five Direct medians ranged from 703.968 to 869.408 µs. Packed p95 was 291.232 vs 869.696 µs for Direct. The driver reported 32 registers for Direct, Tangent and Packed at 64 lights, with 1,536 stack bytes reported for the cache shaders. Storage sizes and counts do not measure physical bandwidth or spills.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt with `VULKAN_SDK` to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K, GTX 970 driver 582.78, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable. Register counts come from a separate build statistics run. The shaders passed SPIR-V validation and a separate run used synchronization validation.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [Registers](results/stats.csv) · [Temporal shader](temporal.slang) · [Field and packing](lighting.slang) · [Shared host and reference](sequence.hpp)
