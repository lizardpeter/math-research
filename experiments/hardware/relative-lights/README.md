# Lighting in a moving coordinate system

**Common motion can be removed exactly for this field.** In the sustained run a translating scene took 257.440 µs with the whole field cached in light-relative coordinates, against 563.936 µs with unrolled direct evaluation. A different seed and reversed direction saved 54.59%. Comparing positions in world coordinates instead cost 29.93% extra on Ride.

[Follow-up on light order and a single partial sum](prefix/) · [Temporal predictor and error proof](../temporal-field/)

## Sustained run

Median GPU µs for eight 256×256 frames. All inputs and light groups are already on the GPU. Each cached method includes eight extra dispatches to check the light records and eight additional dependencies. A separate submission of 12 direct sequences before each timed sequence kept the device active. The comparison charges the same operations as the original run below.

| Case | loop | direct | world | local | predict | parts | hybrid | quarter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| still | 668.992 | 565.184 | 254.752 | 254.720 | 250.528 | 384.320 | 393.696 | 382.240 |
| ride | 668.384 | 563.936 | 732.704 | 257.440 | 251.488 | 385.536 | 394.400 | 382.784 |
| reverse | 667.104 | 565.120 | 730.240 | 256.608 | 251.712 | 386.208 | 395.392 | 382.944 |
| drift | 666.592 | 565.088 | 729.024 | 773.696 | 251.456 | 867.840 | 394.688 | 885.600 |
| one | 666.432 | 564.896 | 731.968 | 730.208 | 693.056 | 473.248 | 477.184 | 470.112 |
| pulse | 665.920 | 565.984 | 730.176 | 732.256 | 693.536 | 472.256 | 477.184 | 471.104 |
| outside | 666.048 | 564.960 | 726.528 | 729.120 | 693.536 | 526.368 | 519.104 | 525.216 |
| split | 666.976 | 565.600 | 728.416 | 733.280 | 692.736 | 637.152 | 651.328 | 641.952 |
| coupled | 666.656 | 564.384 | 729.376 | 736.160 | 693.344 | 869.568 | 519.872 | 885.952 |
| spin | 668.128 | 565.728 | 732.768 | 732.320 | 693.632 | 714.592 | 744.224 | 381.472 |
| mask | 590.912 | 516.320 | 622.048 | 289.632 | 327.328 | 388.160 | 397.248 | 385.664 |
| cut | 668.064 | 564.800 | 732.064 | 323.840 | 313.376 | 434.272 | 444.576 | 425.184 |
| chaos | 665.216 | 563.072 | 727.264 | 730.112 | 692.064 | 711.328 | 742.176 | 684.064 |

## Original run

The original launches varied enough to reverse some conclusions. All data are retained. Compare within a row and protocol.

| Case | loop | direct | world | local | predict | parts | hybrid | quarter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| still | 1189.312 | 1021.088 | 793.344 | 801.344 | 786.144 | 1428.416 | 1441.568 | 1424.384 |
| ride | 1030.784 | 865.024 | 1070.912 | 334.400 | 335.648 | 493.472 | 509.792 | 490.880 |
| reverse | 1206.016 | 1030.912 | 1469.120 | 798.848 | 797.280 | 1427.456 | 1445.792 | 1434.624 |
| drift | 1032.992 | 867.072 | 1075.136 | 1126.944 | 336.320 | 1223.072 | 510.272 | 1241.600 |
| one | 833.472 | 705.696 | 871.936 | 872.544 | 841.408 | 530.016 | 539.072 | 526.848 |
| pulse | 1193.056 | 1017.376 | 1455.808 | 1458.976 | 1271.456 | 1526.624 | 1537.792 | 1532.480 |
| outside | 1024.576 | 863.072 | 1071.552 | 1073.280 | 1039.360 | 704.128 | 696.032 | 702.976 |
| split | 833.376 | 708.704 | 873.504 | 875.232 | 840.544 | 725.536 | 738.272 | 728.384 |
| coupled | 1032.704 | 868.608 | 1074.240 | 1082.496 | 1041.600 | 1225.024 | 696.064 | 1245.664 |
| spin | 1034.368 | 865.984 | 1068.288 | 1078.400 | 1041.632 | 1051.072 | 1112.960 | 490.816 |
| mask | 1079.456 | 932.832 | 1250.816 | 819.200 | 868.704 | 1441.024 | 1465.248 | 1448.992 |
| cut | 1029.344 | 863.936 | 1070.880 | 437.376 | 435.712 | 575.904 | 596.992 | 567.104 |
| chaos | 835.840 | 709.792 | 867.776 | 873.024 | 839.488 | 848.256 | 899.520 | 817.280 |

In the original Ride trials, Local won all five launches but savings ranged from 23.61% to 61.35%. On Pulse, Parts lost 50.06% by median and won only two launches. The same method on the same data saved 16.56% in the sustained run, winning all five. Pulse is a qualified result. No clock readings were collected in the original run, so the cause of its variation remains uncertain. In the sustained run, 1,091 clock observations showed P0, memory medians of 3,505 MHz and graphics medians of 1,341 MHz in 64 of 65 scene/launch windows. No settings were changed.

## Why relative motion works

For a lamp position l, a point p and a common translation b, `(p+b)−(l+b) = p−l`. Choose one lamp as pivot a. Then `p−l = (p−a)−(l−a)`. When every offset l−a, emitter weight, visibility bit and point offset p−a is unchanged, the smooth field is unchanged. For a quarter-turn R, `‖R(p−l)‖² = ‖p−l‖²` as well.

In every cached run, one 64-thread workgroup compares the current 64 lamp records to the preceding records. It checks each color and offset directly, reducing flags in shared memory. The shading kernel checks each sample's relative coordinates, surface reset bit and visibility. Current albedo, normals and the sharp term remain full rate. This test assumes known grouping into four fixed sets of 16, stable correspondence and supplied per-group visibility. It does not solve tracking, arbitrary rotations, changing BRDFs or finding groups in a scene.

| Method | State per sample | Reuse rule |
| --- | ---: | --- |
| Loop, Direct | 0 B | Recompute all visible groups. Direct unrolls each group. |
| World | 16 B | Require unchanged world point, lights, colors and visibility. |
| Local | 16 B | Allow one common translation and require exact relative point equality. |
| Predict | 16 B | Same coordinates with packed first-order reuse inside 110 grid units of the last evaluated anchor. |
| Parts | 64 B | Four independent translation checks and four FP32 color caches. |
| Hybrid | 64 B | Four independent packed tangent predictions. |
| Quarter | 64 B | Four exact checks in a canonical orientation chosen from the first two lamps per group. |

Quarter uses signed axis permutations to put the second lamp direction in the same quadrant. All lamp offsets must still agree. Spin uses a 1/256 grid to keep the squared dot products exactly representable on the tested domain. The CPU independently enumerates the four possible rotations. On Spin the exact quarter-turn path saved 32.57% under sustained load, with p95 falling from 579.776 to 392.128 µs. In the original run it won four launches with a p95 regression.

## Where to draw the boundary

- One perturbs the position of one emitter. Pulse changes a color. Parts refreshed one group per frame after startup, saving 16.22% and 16.56% on the sustained run. On Outside a stationary external group cut savings to 6.83%. On Split half the lights and half the samples move each way. Parts needed two groups per sample and lost 12.65% in all five launches.
- Drift adds a small displacement relative to the common motion. Local lost 36.92% and Predict saved 55.50%. Coupled also introduces the stationary external group. Hybrid saved 7.89% in sustained testing but had two substantial losses in the original five launches.
- Mask moves a visibility boundary and Cut replaces the surface on frame four. Local saved 43.90% and 42.66% respectively under sustained load. Independent random changes in Chaos defeated every cache. Even identical filter arithmetic can be cheaper to recompute than to track.

All cache methods except Predict and Hybrid had to match the Direct FP32 image **bit for bit** every trial. Direct and Loop also passed the independent double check. Predict and Hybrid apply the [same error budget](../temporal-field/) to a translated field or to the mean of four independently bounded fields. Their largest observed RGB errors were below 0.00003434 and 0.00002134. The sharp term matched exactly for all methods. The original and sustained checks agree. In diagnostics the CPU replays every decision. Refresh counts include replacing a hidden group's record with zero. The four caches take 4 MiB versus 1 MiB for a single record per point. The driver reported 32 registers for Direct and all cache variants. These timings cannot establish a cache hit rate.

## Additional reproduction

Use `python steady.py --detail` to replay sustained data. `python steady.py --run --save fresh-steady` requires `nvidia-smi.exe` and adapter 0 matching the Vulkan device. The [shared clock reader](../../clocked.py) samples approximately every 25 ms during each launch and summarizes observations between the first and last timed trial completion records per scene. These include the intervals between trials. They are not individual shader clock measurements.

[Sustained checks](steady/check.csv) · [Timings](steady/timing.csv) · [Clocks](steady/clocks.csv) · [Statistics](steady/stats.csv) · [Reader](steady.py)

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt with `VULKAN_SDK` to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K, GTX 970 driver 582.78, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable. Register counts come from a separate build statistics run. The shaders passed SPIR-V validation and a separate run used synchronization validation.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [Registers](results/stats.csv) · [Motion and caches](relative.slang) · [Fixture and motion oracle](relative.hpp) · [Shared sequence](../temporal-field/sequence.hpp)
