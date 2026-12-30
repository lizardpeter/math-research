# Sharing a refresh across four GPU lanes

**The same four invalid samples per 32 threads made ordinary prediction 18.35% slower than direct shading. Giving each invalid sample four lanes made it 40.76% faster than direct.** On the sustained test, eight frames took 337.344 µs against 673.984 for the ordinary packed predictor and 569.472 for Direct. All five launches had this ordering. Two randomized inputs saved 32.67% and 32.71% vs Direct.

This follow-up to [Experiment 67](../) changes who computes a fresh value. It retains the full-rate sharp term, 16-byte packed history per sample and the original displacement and validity tests. The shader uses the [earlier partial-subgroup idea](../../gpu-fallback/) on RGB values and both derivatives, so nine floating-point sums are required per fresh result.

## Sustained GPU µs per eight-frame sequence

| Case | direct | packed | assist |
| --- | ---: | ---: | ---: |
| smooth8 | 121.056 | 161.920 | 162.592 |
| smooth16 | 173.472 | 167.648 | 168.544 |
| smooth24 | 235.872 | 176.896 | 178.304 |
| smooth32 | 315.584 | 186.912 | 188.864 |
| smooth48 | 436.576 | 203.776 | 205.120 |
| smooth64 | 566.176 | 220.544 | 221.536 |
| block | 569.280 | 315.648 | 317.216 |
| one | 566.848 | 674.272 | 338.464 |
| two | 567.680 | 673.856 | 338.368 |
| four | 569.472 | 673.984 | 337.344 |
| eight | 568.320 | 674.944 | 334.272 |
| nine | 570.208 | 673.152 | 676.704 |
| all | 569.056 | 636.640 | 640.960 |
| random | 567.872 | 678.752 | 382.336 |
| repeat | 568.832 | 679.296 | 382.752 |

Six smooth inputs change only the light count and the corresponding specialization. The first tested win for Packed was at 16 lights (3.36%). At eight it cost 33.76% extra. At 24 lights it saved 25.00%. These are tested points, not an exact break-even threshold.

All remaining inputs have 64 lights and identical reference colors, positions and materials. Only the flag marking unreliable correspondence changes. Block resets an eighth of the 128-thread groups each frame after the first. One through Nine reset that many positions per 32, rotating the affected lanes. All resets every sample. Random and Repeat reset each sample with probability 1/8 from different seeds.

## What happens at nine?

The shader ballots the lanes needing a fresh field. With one to eight requests in a 32-lane subgroup it assigns four lanes to each. Each lane evaluates one group of lights. Shuffle additions reconstruct all three color channels and their x and y derivatives. The original requesting lane receives the result and alone writes its output and history. Spare teams repeat a valid request and discard it. No global queue, shared-memory array or extra dispatch is needed. The diagnostic pass checks the subgroup width and lane mapping for every output.

Eight requests saved 41.18%. **At nine, the code switches back to one lane per request** and loses 18.68%. This discontinuity comes from the chosen implementation. It is not a hardware limit on other possible schedules. When every sample refreshes, direct shading wins. With no refresh after startup, the ballot usually adds a small cost compared with Packed.

The diagnostic pass independently validates every decision, including the first mandatory build. For a sample without a reset the largest possible displacement from frame zero is below 20 grid units, well inside 110. Maximum observed RGB error across variants was below 0.000035 against 1/1,024. The sharp component matched the direct output on every trial. The assisted reduction can change summation order. All three 64-light variants report 32 registers. The driver reported 1,536 stack bytes for Packed and zero for Assist and Direct. These values do not establish spill traffic.

## Original GPU µs per sequence

| Case | direct | packed | assist |
| --- | ---: | ---: | ---: |
| smooth8 | 172.704 | 196.224 | 197.664 |
| smooth16 | 206.944 | 175.808 | 177.472 |
| smooth24 | 350.368 | 221.952 | 225.376 |
| smooth32 | 382.912 | 199.072 | 201.504 |
| smooth48 | 536.288 | 221.664 | 223.712 |
| smooth64 | 871.264 | 289.600 | 291.104 |
| block | 868.832 | 435.424 | 436.416 |
| one | 709.696 | 809.600 | 396.448 |
| two | 713.120 | 810.656 | 396.192 |
| four | 709.792 | 812.096 | 394.688 |
| eight | 870.560 | 1000.192 | 479.744 |
| nine | 708.192 | 812.448 | 814.880 |
| all | 708.480 | 775.200 | 780.768 |
| random | 709.216 | 815.872 | 448.768 |
| repeat | 708.832 | 817.152 | 448.960 |

Four saved 44.39% vs Direct under the original protocol. Random and Repeat saved 36.72% and 36.66%. The two protocols agree on the sign of these comparisons. The sustained run uses a separate submission of 12 direct sequences before each measurement. Its 390 clock samples showed P0, with median memory clocks of 3,505 MHz and graphics medians of 1,341 MHz in 70 of 75 case/launch windows. No clock or system settings were changed.

## Reproduction

Run `python bench.py --detail` or `python steady.py --detail`. Both readers accept `--check-only` and `--run --save fresh` in an x64 MSVC prompt with `VULKAN_SDK`. The sustained acquisition requires `nvidia-smi.exe` with adapter 0 matching Vulkan. [Hardware, timing and error budget](../) are shared with the parent study. Both use two warmup rounds, then five shuffled rounds in each of five launches with readback and verification outside timing. The driver and SDK matched the parent. SPIR-V validation and the separate synchronization check passed.

[Host](study.cpp) · [Assisted shader](assist.slang) · [Controls](../temporal.slang) · [Reader](bench.py) · [Sustained reader](steady.py) · [Sampling](../../../clocked.py)

[Original timings](results/timing.csv) · [Checks](results/check.csv) · [Registers](results/stats.csv)

[Sustained timings](steady/timing.csv) · [Checks](steady/check.csv) · [Registers](steady/stats.csv) · [Clocks](steady/clocks.csv)
