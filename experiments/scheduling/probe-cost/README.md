# Can changing where a shader looks pay for the decision?

**Moving the probes fixed a costly sampling failure. Paying for the decision still made the GPU slower than direct shading.** On a surface designed to fool the original pattern, the fixed probes took 1,400.672 μs for eight frames. A different start in each region cut that to 1,015.040 μs. Simply shading every pixel took 923.424 μs. The seeded version chose direct every time on that surface and still cost 9.92% extra.

The more useful optimization came from the cost model itself. At a 10 μs minimum saving, one of the three methods could never win. **Removing that option from the probe, reduction and command list saved a median 2.004 μs per frame**, with identical choices and pixel values on all tested inputs. Changing the threshold alone left the work in place.

[Probe and decision shader](decision.slang) · [Shared strip tests](../live-choice/probe.slang) · [Host and paths](cost.cpp) · [Calibration](calibrate.py) · [Reader and runner](bench.py) · [Validation](results/check.csv)

## Identical surfaces, different probes

A 1024×512 image has 64 regions with 64 strips of 32×4 pixels each. Each policy inspects one strip per region. The aligned fixtures place one or four easy strips at the original probe locations amid crossed waves. The shifted controls move those easy strips seven positions forward. The [earlier alignment test](../live-choice/STRESS.md) changed surface placement. Here every policy sees the identical surface on each row. Only the selection algorithm changes. The surface generator never receives the launch seed.

All table entries are measured μs for eight consecutive frames on a GTX 970. Lower is better. Direct shades each pixel. Fixed and seeded refer to the starting strip used by a live selector. The margin columns require at least 10 μs of modeled savings over direct, with ties going to direct. Pair makes the seeded margin choices with a smaller implementation.

| [Alignment case](results/alignment.csv) | Direct | Fixed | Seeded | Fixed + margin | Seeded + margin | Pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One easy strip, aligned | 923.424 | 1,400.672 | 1,015.040 | 1,409.760 | 1,014.176 | 996.896 |
| One easy strip, shifted | 921.728 | 1,006.560 | 1,006.464 | 1,006.144 | 1,006.592 | 990.560 |
| Four easy strips, aligned | 929.664 | 1,389.504 | 1,013.664 | 1,391.360 | 1,013.568 | 997.792 |
| Four easy strips, shifted | 923.872 | 1,012.320 | 1,008.448 | 1,011.008 | 1,011.104 | 992.320 |

On the aligned rows seeded probing beat fixed probing by 27.53% and 27.05%, winning all five paired launches on each. On the first row the slowest isolated phase fell from 187.040 to 132.288 μs. Direct peaked at 120.736 μs. The pooled sequence p95 fell from 1,565.568 to 1,022.560 μs, with direct at 931.200 μs. The margin alone made the same wrong choices. Even a conservative threshold accepts a falsely high predicted saving.

Each new start hashes the region, phase and a nonzero seed down to six bits. Five seeds, one per launch, changed an average of 63.125 starts out of 64. This is a deterministic pseudorandom test. The same seeds repeat over paths and within a launch. The examples are constructed to expose alignment, and cannot estimate how often it occurs in a game.

## The price of knowing which shader to use

The candidates are [the improved full-rate formula, unrolled four corners and unrolled directional lines](../../rendering/repriced-shading/). Known uses the seeded decision without the margin, supplied to the recorder in advance. Its timing excludes choosing the method. The live versions include the probe, reduction, command writes, barriers, indirect dispatches and shading. Each path starts from resident surfaces. Both adaptive shaders still verify the geometry of every reused pixel and evaluate the full expression when needed.

| Sum of four sequence medians, μs | Direct | Best fixed shader per path | Known | Fixed | Seeded | Seeded + margin | Pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Smooth, ripples, crossed waves, alternating](results/baseline.csv) | 3,699.712 | 3,471.840 | 3,399.712 | 3,741.632 | 3,740.672 | 3,808.096 | 3,753.376 |
| [Earlier mixed paths](results/previous.csv) | 3,701.568 | 3,701.568 | 3,713.376 | 4,043.072 | 4,052.352 | 4,044.960 | 3,976.576 |
| [Alignment paths](results/alignment.csv) | 3,698.688 | 3,698.688 | 3,699.072 | 4,809.056 | 4,043.616 | 4,045.440 | 3,977.568 |
| [New near-threshold paths](results/new.csv) | 3,699.584 | 3,630.432 | 3,561.600 | 3,899.296 | 3,901.536 | 3,956.832 | 3,890.464 |

These sums describe separate recordings. No 32-frame aggregate was timed. Best fixed per path is a hindsight comparison of the three measured uniform implementations. The current median of the 80 paired differences between seeded and known sequence launch medians, divided by eight, is 10.582 μs per frame. It includes indirect dispatch and synchronization overhead.

- **Perfect choices can lose.** On the first four paths the seeded selector picked the fastest isolated method in every phase and seed. Known saved 8.11% relative to direct. Live selection cost 1.11% extra. Smooth alone favored live selection over direct by 7.78%, though always using corners was faster still at 772.128 μs.
- **The margin has a cost.** On ripples, directional lines finished in 853.056 μs against 922.016 μs for direct. Seeded chose lines and took 936.544 μs. The margin suppressed that choice after paying to probe and cost 1,004.992 μs. A threshold can prevent switching but cannot refund a dispatch already made.
- **A small win had a slower peak.** With the input alternating between smooth and crossed waves, pair beat direct on five launches by a median comparison of 921.664 versus 923.712 μs, a 0.22% difference. The slowest phase increased from 120.832 to 129.920 μs. Pooled sequence p95 was 938.592 μs for pair and 939.392 μs for direct.
- **Randomizing also introduced new misses.** The new paths scatter rare height spikes, mix random strips, slide a coherent boundary or pulse its width. Against the best isolated per-phase medians, fixed missed 10 of 160 phase and launch combinations, seeded 16 and seeded with margin 41. The corresponding mean penalties from replaying the chosen isolated medians were 0.084, 0.297 and 0.995 μs per frame. This replay omits selection. In the aligned and shifted group, the same replay fell from 80 misses and 26.082 μs to zero with seeded probes. Isolated near ties are sensitive to timing noise.

## Removing an impossible choice

[Calibration](calibrate.py) uses only [earlier shader measurements](../../rendering/repriced-shading/results/) and [earlier selector costs](../live-choice/results/). Fit isolated time against the mean number of failing 32-lane groups per strip using 80 surface and phase pairs. A strip has three potentially failing corner groups and two line groups. The trained scores in μs for $n=64$ probes and total group counts $c,l$ are

$$
D=157,\qquad C=139.5+29.9c/n,\qquad L=150.9+33.9l/n.
$$

These are empirical predictions in the earlier run's timing range. The earlier median live-minus-known cost was 10.136 μs per frame, rounded to 10. The current direct time is closer to 115 μs per frame within a sequence. We kept the prior coefficients frozen. Sequence throughput, run conditions and isolated timing can differ. The absolute predictions should be recalibrated for deployment.

For every nonnegative $l$, $L+10\ge160.9>D$. With the margin enabled, lines cannot win under this rule. The remaining condition $C+10<D$ reduces to $c\le16$ for 64 probes. The pair variant skips the line tests, removes their command and eliminates one barrier between indirect commands. It keeps exactly the same corner threshold. It beat the three-way seeded margin version in **all 80 paired path and launch comparisons**. We measured these changes together.

The [pipeline statistics](results/stats.csv) report 30 registers and 3,200 binary bytes for the regular probe versus 27 and 2,304 for pair. Both use 1,032 bytes of shared memory. The two reductions use 14 registers each. The direct, corner and line shaders report 40, 48 and 48 registers. We have no occupancy, cache hit, memory throughput or stall measurements to isolate a cause.

## Verification and reproduction

Run `python bench.py --detail` to validate the archive and display the sequences, seed decisions, paired wins, launch ranges, peaks and tails. Keep the neighboring experiments for the calibration and shader sources. On a Windows x64 MSVC developer prompt with `VULKAN_SDK` available, use `python bench.py --check-only` or `python bench.py --run --save fresh`. [Build flags](build.py) target Vulkan with Slang 2026.23.1, SDK 1.4.370.0, MSVC 19.44 and driver 582.78 on the recorded GPU.

The shared strip tests were extracted from the earlier selector. All ten earlier global and regional shader binaries compiled to byte-identical SPIR-V before and after extraction. All seven current modules passed SPIR-V validation. The separate check ran with Vulkan synchronization validation. CPU code reconstructed both counts, the selected shader and every command dimension. Each routed output had to match the corresponding fixed shader bit for bit over the full image. Fixed probe locations were checked once per phase, seeded ones on all five seeds. The fixed shaders also passed per-pixel geometric decisions and independent CPU lighting checks. Peak RGB error was below 0.00001763, diffuse error below 0.00001302 and direct diffuse error below 0.000000075. These tests cover generated surfaces, without engine integration or frame-level rendering.

Five launches vary order and seed. There are two warm-ups and seven shuffled timing rounds for each path and scope, with isolated phases 0 through 7 and a separately timed full sequence labeled 8. Report medians of the five launch medians. Peak means the largest isolated phase median. Pooled p95 is nearest rank over 35 observations per sequence. The 45,360 measured GPU intervals exclude host recording, shader compilation, upload, readback, validation and presentation.

**Next test.** Keep the selected method for several frames, continue testing every pixel's geometric condition and charge for reading the cached decision. Vary motion speed, force abrupt switches and count both the saved probes and the cost of acting on stale predictions. Compare with a producer-supplied hint if one becomes available.
