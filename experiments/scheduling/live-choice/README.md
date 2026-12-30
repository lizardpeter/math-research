# When the GPU chooses its shading method

**The whole-image selector picked the fastest isolated method in all 64 tested phases. Paying for selection consumed half its potential saving on four new paths.** Using one direct shader on those paths took a combined 6.802 ms. Supplying the choices in advance cost 6.162 ms. Making those choices on the GPU, issuing the actual commands and shading took 6.487 ms, a 4.63% saving over direct. Total time exceeded direct on two of the four paths. Every new path had a slower worst isolated phase than direct.

This test follows the [offline schedule study](../phase-budget/). Here the GPU measures current geometry, chooses pipelines and renders the sequence within the measured interval. The workloads are different. The new measurements cannot validate the earlier assumed switch penalty.

## Eight-frame measurements

The GPU was a GTX 970. Each time is the median sequence duration in μs. The first three columns use one method throughout. Known supplies the measured selector's choices before recording. The next two columns include live GPU selection. The final columns compare both against the fastest of the first three **on that path**.

| Path | Direct | Corners | Lines | Known | Whole image | Regions | Whole saving | Region saving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 1720.512 | **1042.208** | 1415.840 | 1042.336 | 1121.472 | 1184.512 | −7.61% | −13.65% |
| Steps | **1689.600** | 2254.496 | 1969.632 | 1689.216 | 1804.000 | 1905.248 | −6.77% | −12.76% |
| Cycle | 1687.968 | 1856.768 | 1678.592 | 1459.360 | **1536.064** | 1612.480 | 8.49% | 3.94% |
| Wipe | 1702.720 | 1693.408 | 1731.552 | 1525.472 | **1613.824** | 1614.016 | 4.70% | 4.69% |
| Slide | 1703.584 | 1895.616 | 1831.008 | 1703.776 | 1785.472 | **1672.864** | −4.81% | 1.80% |
| Mosaic | **1687.808** | 1952.928 | 1855.712 | 1688.960 | 1770.816 | 1808.640 | −4.92% | −7.16% |
| Burst | 1704.512 | 1442.720 | 1530.080 | 1230.720 | **1310.976** | 1375.104 | 9.13% | 4.69% |
| Dust | 1705.664 | 1799.712 | 2002.944 | 1538.240 | **1619.616** | 1706.304 | 5.04% | −0.04% |

[First four paths](results/controls.csv) · [Four new paths](results/new.csv) · [Audit](results/check.csv) · [Recompute](bench.py)

**The comparison changes the conclusion.** Across the four new paths, direct was the fastest single fixed shader. If the fastest fixed shader is chosen separately for each path in hindsight, it takes 6539.776 μs. Whole-image selection beats that baseline by only 0.81%. Regions take 6562.912 μs and lose by 0.35%. These totals sum four measured sequence medians. No 32-frame run was timed.

**What it costs to choose.** On the four new paths, prepared indirect execution of the whole-image plan took 6225.984 μs. Compared with the known direct dispatches, this adds 2.009 μs per phase. Rebuilding the plan inside the timed interval adds another 8.153 μs per phase. These are differences of measured totals. They include interactions with barriers and the next dispatch. They do not identify a universal cost per pipeline switch.

**A correct choice can still lose.** On slide, direct was fastest in all eight isolated phases and the whole-image policy chose direct throughout. It added 81.888 μs. Precomputed regional choices saved 124.640 μs over direct. Generating and compacting them consumed 93.920 μs of that margin. Regions won all five launch medians, yet the sequence p95 was 1821.248 μs versus 1723.488 μs direct. On mosaic even prepared regions lost.

**Protecting the slowest phase needs a different objective.** On burst, whole-image routing picked corners five times, direct once and lines twice. It beat fixed corners on all five launches, with sequence medians from 1307.648 to 1461.536 μs. The peak isolated phase took 231.072 μs versus 222.240 μs direct. On dust, the switch from corners to direct after four phases beat direct overall, yet raised the peak from 218.272 to 231.296 μs. The 64 successful choices compare to the lowest per-phase medians of three fixed methods. A near tie or a missed region can change this result. The selector has no speed guarantee.

## Pick from current geometry

The [directional study](../../rendering/directional-reuse/) provides the three candidates. Each reads the same 1024×512 surface, shades eight colored lights and computes the moving highlight per pixel. The two sharing shaders retain the $3\times10^{-5}$ geometric bound and fall back to direct evaluation whenever a pixel fails. The selector can be wrong about speed without relaxing either error test.

A 32×4 strip is one workgroup in each sharing method. The [probe](choose.slang) reads all 128 heights of a sampled strip. It runs both geometric decisions and the direction heuristic. It sets a bit for each group of 32 adjacent thread indices containing **any** fallback. There are three potential fallback groups for corners and two for lines. For $n$ sampled strips, let $C$ and $L$ count these groups. Choose the smallest score

$$
D=270n,\quad B=162n+68C,\quad A=220n+75L.
$$

Ties favor direct over either alternative, then corners. These coefficients approximate earlier isolated costs on this device. At full fallback, the last two scores per strip rise to 366 and 370. They were frozen before the new path measurements. These numbers are a heuristic for ranking, never a reported duration or deadline.

**Whole image.** Divide the image into 64 regions of 128×64 pixels. Hash the phase and region to choose one of its 64 strips. Use the 64 votes to choose one method. This reads 8,192 positions, or 1.5625% of the surface. The GPU writes three indirect commands, with zero depth for inactive methods.

**Regions.** Sample four strips per region, stepping by 17 modulo 64 from the same starting strip. Read 32,768 positions, or 6.25% of the surface. Score each region separately. Compact its ID into one of three lists with workgroup atomics. The three indirect commands map each list to its disjoint set of regions, writing directly to the original pixel coordinates. Both approaches include a probe dispatch, a reduction dispatch and barriers for compute and indirect-command consumers.

## Inputs and controls

All eight inputs and output ranges for a sequence are resident at the start. The [host](live.cpp) binds a separate descriptor view per phase. It submits the eight dispatch sequences together, separated by compute barriers, inside **one pair of timestamps**. Individual phases are also timed separately. Summing those isolated measurements would give a different benchmark.

| CSV column | Work inside the timed interval |
| --- | --- |
| `direct` | Unrolled full-rate shader, one dispatch per phase |
| `corners` | Tightened four-corner bounds and fallback, one dispatch |
| `lines` | Per-tile axis selection, two endpoints per line and fallback, one dispatch |
| `known` | Whole-image choice supplied in advance, a direct dispatch of the chosen pipeline |
| `ready` | Same choice via three prepared indirect commands with synchronization |
| `readyR` | Prepared region commands and lists with indirect execution |
| `choose` | Complete GPU whole-image selection, command generation and shading |
| `regions` | Complete GPU regional selection, compaction, command generation and shading |

The three prepared controls use a separate decision pass outside timing. The `known` control additionally uses a CPU readback before recording. Both live variants regenerate their decisions inside the timed interval. They use no scene labels, future samples, CPU choice or query readback inside the decision process. The phase number drives the moving lobe and deterministic sample pattern. All variants exclude common input generation and upload, CPU command recording, pipeline creation, presentation and validation readback.

The 32 MiB of surfaces and 64 MiB of results span eight frames. Votes and command lists address 1 KiB and 2 KiB per phase respectively. These are logical ranges. The [shared Vulkan harness](../../hardware/shadow-reuse/device.hpp) uses larger backing allocations and a mapped transfer buffer. Each final image occupies 8 MiB. The method incurs no extra image-sized scatter pass.

**Controls and new paths.** Smooth and steps isolate uniform conditions. Cycle switches among eight earlier surfaces in a fixed order. Wipe advances an area of steps across the smooth surface. Four additional paths combine previously studied ingredients. Slide translates thirds of smooth, rippled and crossed-wave surfaces. Mosaic uses moving 161×115 patches of the same three, misaligned with the routing regions. Burst interrupts a smooth sequence with one crossed-wave phase followed by rings. Dust places random height spikes at increasing probabilities from 1/1024 to 1/8. These are held-out synthetic sequences on one GPU.

## Correctness and reproduction

The [CPU model](live.cpp) independently enumerates the same sampled strips, marks fallback groups using floating-point geometric moments and checks every choice, command extent and region assignment. Fixed shaders are compared to the double-precision analytic light calculation and checked for a consistent highlight. Every pixel of the five other paths must exactly match the corresponding fixed shader, including the decision bit. Validation fills output memory with invalid values first. A missing write fails the test. The [audit](results/check.csv) covers all 64 phases and 4,096 regional decisions.

Use `python bench.py --detail` to inspect the archive. In a Windows x64 developer prompt with `VULKAN_SDK` set, use `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the adjacent rendering and hardware experiments intact. See the [GPU setup](../../rendering/curved-reuse/#reproduce).

The GTX 970 used driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 `-O3 -profile sm_6_6` and MSVC 14.44 `/O2 /arch:AVX2 /openmp`. Ten shader modules passed SPIR-V validation. A separate run with synchronization validation passed. Five launches shuffle path order, scope order and method order. Each scope has two warm-ups and seven timed rounds. Times are medians of launch medians, with nearest-rank p95 across the 35 total samples. No cache, DRAM, occupancy or stall counters were collected. Probes use workgroups of 128, reductions 64 and shading 128. Subgroup size on this device was 32.

The [driver](results/stats.csv) reported 48 registers per shading shader, 29 per probe and 14 per reduction. The 20,160 trials include eight-frame sequences and isolated phases. For a sequence the CSV phase value is 8. Values 0 through 7 are the isolated phases. Across the 268,435,456 validation outputs, the peak RGB error against the analytic CPU reference was 0.000017596 and the peak diffuse error was 0.000013391. All routed values matched the selected fixed output bit for bit.

**Next experiment.** Challenge the selector with near-tie workloads and narrow features between probes. Compare its sampling cost with a single dispatch that uses the same geometric tests. Check how often a small number of bad predictions dominates a frame deadline.
