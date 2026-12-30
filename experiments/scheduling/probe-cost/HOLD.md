# How long can the GPU keep a shader decision?

**Moving a sudden change by one frame reversed the result.** Reusing the choice for four frames beat direct shading by 5.48% when the change happened exactly at the next probe. Delaying the change one frame made the same policy lose 8.84%. The slowest isolated phase then took 180.256 μs, up from 123.040 μs for direct. The picture remained correct because the selected shader still checked every proposed interpolation on the current surface.

[Why the two-way selector exists](README.md) · [Shared Vulkan host](cost.cpp) · [Reader](hold.py) · [Decision checks](hold/check.csv) · [Pipeline statistics](hold/stats.csv)

## What changes between frames?

The selector writes indirect dispatch dimensions once at the start of each block. Later frames use the same offsets in the command buffer with **their own current surface, output and lighting phase**. Neither color nor the geometric decision can carry over to another frame. A stale choice can put a fast shader on an unsuitable surface. It cannot authorize reusing an incorrect pixel.

The two-way policy, `pair`, chooses direct or four-corner shading. A suffix gives the refresh period, with no suffix meaning every frame. The three-way policy, `jitter`, can also use directional interpolation and has no margin. Both use the [earlier calibrated scores](README.md#removing-an-impossible-choice). All numbers below are measured μs per eight frames on the same GTX 970, including indirect dispatch and cache hits. Each row begins without a valid selection.

| [Transition](hold/step.csv) | Direct | Pair every frame | Pair every 2 | Pair every 4 | Pair every 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Alternate every two frames | 942.720 | 935.872 | **906.464** | 1,091.008 | 1,083.456 |
| Three smooth, five crossed | **941.440** | 956.096 | 976.864 | 962.080 | 1,155.136 |
| Four smooth, four crossed | 932.544 | 925.632 | 896.096 | **881.440** | 1,076.672 |
| Five smooth, three crossed | 923.136 | **898.176** | 920.704 | 1,004.704 | 996.224 |

Direct was the fastest fixed shader in all four cases. For four smooth frames the four-frame policy won all five launches against both direct and fresh selection. Its sequence p95 was 891.616 μs versus 944.032 μs direct. It still raised the worst isolated phase from 123.328 to 132.576 μs, the cost of deciding to use direct on the first crossed frame.

**Why the one-frame shift mattered.** With four smooth frames the two probes see smooth then crossed waves. All eight decisions agree with fresh selection. With five smooth frames both probes see smooth. The last three frames use corners on crossed waves. Those isolated phases cost 178.464, 178.400 and 180.256 μs, against 130.560, 130.624 and 131.968 μs with fresh selection. Sequence p95 rose to 1,026.208 μs versus 940.192 μs direct. The four-frame policy lost all five launches. A period of two limited the damage to one stale frame, yet still produced a 178.496 μs peak.

## What if the surface changes differently?

| Fixture | Best fixed | Fixed μs | Fresh three-way | Every 4, three-way | Fresh pair | Every 4, pair |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Smooth](hold/controls.csv) | Corners | 772.352 | 862.336 | 806.624 | 845.952 | 796.096 |
| Ripples | Lines | 862.912 | 943.296 | 894.080 | 999.776 | 955.392 |
| Crossed waves | Direct | 940.832 | 1,027.040 | 978.720 | 1,011.488 | 965.312 |
| Alternating every frame | Direct | 924.224 | 937.184 | 1,083.584 | 921.888 | 1,072.128 |
| [Smooth to ripples](hold/mixed.csv) | Lines | 860.768 | 905.696 | **856.256** | 923.904 | 880.704 |
| Smooth, ripples, crossed | Direct | 930.656 | 938.112 | 1,021.024 | 944.896 | 934.144 |
| Increasing spikes | Corners | 925.664 | 993.344 | 957.856 | 983.136 | 932.992 |
| Pulsing boundary | Direct | 930.560 | 969.088 | 984.512 | 957.440 | 970.688 |

On a consistently smooth surface, probing only at startup cut pair from 845.952 to 788.672 μs. Always running corners still won. On a smooth-to-ripples switch after four frames, the three-way version used lines in the second half. It beat fixed lines by 0.52% across the medians, winning all five launches. Its peak was worse, 126.624 versus 117.344 μs. On the alternating control, fresh pair beat direct by just 0.25% and won only three of five launches. Holding for two frames always sampled the smooth side, losing 17.62% to direct.

The new three-stage case uses three smooth frames, three rippled frames and two crossed frames. The spike and pulsing paths replay the previous inputs. No fixed refresh period won on all these paths. The period and starting phase interact even if the magnitude of each change is identical.

## Checks and scope

Use `python hold.py --detail` to check the archive and reconstruct all route strings, differences from fresh decisions, median timings, p95 and peaks. Use `python hold.py --check-only` or `python hold.py --run --save fresh` with [the same environment](README.md#verification-and-reproduction). The build enables `HOLD=1` and uses the same seven validated shaders. A separate Vulkan synchronization validation run checked every schedule.

Each of the eight methods with live selection ran on all five seeds. The CPU reconstructed the source phase, votes and indirect dimensions. The full output of every phase had to be bit-identical to its selected fixed shader, with all three fixed shaders checked independently against the CPU lighting reference and geometry rules. Across 96 surfaces the largest absolute RGB error was under 0.00001763. Overlapping controls also matched the previous archive's counts. The `known` control supplies fresh three-way choices before recording, excludes the cost of selection and is only a diagnostic.

The 45,360 timestamp intervals use five launches with two warm-ups and seven recorded rounds for each of 12 methods and nine scopes per path. Scope 8 times a complete sequence. To isolate a hit on a cached decision, a separate untimed submission runs the actual earlier anchor phase first. That preparation never precedes a full sequence as a dependency. Medians are over launch medians, peaks are the maximum of the eight isolated phase medians and sequence p95 is nearest rank across 35 observations. Shader compilation, uploads, readback, host recording and presentation are excluded. These are pass timings for resident inputs. There are no hardware cache hit measurements.

**Next test.** Compare scheduled refreshes with a small signal from the shading pass itself. Measure whether counting failed interpolation groups can trigger the next probe cheaply enough. That signal arrives after the first changed frame and is unavailable on a direct frame without extra work. Keep both failure modes in the test.
