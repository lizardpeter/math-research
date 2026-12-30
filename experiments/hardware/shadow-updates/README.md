# When does a changing shadow map make reuse too expensive?

**On this GTX 970, changing half the tiles still left a 9–13% saving on sloped depth.** Updating the depth, its summary and the query in one dispatch saved 13.08% for contiguous edits and 9.49% for scattered edits. Both methods had to maintain a full current depth map. Rebuilding every summary on every step lost. Where every query was ambiguous, the best direct method won even at zero changes.

**The crossover was close to 80% on the particular slopes tested.** A finer sweep found the first median loss at 80% for scattered edits and 85% for moving bands when charging initialization. The margin near that point is thin. In one 50% scattered case the median improved while p95 got slightly worse. These are workload-specific observations, so leave margin and monitor tail latency.

[GPU passes](update.slang) · [Changing fixtures](stream.hpp) · [Timing harness](frames.cpp) · [Runner](bench.py) · [Selected query shader from Experiment 13](../layout-search/search.slang)

## Pay for the whole sequence

Microseconds for eight batches of 131,072 queries. The first batch constructs the full current map and any summaries. The next seven batches use the given change rate. Every receiver is evaluated again. The same GPU-resident base surface, receiver stream, state flags and output requirements apply to every method.

| Edits | Changed | Fused direct | Full rebuild | Separate partial rebuild | Update map and bounds together | Fuse update, proof and query | Saving vs fused direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bands | 0% | 1924.93 | 2774.75 | 1184.19 | 1020.32 | 980.86 | 49.04% |
| Bands | 1% | 1949.76 | 2829.38 | 1253.31 | 1059.23 | 1005.38 | 48.44% |
| Bands | 5% | 2041.34 | 2960.06 | 1425.82 | 1219.36 | 1103.84 | 45.93% |
| Bands | 25% | 2456.19 | 3565.79 | 2332.74 | 1945.63 | 1762.08 | 28.26% |
| Bands | 50% | 2964.90 | 4320.64 | 3544.06 | 2897.95 | 2577.12 | 13.08% |
| Bands | 100% | 3945.15 | 5810.85 | 5860.22 | 4715.74 | 4196.48 | −6.37% |
| Scattered | 0% | 1925.57 | 2776.90 | 1183.30 | 1018.30 | 980.22 | 49.09% |
| Scattered | 1% | 2039.52 | 2947.26 | 1431.58 | 1226.37 | 1153.98 | 43.42% |
| Scattered | 5% | 2375.71 | 3316.83 | 1984.77 | 1689.95 | 1652.90 | 30.43% |
| Scattered | 25% | 2951.97 | 3955.07 | 2895.42 | 2517.89 | 2418.02 | 18.09% |
| Scattered | 50% | 3215.71 | 4435.71 | 3730.05 | 3098.24 | 2910.59 | 9.49% |
| Scattered | 100% | 3949.06 | 5813.06 | 5856.42 | 4722.69 | 4195.04 | −6.23% |

The two fused passes both write changed depths and produce a count directly from the new values. On unchanged tiles `fuseDirect` reads every tap. `fuseProof` first checks the existing plane summary. It can skip the reads on a proven tile. On changed tiles `fuseProof` also produces a replacement summary from the same values. This avoids an extra dispatch and reread. The separate `direct` control, also in the logs, updates the map and then runs the direct query shader. The fused direct control had the lower median throughout the main sweep.

**Distribution matters twice.** At 5% change, each transition affected 6,554 tiles. Those touched an average 206.6 groups of 32 consecutive tile IDs in bands, or 3,313.7 when scattered, out of 4,096 groups. These counts come from the CPU input masks. The fully fused proof took 1,103.84 versus 1,652.90 μs. The experiment varies update locality while holding the number of ambiguous queries at 16,384 per batch.

**The strongest option depends on the window.** Excluding initialization, the two-dispatch `updateBoth` method took 429.12 μs across seven static scattered batches versus 463.36 μs for `fuseProof`. With 5% scattered updates the two times were 1,097.12 and 1,134.27 μs. With 25% they were 1,922.14 and 1,901.15 μs. The larger fused shader used 47 reported registers, versus 32 for `updateBoth` and 30 for its separate query. Register counts alone cannot identify the reason for the reversal.

## Find the high-change boundary

The second run retained just the two fused passes. Each cell is the percentage of total time saved by using the proof. Negative means direct won. The first two columns include initialization. The last two cover only seven updates following a separately submitted initial batch.

| Changed | Bands, full sequence | Scattered, full sequence | Bands, already initialized | Scattered, already initialized |
| ---: | ---: | ---: | ---: | ---: |
| 50% | 13.04 | 9.66 | 16.70 | 12.35 |
| 65% | 6.11 | 4.13 | 8.17 | 5.78 |
| 75% | 1.59 | 1.01 | 2.95 | 2.00 |
| 80% | 0.55 | −0.42 | 1.52 | 0.35 |
| 85% | −1.66 | −1.60 | −0.79 | −1.08 |
| 100% | −6.37 | −6.34 | −6.30 | −6.29 |

All five paired launch medians agreed on the direction at each tested point of this sweep. The gaps near 80% are small relative to individual timing spikes. In the main scattered 50% case the proof launch medians ranged from 2,907.232 to 2,914.016 μs. Its pooled p95 was 3,239.680 versus 3,235.104 μs for fused direct. In the finer sweep, already-initialized scattered 80% gave a 0.35% median win but a worse p95 of 3,479.46 versus 3,346.37 μs.

**Losing case.** Rough depth forces full filtering on every unchanged tile. In the main run, none of the four summary methods beat fused direct on rough depth at any tested rate or distribution, with or without initialization. At 25% scattered edits including initialization, fused proof took 3,111.90 μs versus 2,952.54 μs direct.

[Main trial times in μs](results/timings.csv) · [Fine sweep in μs](results/limits.csv) · [Driver statistics](results/stats.csv)

## Conditions and correctness

The synthetic producer has one immutable 32 MiB base surface. Depth is laid out as [eight consecutive taps per row](../layout-search/), starting at the buffer base. The current 32 MiB surface is required as an output for potential consumers. Each tile switches between the base and an occluding surface with depths reduced by $24+(x\bmod 2)+(y\bmod 2)$ in integer units. The receiver intercept changes by up to two units around its base each batch. One eighth of tiles in the ramp fixture straddle the test plane regardless of state. All rough tiles do.

A half-domain window advances by the nearest integer to half the requested number of changes. Equal numbers of tiles enter and leave. In the scattered case a fixed permutation maps that moving window to tile IDs. There is no ready-made list of changed indices. GPU threads compare previous and current flags for every tile, including at 0%. A flag occupies one 32-bit word per tile per batch. Each receiver uses 12 bytes and each result uses four. Each plane summary uses 16 bytes per tile, or 2 MiB total.

The comparison includes detection from flags, materializing changed depths, updating bounds when required, inter-dispatch barriers and queries. It assumes exact per-tile state flags are already present and fully describe a change. It excludes their production from scene geometry, conversion of a different source layout, rasterization, input upload and driver submission. Real changes to caster shape, transforms, bias or sampling footprints would also invalidate bounds.

Every validation sequence starts with poisoned map, output and summary memory. An independent 64-bit host implementation enumerates each of the 64 samples. It compares every output in every batch, including newly occluded and uncovered tiles, and checks every final depth and applicable final summary word. The two checks cover 394,264,576 query answers. Both passed, including separate Vulkan synchronization validation. The recorded audit counts describe host masks, without hardware traffic or occupancy counters.

[Main audit](results/audit.csv) · [Fine sweep audit](results/limits-audit.csv)

## Reproduction

Use `python bench.py --detail` for all medians, launch ranges, pooled p95 values and paired win counts. Use the same Windows x64 MSVC developer environment and Vulkan SDK as [Experiment 13](../layout-search/#reproduction-and-scope). Keep the neighboring source directories. Run `python bench.py --check-only` to build and verify, or `python bench.py --run --save fresh` for both sweeps. Reread with `python bench.py --read fresh`.

The run used a GTX 970 with driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 `-O3 -profile sm_6_6` and MSVC 14.44 `/O2 /arch:AVX2`. Eight shader modules passed SPIR-V validation. Each sweep used five launches with two warm-ups and seven measured randomized rounds per cell. Values are medians of launch medians. GPU timestamps wrap complete sequences. The main sweep contains 10,080 sequences and the finer one 3,080.

**Next question.** When the current map has no later consumer, can a shader transform bounds on the base surface and reconstruct only the taps it needs? Compare with a direct method allowed to skip map writes too. Add partial coverage and independent geometry edits before drawing conclusions for a renderer.
