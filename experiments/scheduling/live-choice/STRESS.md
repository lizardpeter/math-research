# When the samples hide the expensive pixels

**A selector that chose the fastest method in every phase of [the first test](README.md) missed nine of 32 decisions near break-even.** In four more paths designed to expose sampling bias, it missed 16 of 32. On one of them, moving the easy surface onto just 1.56% of the strips made the GPU choose the slow shader for all eight frames. It cost 41.84% more than direct shading.

The selector is unchanged. Its geometry checks inside the selected shader remain valid. Every routed pixel was bit-identical to the selected fixed method in all of the new validation cases. A performance prediction can fail even when the image is correct.

## First vary how much of the scene is difficult

The [generator](stress.hpp) mixes smooth or directional surfaces with crossed waves. The shaders have 4,096 strips of 32×4 pixels. Box mix assigns a crossed wave to a random 34–62% of strips over eight phases, in four-point increments. Line mix varies the replacement probability from 19% to 47%. Fine dust scatters individual height spikes, increasing their probability from 6/1024 to 13/1024. The fourth path moves a coherent boundary with 11–18 of 32 strip columns on the difficult side.

All times below are μs for a complete eight-frame sequence on a GTX 970. The miss count compares the whole-image decisions against the fastest of the three fixed methods at each **isolated** phase. The most useful comparison for the total is the fastest fixed method over the whole sequence. Each live result includes the selector, indirect commands, barriers and shading.

| Path | Best fixed | Fixed time | Live whole | Live regions | Missed phases | Peak isolated whole |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Box mix | Direct | 1703.232 | 1757.824 | 1859.840 | 2 | 242.176 |
| Line mix | Direct | 1702.560 | 1803.552 | 1917.184 | 3 | 241.888 |
| Fine dust | Direct | 1687.776 | 1783.232 | 1854.944 | 3 | 252.832 |
| Boundary | Corners | 1681.056 | 1738.400 | **1558.624** | 1 | 232.160 |

**Count the cost of being wrong.** The nine misses ranged from 0.352 to 19.040 μs. The smallest differences can reflect timing noise. Substituting the chosen fixed shader's isolated median for the best one at each phase adds 77.824 μs, or 1.136%, in a replay without selector costs. This is an estimate. The whole-image selector lost all five launch comparisons on each of those four paths when timed in full.

**Spatial coherence rescued the regional policy.** On the boundary it won five out of five launches against fixed corners. It saved 7.28%, with launch medians between 1545.760 and 1588.896 μs and a pooled p95 of 1696.576 μs versus 1719.712 μs for corners. The same policy lost 9.19% on the box mix. Similar proportions of difficult shading do not imply similar scheduling costs.

[Near-boundary trials](stress/controls.csv) · [Per-phase audit](stress/check.csv)

## Now control where the samples land

In each 128×64 region, fill all 64 strips with crossed waves except for one or four smooth strips. In a cover case the smooth strips coincide with the deterministic probe pattern. In a shift case, move those smooth assignments seven strip indices forward modulo 64. This keeps the number of easy strips fixed. The individual surface values and their locations change. The paired cases test sampling bias without making the rest of the scene easier.

| Smooth strips per region | Placement | Direct μs | Whole μs | Regions μs | Chosen method for whole image |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | Cover | 1720.672 | 2440.608 | 1865.280 | Corners in all eight phases |
| 1 | Shift | 1704.608 | 1785.664 | 1869.504 | Direct in all eight |
| 4 | Cover | 1721.536 | 2360.448 | 2434.016 | Corners in all eight |
| 4 | Shift | 1704.672 | 1771.200 | 1848.608 | Direct in all eight |

The single-strip cover case raised the whole-image peak from 222.816 to 312.832 μs compared with direct. The four-probe regional policy correctly chose direct throughout that case but still paid its decision cost. Cover all four probes and every region chooses corners. That path lost 41.39% against direct. Across these four constructed paths the same fixed-time replay attributes 1198.208 μs to 16 misses, over 15 times the isolated excess in the first four paths.

These examples deliberately depend on the known sample positions. They demonstrate a failure mechanism. They give no estimate of how often real camera paths exhibit it.

### Would a random start change this example?

Consider a hypothetical sampler whose starting strip is uniform and independent across all 64 regions, with the input fixed beforehand. If each region has $k$ easy strips, the chance all first probes land on easy strips is $(k/64)^{64}$. With $k=1$ it is approximately $2.54\times10^{-116}$. This describes just that specific event and leaves many ways to choose a slower method.

For the four-probe policy, the four locations are **correlated** because they are spaced by 17 modulo 64. Enumerating all 64 possible starts against the four-strip cover pattern gives 57 starts with no easy samples, two each with one, two or three matches, and one with four matches. The chance of covering all four in a given region under a uniform starting strip would be 1/64. The actual shader is deterministic. Randomizing the start has not been timed.

[Deliberately aligned trials](stress/new.csv) · [Pipeline statistics](stress/stats.csv)

## Reproduce

Run `python stress.py --detail` to read the archive, enumerate probe overlaps and reconstruct the isolated misses. For new measurements use `python stress.py --check-only` or `python stress.py --run --save fresh` with the [same build environment and full timing method](README.md#correctness-and-reproduction). The [runner](bench.py) changes the host fixture set with `STRESS=1`. No GPU decision rule, workgroup size or shader changes between studies.

The 20,160 timed trials use five launches, two warm-ups and seven recorded rounds. Statistics use the median of launch medians and pooled nearest-rank p95. Full validation covered another 268,435,456 pixel outputs. Peak total RGB error was 0.000017596 and peak diffuse error 0.000012998 against the double-precision reference.

**Next test.** Randomize independent starting positions before each frame, hold the geometry fixed and charge for generating them. Compare against fixed direct shading and a policy that switches only when the expected savings exceed the measured cost of the decision. Track excess time and the worst phase alongside the hit count.
