# 80 · Skipping groups of shadow comparisons

**Keep the direct loop for spatially ordered, wide filters.** Dividing 32 comparisons into four sectors let us prove 683,959 sectors constant on the broad scene. It still cost 12.93% extra. The identical queries in a different order gave the opposite result, saving 13.39%. The effect persisted with fresh launches and loop controls. Query order was a much larger effect than either percentage.

## What can be proven

Use [study 78](../continuous-shadows/)'s full 16-read blocker search, continuous radius and 5/16/32-tap filter. For the 32-tap path, tap k has angle (2πk + 0.75)/32. Each consecutive eight taps fits one signed quadrant. The distance is either 0.42 or 0.95 times the continuous width. The clamped center is in the tile, so clamping a displaced sample cannot move it outside its quadrant. The sector fits a rectangle of signed extent 0.95 times the width in both axes.

The test has three steps.

1. Expand the displacement limits by 0.01 texel. Include the two bilinear neighbors with two texels of outward padding and clip to the tile. Load the corner min/max cells of the finest 32² or 128² partition covering the range with at most two cells per axis. Otherwise evaluate normally.
2. Bound the receiver plane with componentwise endpoint products, carry those bounds through the increasing perspective projection and apply an eight-millionths depth guard.
3. For a less-or-equal comparison, when the entire stored interval is above the highest reference every tap is lit. When the stored interval is strictly below the lowest reference every tap is dark. Otherwise use the original sampler. All lit sectors add eight ones in order, preserving fractional sums.

This is a real-arithmetic argument with empirical floating-point guards. The guards, sampler behavior and original blocker search need rechecking on other devices. No receiver is approximated intentionally.

## Timings

Median GPU µs per 1,048,576 receivers. Wide counts receivers using 32 taps. Proven counts eight-tap groups. Cached reuses [78](../continuous-shadows/)'s early test, including its chance to skip the search. Square covers the full filter after the search. Sector tests the four groups. The three columns with +build pay for both min/max levels on every dispatch. The last columns compare Sector with valid prior levels against Full.

| Input | Wide | Proven | Full | Cached | Square | Sector | 78+build | Square+build | Sector+build | Saved | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| contact | 0 | 0 | 640.1 | 345.1 | 636.2 | 701.2 | 445.5 | 736.1 | 801.7 | -9.54% | 0/5 |
| medium | 0 | 0 | 1189.1 | 1189.7 | 1188.7 | 1315.7 | 1289.8 | 1289.1 | 1414.2 | -10.64% | 0/5 |
| broad | 717,987 | 683,959 | 2435.9 | 1954.1 | 2003.0 | 2750.8 | 2070.8 | 2337.1 | 2864.2 | -12.93% | 0/5 |
| large | 1,004,057 | 12,929 | 2577.9 | 2576.0 | 2570.8 | 3332.2 | 2672.8 | 2667.5 | 3463.0 | -29.26% | 0/5 |
| rough | 4,780 | 0 | 1442.7 | 1445.4 | 1440.2 | 1593.4 | 1545.4 | 1539.6 | 1692.5 | -10.45% | 0/5 |
| edges | 0 | 0 | 988.3 | 980.4 | 976.6 | 1082.4 | 1080.5 | 1076.6 | 1183.0 | -9.52% | 0/5 |
| wall | 1,048,576 | 4,194,304 | 3174.9 | 132.2 | 542.2 | 626.7 | 232.5 | 643.2 | 726.4 | 80.26% | 5/5 |
| cut | 724,992 | 712,704 | 776.8 | 836.9 | 831.1 | 878.4 | 937.2 | 931.5 | 979.2 | -13.07% | 0/5 |
| strips | 933,888 | 1,265,664 | 3275.0 | 3193.6 | 3286.5 | 3136.4 | 3382.0 | 3387.2 | 3241.4 | 4.23% | 5/5 |
| shuffle | 717,987 | 683,959 | 35148.1 | 34885.2 | 34967.4 | 30443.4 | 34919.1 | 34983.1 | 30434.3 | 13.39% | 5/5 |

The broad case proves 683,959 of 2,871,948 sectors (23.8%). The full square succeeds on only 3,992 wide receivers. On 329,829 additional receivers at least one sector succeeds when the square cannot. Savings depend on which lanes in a wave can skip work together, the cost of computing the bounds and texture locality. The measurements isolate ordering and shader choices. They do not identify cache hit rates or a single hardware bottleneck.

A uniformly shadowed wall is favorable to both methods. The earlier test wins by terminating before blocker search. For strips, rebuilding the hierarchy leaves only a 1.03% median saving. Large widths put nearly every query on a transition. Sector tests saved little work there and lost 29.26% even with cached ranges.

## Independent loop controls

Loops keeps the eight-tap grouping and executes all taps. Four unrolls four taps within each such group, with a tail check. All outputs go to their original slots in all methods. Times in this table come from a second series. The last columns again compare Sector against Full within this series.

| Input | Full µs | Sector µs | Loops µs | Four µs | Saved | Wins |
|---|---:|---:|---:|---:|---:|---:|
| contact | 640.4 | 701.6 | 682.4 | 688.1 | -9.56% | 0/5 |
| medium | 1190.2 | 1312.3 | 1240.7 | 1263.4 | -10.26% | 0/5 |
| broad | 2074.5 | 2761.9 | 3031.7 | 3068.3 | -33.14% | 0/5 |
| large | 2576.6 | 3338.4 | 3376.4 | 3310.7 | -29.57% | 0/5 |
| rough | 1440.6 | 1591.6 | 1476.5 | 1512.9 | -10.48% | 0/5 |
| edges | 988.7 | 1081.8 | 1014.0 | 1063.6 | -9.42% | 0/5 |
| wall | 3127.1 | 626.7 | 4036.9 | 4192.0 | 79.96% | 5/5 |
| cut | 777.2 | 879.3 | 711.1 | 719.7 | -13.13% | 0/5 |
| strips | 3300.2 | 3133.2 | 3841.4 | 3941.2 | 5.06% | 5/5 |
| shuffle | 34876.3 | 30390.3 | 35303.6 | 35348.9 | 12.86% | 5/5 |

On shuffled data, skipping really did help over both loop controls. In broad order the full median varied from 2.44 to 2.07 ms across the two series, so use the paired direction and range of outcomes. Reordering the same million queries changed the cost of Full by over an order of magnitude. This is an ideal ordering comparison. No sorting cost is included here. With 131,072 queries the order comparison is confounded by the different input subset.

Driver-reported registers were 40 for Full, Square and the earlier hybrid, and 32 for Sector, Loops and Four. The 32-register variants still had very different runtimes. We did not measure live occupancy, spills, hardware memory transactions or wave divergence directly.

## Validation and replay

- Ten scenes at 131,072 and 1,048,576 queries. Input is the previous perspective D32 atlas with 1024² tiles. Wall is uniformly near depth. Cut concentrates receivers at one discontinuity. Strips repeats a vertical depth change. Shuffle permutes all of Broad with a fixed seed.
- CPU reconstruction checks the two min/max levels. Separate audit shaders sample every tap behind every positive certificate and fail on any mismatch. Every candidate matched the direct result bitwise, also checked after every timing. An invalid center-cell shortcut corrupted 258,779 shuffled results and 725,191 large results in the million-query tests.
- GTX 970, 582.78 driver, Vulkan SDK 1.4.363.0 and Slang 2026.17. SPIR-V and synchronization validation run separately from timings. Each series used five launches, two warm rounds, five randomized measured rounds per launch and GPU timestamps. Reported medians are medians of launch medians. Readback and scene setup are excluded. Use `--detail` for p95, pairing and launch medians.
- [Initial checks](results/check.csv) · [timings](results/timing.csv) · [compiler statistics](results/stats.csv) · [control checks](controls/check.csv) · [control timings](controls/timing.csv) · [control statistics](controls/stats.csv).

From this folder in a complete checkout, use Python 3.11+ for replay. Live runs need the Vulkan SDK and an x64 MSVC developer shell. The second series uses `--controls` with any of the run modes.

```text
python -B bench.py --detail
python -B bench.py --controls --detail
python -B bench.py --check-only
python -B bench.py --run --save fresh
python -B bench.py --controls --run --save fresh-controls
```

**Next test.** Pay for GPU grouping by light, filter cost and spatial location, including output scatter. Check where the supplied order is already good enough. Keep the shader and sample positions fixed.
