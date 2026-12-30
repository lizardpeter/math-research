# Can the shading pass detect a stale choice?

**The counter worked, but its warning usually arrived too late.** On a GTX 970 counting the 32-lane groups forced into per-pixel lighting added 1.76% on smooth input and 2.73% on crossed waves. This compares the same corner shader with and without counting. Keeping a decision for four frames and revising it on warnings cut 5.47% off a badly timed four-frame hold. Even then the result was 2.56% slower than always shading directly.

[Previous timing experiment](../probe-cost/HOLD.md) · [Routing shader](feedback.slang) · [Counter in the corner shader](../../rendering/curved-reuse/curved.slang) · [Vulkan harness](feedback.cpp) · [Decision checks](results/check.csv) · [Reader](bench.py)

## A direct frame signals nothing

A 32×4 strip has one subgroup evaluating corners and three proposing interpolation. A single failure in any proposing subgroup causes it to execute the expensive branch. Count **one** failure for such a subgroup, even if many lanes reject. The measured shader uses a subgroup vote and at most one atomic addition per failing subgroup to a single frame counter. The count ranges from 0 to 12,288. On this device the CPU reconstruction matched every recorded count when corners ran. The count is a proxy for workload. It cannot measure elapsed time.

Each sequence starts by sampling one of 64 strips in each of 64 regions using the [same seeded starts and cost rule](../probe-cost/). Choose corners for up to 16 failing sample groups. On a full observation the equivalent test is `299 × failures < 75 × 4096`, or at most 1,027. Every method tests the current geometry before reusing lighting and evaluates the sharp lobe separately. The choice only affects how to do that work.

- **Direct** and **Corners** are fixed controls. **Meter** runs corners with counting. It never acts on the result. Its timing isolates the vote and counter instructions, with storage prepared separately.
- **Fresh**, **Hold4** and **Hold8** sample every frame, every four frames or only at startup. They reuse indirect commands between probes without counting.
- **Stop** observes corners and switches to direct on the next frame after excessive failures. A direct frame has no information about failed interpolation. Stop therefore stays direct once selected.
- **Wake4** adds a mandatory fresh probe on frame four, counting from zero. It can switch in either direction at that point.
- **Retry** issues an indirect probe every subsequent frame with a nonzero dispatch only if the previous frame ran direct. After corners it uses the previous count. All feedback paths pay for deciding again, clearing a counter and issuing the shading commands. No CPU reads or choices intervene.

## Eight-frame sequence measurements

Median GPU μs. Lowest value per row in bold. Each row compares the same inputs and outputs across methods. The full [controls](results/controls.csv), [changes](results/change.csv) and [recovery cases](results/recovery.csv) include all isolated phases.

| Path | Direct | Corners | Meter | Fresh | Hold4 | Hold8 | Stop | Wake4 | Retry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 941.888 | **780.672** | 794.400 | 849.952 | 805.216 | 797.184 | 842.880 | 846.784 | 855.712 |
| Crossed | **941.536** | 1,351.552 | 1,388.480 | 1,018.848 | 965.536 | 958.464 | 989.696 | 993.280 | 1,019.712 |
| Alternating | 943.264 | 1,069.280 | 1,094.976 | **937.888** | 1,091.680 | 1,084.832 | 1,036.032 | 1,078.272 | 1,096.096 |
| Four smooth then crossed | 942.848 | 1,069.504 | 1,095.712 | 937.984 | **891.232** | 1,087.936 | 980.672 | 925.856 | 994.688 |
| Three smooth then crossed | **944.032** | 1,140.672 | 1,170.208 | 961.184 | 963.232 | 1,157.632 | 1,001.952 | 1,002.112 | 1,018.880 |
| Five smooth then crossed | 943.936 | 999.424 | 1,023.616 | **918.272** | 1,024.064 | 1,016.288 | 967.296 | 968.064 | 972.192 |
| Two crossed then smooth | 941.696 | 923.872 | 943.392 | 895.872 | **890.528** | 957.664 | 990.368 | 927.776 | 898.304 |
| Five crossed then smooth | **942.432** | 1,136.608 | 1,165.632 | 956.448 | 966.272 | 958.752 | 993.088 | 994.496 | 963.424 |
| One crossed at frame 1 | 924.576 | **840.096** | 863.328 | 864.576 | 866.272 | 857.184 | 1,019.392 | 951.808 | 935.904 |
| Crossed on frames 2–4 | 933.568 | 988.704 | 1,010.688 | **908.320** | 1,023.808 | 1,004.000 | 1,011.936 | 1,011.008 | 967.616 |
| Growing spikes | **932.064** | 932.640 | 953.504 | 989.408 | 933.152 | 949.440 | 963.136 | 968.320 | 982.080 |
| Pulsing strips | **943.712** | 964.704 | 987.712 | 975.232 | 980.768 | 981.920 | 972.512 | 983.840 | 1,015.840 |

**The first bad frame dominates the peak.** After five smooth frames Hold4 stayed on corners for all eight. Wake4 paid for one expensive crossed frame and corrected the final two, winning all five launches against Hold4. Its slowest isolated phase still rose from 180.960 to 190.368 μs versus 123.616 μs direct. Fresh had a 132.704 μs peak and the best sequence median, but a pooled sequence p95 of 1,241.216 μs versus 953.472 μs direct. These statistics cover different timing scopes.

**Recovery worked.** After two crossed frames Retry used `DDCCCCCC` where D is direct and C is corners. It beat Stop by 9.30% and the faster fixed choice by 2.77%, both in five of five launches. Fresh obtained the same choices and won by a small margin. On a single crossed frame at index 1, Retry instead used `CCDCCCCC`. It paid for both the costly mismatch and an unnecessary switch on the next smooth frame, losing 11.40% to corners.

**Decision.** None of the three feedback policies had the best median on any of these 12 paths. Fresh beat both fixed shaders on five paths, Hold4 on two, Retry and Wake4 on one each. Keep a fixed path for predictable workloads. A more promising signal to test would be current geometry changes already known to a producer, available before the first bad frame. Its acquisition and synchronization costs are still unknown.

## Verification and scope

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ reads the archive. Building also requires an x64 MSVC developer shell and `VULKAN_SDK`. The test expects 32-wide compute subgroup votes and checks actual group counts. Windows, GTX 970 driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1, MSVC 19.44. [Build settings](build.py) · [Driver statistics](results/stats.csv). Direct used 40 registers, both corner versions 48, probe 27 and both selectors 14. No cache, occupancy, traffic or stall counters were collected.

- Eight moving phases at 1,024×512 with eight panels per path. The control shapes, increasing spikes and pulsing boundary use the previous generator. The other cases vary transition direction and duration. The reader cross-checks shared probe and reuse counts against the earlier archive. Each six-character route and probe record follows the column order from Fresh to Retry.
- Both fixed controls were checked at every pixel against the double-precision angular reference and the CPU gate. Maximum absolute RGB error was under 0.00001763. Every counted or routed output matched its selected fixed shader bit for bit. Checks read back counts, commands, active probes and choices for all five seeds. An extra isolated phase replay poisoned its destination and previous state before the prefix. Separate Vulkan synchronization validation and SPIR-V validation passed.
- Five launches, two warmups and seven recorded rounds per method, path and scope, randomized order. The 34,020 timestamp intervals include whole eight-frame sequences and eight isolated phases. Feedback phases use a separate untimed submission to reconstruct the needed prefix. Full sequences start from a new decision. Report the median of five launch medians, the maximum of eight isolated medians and the nearest-rank p95 of 35 sequence samples. Uploads, driver compilation, command recording, validation, readback and presentation are outside these resident pass measurements.
