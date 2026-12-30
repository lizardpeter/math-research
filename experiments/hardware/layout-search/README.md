# A shader search found a faster layout. A 16-byte shift nearly erased it.

The [hand-tuned filter](../shadow-packets/) put four depths from each tile together. An offline search on a GTX 970 preferred **eight consecutive depths per tile, still read four at a time**. The selected shader took **87.944 μs** versus **99.484 μs** for the previous hand-tuned proof on an equal-weight average of eight held-out cases. That is an 11.6% time reduction for a batch of 131,072 filters with the layouts and summaries ready.

**The best evidence for a memory effect came from keeping the shader unchanged.** Moving the eight-word buffer's descriptor start forward 16 bytes increased the median from 121.344 to 168.000 μs at 50% random fallback. A 32-byte shift restored it to 121.792 μs. All six launches showed the 16-byte penalty. Grouping the same difficult queries into whole subgroups nearly eliminated it.

[Shader generator inputs](search.slang) · [Vulkan test](tune.cpp) · [Runner and selection](bench.py) · [Offset test](offset.py) · [Recorded results](results/)

## Change just the starting offset

These are separate measurements from the search. Times in microseconds. Each row uses the **same compiled eight-word shader**, inputs, summary, group size, arithmetic and output at all three offsets. The six buffer slots rotate between launches. Each slot starts on a multiple of 256 bytes relative to the allocation. The experiment adds 0, 16 or 32 bytes to the slot's base. The device accepts 16-byte storage descriptor alignment.

| Difficult queries | +0 B | +16 B | +32 B | Modeled distinct 32-byte sectors, +0 → +16 |
| --- | ---: | ---: | ---: | ---: |
| 1/8 grouped | 51.280 | 51.312 | 51.232 | 131,072 → 131,584 |
| 1/8 scattered at regular intervals | 63.248 | 78.704 | 63.152 | 131,072 → 262,144 |
| 1/8 randomly placed | 62.416 | 75.264 | 62.400 | 131,072 → 245,898 |
| 1/8 in adjacent groups of four | 62.336 | 63.440 | 62.304 | 131,072 → 163,766 |
| 1/2 randomly placed | **121.344** | **168.000** | **121.792** | 524,288 → 787,289 |
| 1/2 in whole subgroups | 122.080 | 122.448 | 122.000 | 524,288 → 525,343 |
| All | 214.576 | 215.408 | 213.904 | 1,048,576 → 1,048,577 |

On the random half, the 16-byte shift increased time by 38.4%. Launch medians for +0 spanned 120.736–121.728 μs versus 167.424–168.096 μs for +16. Their pooled p95s were 122.208 and 168.896 μs. As a control, the corresponding four-word layout took 168.016, 168.320 and 168.464 μs. On the smaller 512 KiB depth array with half the queries unresolved, the eight-word layout took 64.336, 86.112 and 63.968 μs.

**Why the offset can matter.** In an aligned 32-byte sector model the eight depths of one row fit exactly. Two successive 16-byte reads by the same lane cover the two halves. Shifting the base by 16 bytes splits the row across neighboring sectors. A neighboring tile may never need its half. With the four-word layout each two adjacent lanes share a sector, so sparse lanes already have this problem.

For an independent fallback probability $p$, a sector shared by two different queries is needed with probability $1-(1-p)^2$. A sector belonging to one query is needed with probability $p$. The expected footprint ratio is $2-p$ when boundary effects are negligible. At half occupancy that predicts about 1.5 times as many distinct sectors. The enumerated placements gave 787,289 / 524,288 ≈ 1.50. A perfectly grouped mask violates the independence assumption and has a ratio near one.

The table counts the **union of logical depth addresses** under a chosen sector size. Each distinct sector is counted once across the entire batch, including repeated tiles. [Earlier per-instruction counts](../shadow-packets/LAYOUT.md) count repeated touches. Neither model measures cache hits or actual DRAM transactions. The offset effect is repeatable, but these data cannot locate it in a particular cache or separate bandwidth from latency.

[Raw offset timings in ns](results/offset.csv) · [Modeled sector counts](results/sectors.csv)

## Select on three cases, test on eight others

Training used the three large fixtures from the [reuse study](../shadow-reuse/). The objective was minimum arithmetic mean of their three median times among 70 generated proof shaders. This selects a single shader and layout offline. No per-frame classifier runs. The choice was fixed before collecting evaluation timings. Both sets use the same device.

| Input | Old scalar plane | Old four-word proof | Selected eight-word proof | Best direct | Best generated proof per case |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train · grouped | 52.320 | 51.104 | 50.432 | 200.384 | 50.112 |
| Train · scattered | 221.184 | 76.448 | 55.808 | 200.288 | 55.808 |
| Train · rough | 222.080 | 212.736 | 214.464 | 200.832 | 212.512 |
| Test · 1/32 random | 81.408 | 47.680 | 42.016 | 200.288 | 42.016 |
| Test · 1/8 random | 159.328 | 73.920 | 55.424 | 200.192 | 55.424 |
| Test · 1/8 clustered | 109.344 | 58.432 | 55.008 | 200.288 | 55.008 |
| Test · 1/2 random | 220.384 | 166.432 | 120.352 | 200.160 | 120.160 |
| Test · 1/2 grouped | 125.760 | 120.768 | 120.608 | 200.256 | 120.096 |
| Test · all | 220.704 | 212.224 | 213.568 | 200.288 | 212.096 |
| Test · small 1/8 | 65.824 | 46.688 | 43.296 | 84.608 | 40.352 |
| Test · small 1/2 | 89.984 | 69.728 | 53.280 | 84.192 | 52.672 |

The best direct and per-case proof columns use hindsight. The selected shader also had the lowest held-out mean among fixed generated choices. The runner-up at 88.280 μs was close. On 1/8 random the chosen shader won all five launches over the hand-tuned proof, with pooled p95 of 56.256 versus 74.368 μs. At 1/2 grouped the 0.160 μs median gap is small enough to treat as a tie. When every query fell back, the selected shader was 6.6% slower than the best direct method. Keep direct evaluation available.

## Separating storage from load width and arithmetic

For tile $i$ and linear sample $j$ the zero-based word index at width $w$ is

$$
64(i-i\bmod 32) + w(i\bmod 32) + 32w\lfloor j/w\rfloor + j\bmod w.
$$

Each group of 32 tiles occupies 2,048 signed words. The comparison uses exactly the same receiver plane and tie rule for every representation. The following rows hold the two-row expansion, one accumulator and 128-thread workgroup fixed. Load size is the number of words per declared element. All times in μs.

| Consecutive words | Load | Scattered | Random 1/8 | Random 1/2 | All | Reported registers | Driver binary bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 221.408 | 159.104 | 220.608 | 221.504 | 32 | 3136 |
| 2 | 1 | 129.792 | 116.224 | 211.200 | 223.008 | 32 | 3136 |
| 2 | 2 | 121.344 | 106.144 | 201.408 | 212.928 | 31 | 2688 |
| 4 | 1 | 89.216 | 87.936 | 180.544 | 231.488 | 32 | 3136 |
| 4 | 2 | 76.544 | 74.720 | 167.872 | 213.888 | 31 | 2688 |
| 4 | 4 | 74.944 | 72.000 | 166.592 | 212.192 | 30 | 2368 |
| 8 | 1 | 71.840 | 71.104 | 136.928 | 242.112 | 32 | 3136 |
| 8 | 2 | 59.808 | 59.712 | 121.408 | 215.008 | 31 | 2688 |
| 8 | 4 | 55.808 | 55.424 | 120.352 | 213.568 | 30 | 2368 |

On 1/8 random fallback, changing just the packing from four to eight consecutive words with four-word loads saved 23.0%. Both versions reported 30 registers and 2,368 binary bytes. With the eight-word packing fixed, changing scalar declarations to four-word loads also helped. The 22-register loop using one row per iteration took 58.272 μs in this case. The winner used more registers. Expanding all eight rows enlarged the single-accumulator binary to 5,760 bytes and took 56.480 μs.

## Reproduction and scope

Use `python bench.py --detail` and `python offset.py` for the recorded runs. For new measurements use the same Windows x64 MSVC and Vulkan SDK environment as [the earlier test](../shadow-packets/#reproduce). Include the sibling `shadow-packets` and `shadow-reuse` source trees. Set `VULKAN_SDK` or provide `--sdk`. The offset test needs storage descriptors accepting 16-byte increments.

```sh
python bench.py --check-only
python bench.py --run --save new-search
python offset.py --check-only
python offset.py --run --save new-offset
```

- **Search.** All valid combinations of 1/2/4/8 packed words, 1/2/4-word loads that divide the width, 1/2/8 rows expanded, and 1/4 accumulators at 128 threads give 54 variants. Sixteen additional variants test 64 or 256 threads at the widest load, four accumulators and one or eight expanded rows. Four generated direct and five earlier hand-written controls make 79 timed kernels. The name `w8l4r2a1g128` encodes the winning settings.
- **Compiler.** MSVC 14.44 `/O2 /arch:AVX2 /std:c++17`, Slang 2026.23.1 `-O3 -profile sm_6_6`, Vulkan SDK 1.4.370.0. The 79 shaders plus the separate subgroup diagnostic passed SPIR-V validation. All 80 hashes differed after stripping debug information and compacting IDs. Equal register counts or binary sizes do not imply driver code identity. No native instruction listing was available for this comparison.
- **Hardware.** GTX 970, driver 582.78. A separate Vulkan executable statistics run recorded registers and binary sizes. The driver returned the same implausible local memory field noted in [Experiment 7](../shadow-packets/). Spill traffic, achieved occupancy, cache hit rates, memory stalls and DRAM counters remain unknown. Vulkan synchronization validation reported no errors on the separate checks.
- **Cost.** Build and code inspection took 34.49 seconds, correctness 4.03, statistics 0.29, training 6.73, selection 0.009 and evaluation 12.51. GPU timestamps cover pipeline binding and one dispatch, with classification, early answers, fallback and output. All layouts and summaries are prebuilt. No packing, summary construction, uploads or CPU wait is included in GPU times. The earlier measured [conversion crossover](../shadow-reuse/) applies only to the previous layout.
- **Trials.** Three warm-up rounds then seven measured in five launches per split. Each scene and kernel order is shuffled with launch-specific seeds. The offset test uses one validation round and two more warm-ups followed by eleven measured rounds in each of six slot rotations. Within each study use the median of launch medians and nearest-rank pooled p95. The two studies ran separately with different kernel mixes, so compare variants within their respective tables. The search recorded 30,415 timed dispatches and the offset test 4,356.
- **Inputs.** All 131,072 queries evaluate 8×8 integer comparisons. The large inputs use 131,072 tiles, the small ones 2,048 reused 64 times. The held-out masks use seeded permutations. Random and clustered 1/8 use the same logical values, as do random and grouped 1/2. New slopes range from −15 to 15. Forced positive and negative residuals make the requested difficult tiles genuinely mixed. The separate diagnostic observed 32-lane subgroups. Every result of every kernel on all eleven fixtures matched the host enumeration of the 64 comparisons, covering 113,901,568 output checks for the search. Each offset rotation separately verifies every query.

[Training ns](results/train.csv) · [Held-out ns](results/held.csv) · [Subgroup audit](results/check.csv) · [Compiler metadata](results/code.csv) · [Driver statistics](results/stats.csv) · [Search costs](results/search.csv)

**Next decision.** Time an eight-word producer and partial updates with changed depth. An extra full conversion can easily exceed these per-batch savings. Test 32-byte row alignment and neighboring offsets on another GPU before recommending a cross-device layout.
