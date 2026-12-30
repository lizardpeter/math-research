# Why two passes beat one for 24 depth thresholds

**Keeping 12 AVX2 accumulators live and scanning twice beat keeping 24 live in a single pass.** On one i7-6700K thread the two-pass version took 600.2 μs for 1,048,576 values, down 7.97% from one pass and 67.39% from scanning once per threshold. A second seed gave 7.95% and 67.86%. The single pass moved 11 running vector sums to and from stack slots in every eight-value iteration.

The goal is to compute 24 counts of `depth ≥ threshold` over one shared array. This is a cumulative distribution query. Receiver thresholds are constant across the array. A pixel-dependent receiver plane would require a different method.

[Generated loops and listing reader](generate.py) · [C++ harness and histogram controls](thresholds.cpp) · [Reproduction](bench.py) · [Assembly counts](results/assembly.csv) · [Raw intervals](results/timings.csv)

## What the compiler did

Each vector holds **eight signed 32-bit depths**. The number of simultaneous thresholds is independent of this lane count. Broadcast `threshold − 1` and subtract a comparison mask from a running vector for each threshold. A true mask is −1, so the subtraction counts passing lanes. Reduce horizontally after the scan. Inputs are unsigned 16-bit values stored as signed 32-bit integers. All decrements and counts fit.

| Thresholds together | Scans | YMM names | Threshold reads from stack | Sum reads / writes on stack | Large μs | Repeat μs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24 | 4 | 0 | 0 / 0 | 1,840.4 | 1,852.1 |
| 2 | 12 | 6 | 0 | 0 / 0 | 1,234.5 | 1,079.6 |
| 3 | 8 | 9 | 0 | 0 / 0 | 895.3 | 916.0 |
| 4 | 6 | 11 | 0 | 0 / 0 | 876.5 | 799.6 |
| 6 | 4 | 15 | 0 | 0 / 0 | 700.4 | 727.5 |
| 8 | 3 | 16 | 3 | 0 / 0 | 617.0 | 613.7 |
| 12 | 2 | 16 | 11 | 0 / 0 | **600.2** | **595.3** |
| 24 | 1 | 16 | 24 | 11 / 11 | 652.2 | 646.7 |

These are static sites in the inner loop of the MSVC assembly listing. It contains one `vpcmpgtd` and `vpsubd` per simultaneous threshold. The reader finds the loop through its backwards jump, counts `ymmword ptr` operands based on `rbp` or `rsp` and distinguishes broadcast constants from running sums by their symbolic names. It excludes setup, reductions and saved registers. In the 24-way loop, a spilled sum has both a load and a store. The 12-way loop repeatedly reads constants from the stack but keeps the running state in registers. Rejecting every candidate with a stack reference would have excluded the fastest scan on both large seeds.

At 24 thresholds the large scan makes one 4 MiB pass over the input. The 11 pairs of vector sum loads and stores represent 88 MiB of **logical** stack operands at 131,072 iterations. The same addresses repeat. That calculation says nothing about external traffic, cache hit rates or cycles lost. Register pressure, loop size, dependency chains and total reads all change together. The listing identifies spills and their location. It cannot isolate their causal cost.

## Can a histogram replace the scans?

The full histogram increments one of 65,536 counts per depth and accumulates a prefix. A smaller alternative uses a 65,536-byte lookup table to map each depth to the number of sorted thresholds it passes. A 25-bin histogram of that number, read in reverse, yields all 24 answers including duplicates. The four- and eight-copy versions spread updates over independent tables of counters, then add the bins. They share the same lookup table. Every call pays for clearing, table setup and reduction.

| Data | Scan 12 | Scan 24 | Full histogram | Lookup | Four copies | Eight copies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 uniform | 2.192 | 2.494 | 9.598 | 4.536 | 4.856 | 4.759 |
| 65,536 uniform | 35.150 | 39.675 | 61.850 | 54.275 | 59.825 | 58.325 |
| 1,048,576 uniform | 600.2 | 652.2 | 906.3 | 860.8 | 988.4 | 916.8 |
| Same size, second seed | 595.3 | 646.7 | 912.8 | 865.5 | 962.5 | 954.9 |
| 4,096 concentrated | 2.189 | 2.492 | 8.555 | 3.844 | 4.098 | 4.098 |
| 1,048,576 concentrated | 586.9 | 661.5 | **584.6** | 757.0 | 848.7 | 862.4 |
| 1,048,576 nearly constant | 600.2 | 641.8 | 1,447.9 | 1,356.2 | 830.2 | 847.2 |

Times are μs per set of 24 answers. The concentrated case has four adjacent values. Here the full histogram beat the 12-way scan by just 0.39% by median, winning all five launches. Its pooled p95 was 657.6 versus 828.1 μs. Concentrating almost every update on one value changed the picture. Four copies reduced lookup time by 38.78% on that case, but increased it by 14.82% on the first large uniform case. This is consistent with a repeated dependency on one bin. The test did not measure stall reasons.

The 12-way scan beat 24 at every size and in all five launches. On the first large uniform case p95 went from 762.4 to 718.3 μs. On the four-value case p95 moved against the median, from 819.4 to 828.1 μs. A useful next search would vary the number of requested thresholds as well as batch width to find the crossover with the full histogram.

## Hardware evidence and blockers

The [device inventory](results/devices.csv) exposed one Vulkan adapter, a GeForce GTX 970 with driver 582.78. **A second GPU architecture is unavailable.** Cross-architecture selection, alignment, conversion and fallback remain untested. Running the same GPU again would not address this.

- The [capability check](results/availability.csv) found pipeline executable statistics. The [GPU register archive](../residual-packets/sustained/stats.csv) shows 24 registers for the default 16-bit proof and 56 for four-bit residuals. Its [separate subgroup diagnostic](../residual-packets/sustained/check.csv) found 4,096 partly active groups on the scattered half, versus 2,048 empty and 2,048 full groups on the grouped half. This measures participation for that branch. It does not give achieved occupancy.
- Neither Vulkan performance query extension checked by the runner appeared in the listing. The checked vendor profiler commands were absent from the executable search path. No reliable GPU spill count, per-level cache hit rates, DRAM traffic, stall breakdown or achieved occupancy were obtained. The [earlier driver report](../shadow-packets/) explains why its constant local-memory field is unsuitable.
- Windows Performance Recorder listed last-level references, misses and cycles as possible sampling sources. This inventory is separate from the timing processes. No system-wide trace was started. Per-kernel CPU cache hits by level, DRAM traffic and stall breakdown remain unmeasured. The explicit accumulator spill census above extends the [earlier vector listing audit](../simd-fallback/).

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run fresh
```

Python 3.10+ replays the archive. Fresh runs use an x64 MSVC developer prompt, AVX2, and `vulkaninfo.exe` on the search path for inventory. Recording used MSVC 19.44 `/O2 /arch:AVX2 /std:c++17 /FA` on Windows. Listing parsing depends on compiler syntax. The inventory queries `wpr.exe -pmcsources` when available. Only selected model, version and capability fields are stored.

All methods receive the same sorted thresholds, including 0, 1, 32,767, 32,768 twice and 65,535. The first 24 input values equal the thresholds. The remaining values are uniform, restricted to 32,766–32,769, or fixed at 32,768. Seeds are 46111 and 68167. A separately sorted copy and a binary search for the first qualifying value give the exact count for each threshold. Each destination is poisoned before timing and every output compared afterwards.

Five shuffled launches with seeds 80939–80943, two warmups and nine timed rounds produced 3,780 measured intervals. One interval holds 64 calls at 4,096 values, four at 65,536, or one at 1,048,576. Calls repeat the input with disjoint outputs to reduce timer quantization. The reader divides by the repetition count and reports the median of five launch medians and the nearest-rank p95 of 45 intervals. Sorting input thresholds, the reference, compilation and inventory are excluded.
