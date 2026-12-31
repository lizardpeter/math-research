# 81 · Scheduling continuous shadow queries on the GPU

**For a disordered queue, group work by texture location first.** On a million shuffled shadow queries, GPU grouping into 32² atlas cells took 3.437 ms including the entire sort, filter and scattered result writes. The direct filter in supplied order took 35.155 ms. This recovers much of the locality lost by shuffling. The same direct filter with the input already in row order took 2.330 ms. Avoid creating a disordered queue in the first place when possible.

This is a synthetic Vulkan compute experiment on a GTX 970. A renderer shading pixels directly would also have to extract, store and consume the queue. It cannot claim the speedup of this pre-existing queue.

## How the order changes

The previous [sector experiment](../filter-groups/) held the sample positions fixed and permuted the queries. Here we pay for rebuilding the permutation on the GPU each time. The sort is a counting sort, extending [earlier fixed-kernel binning](../texture-bins/) to a continuous perspective filter with 16 blocker reads followed by 5, 16 or 32 bilinear depth comparisons.

1. Clear 4,096 counters. Compute a key from each existing 16-byte receiver. An atomic increment returns a unique local rank for that key.
2. Compute exclusive offsets with one 256-thread workgroup. Each thread scans 16 counters, then the group scans the 256 subtotals.
3. Write the original ID to offset[key] + rank. This assigns a distinct contiguous range to each key. Order within a range may change.
4. Shade in ID order with the [unmodified search and filter](../continuous-shadows/penumbra.slang). Write directly to the original output slot. Every query is evaluated once, including repeats. All groups run in a single command buffer.

The extra work storage is two 32-bit arrays for ranks and IDs, 4,096 counters and three diagnostic words. The maximum allocation is about 8.02 MiB. A second receiver payload is unnecessary. The table includes clears, barriers, grouping, indirect reads of the original records, shading and scatter. It excludes initial queue production, CPU readback and later consumption.

## Fixed choices

- Direct shades in arrival order. Cached runs [78](../continuous-shadows/)'s hybrid on previously valid ranges, with no rebuild cost. The grouped methods always run the full direct filter.
- Light groups by the four 1024² map tiles. Cost uses two source-radius classes split at 0.09, a cheap proxy available before blocker search. 128, 64 and 32 group by square atlas cells of those side lengths. Joint subdivides 64² cells by source class. Fine subdivisions can separate coherent work. Few keys also concentrate atomic contention.
- Row is the regular spatial input. Packet permutes 128-query runs. Patch permutes only every eighth query. Shuffle permutes all queries. Each is the same multiset at a given count. Mix and mixShuffle pair two radius classes at random with the broad scene, in row and shuffled order. ContactShuffle uses contact depth. Repeat shares positions among 16 independent requests before shuffling.
- Cells is the average number of distinct 64² cells in a consecutive group of 32 original queries. It is a locality proxy. The code measures logical groups and elapsed GPU time. It does not count hardware cache hits, DRAM traffic, occupancy or stalls.

### 1,048,576 queries, GPU µs

| Input | Cells | Direct | Cached | Light | Cost | 128 | 64 | 32 | Joint | Saved by 32 | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| row | 1.00 | 2330.3 | 1950.7 | 3223.7 | 3372.8 | 1921.8 | 1960.4 | 2132.4 | 1961.4 | 8.49% | 4/5 |
| packet | 1.00 | 3441.8 | 3425.6 | 3196.2 | 4046.3 | 1914.9 | 1948.3 | 2035.8 | 1949.3 | 40.85% | 5/5 |
| patch | 4.99 | 7070.5 | 7053.1 | 13727.7 | 7768.3 | 3232.2 | 2833.6 | 2388.0 | 2719.4 | 66.23% | 5/5 |
| shuffle | 31.52 | 35155.2 | 34735.4 | 24747.1 | 35477.6 | 5010.1 | 4348.5 | 3436.9 | 4355.0 | 90.22% | 5/5 |
| mix | 1.00 | 2087.0 | 2438.0 | 2455.6 | 11860.1 | 2153.5 | 2186.1 | 2280.7 | 2490.5 | -9.28% | 0/5 |
| mixShuffle | 31.52 | 23395.2 | 20648.2 | 17136.9 | 24631.7 | 3927.6 | 3418.2 | 3490.5 | 3302.4 | 85.08% | 5/5 |
| contactShuffle | 31.52 | 17180.4 | 4227.0 | 13549.7 | 17557.1 | 2864.8 | 2541.8 | 2560.8 | 2540.9 | 85.09% | 5/5 |
| repeat | 31.52 | 22866.6 | 20523.4 | 15862.6 | 23579.9 | 3527.9 | 2742.6 | 2664.6 | 2799.5 | 88.35% | 5/5 |

### 131,072 queries, GPU µs

| Input | Cells | Direct | Cached | Light | Cost | 128 | 64 | 32 | Joint | Saved by 32 | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| row | 1.00 | 272.0 | 271.6 | 339.8 | 366.6 | 330.9 | 333.0 | 384.0 | 333.1 | -41.19% | 0/5 |
| packet | 1.00 | 396.4 | 397.3 | 410.8 | 480.9 | 330.6 | 332.9 | 391.7 | 333.7 | 1.19% | 3/5 |
| patch | 4.99 | 879.0 | 877.3 | 1612.3 | 990.3 | 717.6 | 550.5 | 475.3 | 533.3 | 45.93% | 5/5 |
| shuffle | 31.53 | 4500.4 | 4491.6 | 3215.1 | 4561.9 | 1265.0 | 819.5 | 562.1 | 817.6 | 87.51% | 5/5 |
| mix | 1.00 | 301.0 | 278.4 | 370.4 | 1475.2 | 359.5 | 359.3 | 411.6 | 432.0 | -36.74% | 0/5 |
| mixShuffle | 31.53 | 3222.7 | 2664.4 | 2344.6 | 3465.5 | 1051.6 | 782.5 | 596.1 | 727.5 | 81.50% | 5/5 |
| contactShuffle | 31.53 | 2320.3 | 641.5 | 1665.6 | 2381.0 | 517.1 | 360.5 | 263.6 | 362.8 | 88.64% | 5/5 |
| repeat | 31.53 | 2768.3 | 2425.4 | 1669.7 | 2733.0 | 539.6 | 365.7 | 362.7 | 366.3 | 86.90% | 5/5 |

The 32² permutation on Shuffle at the high count brought the cell count from 31.52 to 1.00 and the p95 from 35280.22 to 3450.43 µs. On Patch it cut time by 66.23%. Packet and Row each touch just one cell within a 32-query block yet have different costs. Locality across runs matters too.

Cost grouping alone was a poor choice for this implementation. On ordered Mix, it increased the high-count median from 2.09 to 11.86 ms. Joint helped a little over 64² alone on shuffled Mix but had a cost on ordered Mix. Source size alone cannot establish the final tap count. This experiment cannot isolate contention from the changed texture and receiver access patterns. All three shading kernels (direct, sorted, adaptive) report 40 registers on this driver.

[Fixed checks](results/check.csv) · [timings](results/timing.csv) · [pipeline statistics](results/stats.csv)

## Can the GPU decide on new input?

After the fixed tests, choose two thresholds and test them on shifted coordinates, new seeds, new packet widths, new fractions of disruption and new depth fields. A single workgroup samples 256 evenly stratified locations with offsets within each stratum. For a query at i, count a broken pair if the next position differs by over 32 texels on either axis. Count a broken run if the position 128 queries later differs by over 384 horizontally or 64 vertically. The anisotropy assumes row-oriented input. A transposed traversal needs its own test.

- At least 16 broken pairs select 32². Otherwise, at least 96 broken runs select 128². Otherwise retain arrival order.
- The result stays on the GPU. Direct selection still pays the probe, clear, dispatches that return early and a final conditional ID load. No readback controls the timed work. The selector uses power-of-two counts and complete workgroups.
- Linear is spatial. Block64 and Block512 permute runs of those lengths. One64, One16 and One4 select one random position per respective interval and permute that subset. Random and Varied are complete permutations, the latter with mixed radii. FineDepth and Clutter use thin and random depth respectively. In CSV names the final digit is the number of 131,072-query batches.

### Fresh 1,048,576-query trials, GPU µs

| Input | Pair/run breaks | Route | Direct | Cached | 128 | 32 | Auto | Auto saved | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| linear | 0/34 | direct | 2179.0 | 2146.8 | 2478.6 | 2083.3 | 1988.7 | 8.73% | 4/5 |
| block64 | 0/243 | 128 | 3554.0 | 3510.5 | 2286.2 | 2066.8 | 2279.7 | 35.86% | 5/5 |
| block512 | 1/63 | direct | 3353.9 | 3359.3 | 2199.4 | 2058.1 | 3372.4 | -0.55% | 1/5 |
| one64 | 13/45 | direct | 3094.6 | 3048.6 | 2762.9 | 2137.4 | 3122.5 | -0.90% | 1/5 |
| one16 | 47/67 | 32 | 4748.3 | 4757.9 | 3061.0 | 2268.0 | 2283.8 | 51.90% | 5/5 |
| one4 | 119/139 | 32 | 11309.6 | 11311.9 | 3714.3 | 2719.5 | 2738.2 | 75.79% | 5/5 |
| random | 256/255 | 32 | 34933.0 | 34622.5 | 5014.5 | 3448.2 | 3442.3 | 90.15% | 5/5 |
| varied | 256/248 | 32 | 25741.1 | 22174.4 | 4053.1 | 3633.2 | 3613.0 | 85.96% | 5/5 |
| fineDepth | 256/255 | 32 | 16924.7 | 4554.4 | 2859.0 | 2518.5 | 2525.0 | 85.08% | 5/5 |
| clutter | 256/255 | 32 | 24689.7 | 24771.6 | 3811.1 | 2533.9 | 2544.8 | 89.69% | 5/5 |

### Fresh 131,072-query trials, GPU µs

| Input | Pair/run breaks | Route | Direct | Cached | 128 | 32 | Auto | Auto saved | Wins |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| linear | 0/32 | direct | 256.8 | 255.9 | 413.7 | 356.0 | 271.4 | -5.68% | 0/5 |
| block64 | 2/250 | 128 | 397.5 | 398.5 | 389.0 | 397.7 | 377.8 | 4.95% | 5/5 |
| block512 | 0/69 | direct | 364.4 | 365.6 | 360.9 | 388.1 | 380.0 | -4.29% | 0/5 |
| one64 | 11/39 | direct | 309.1 | 310.1 | 474.1 | 381.0 | 324.9 | -5.10% | 0/5 |
| one16 | 35/57 | 32 | 521.1 | 521.8 | 572.5 | 431.2 | 421.8 | 19.06% | 5/5 |
| one4 | 131/140 | 32 | 1347.5 | 1348.0 | 792.3 | 461.5 | 462.9 | 65.65% | 5/5 |
| random | 256/249 | 32 | 4123.4 | 4116.2 | 1154.1 | 524.9 | 531.3 | 87.12% | 5/5 |
| varied | 256/253 | 32 | 3227.4 | 2721.4 | 1148.7 | 626.7 | 632.6 | 80.40% | 5/5 |
| fineDepth | 256/249 | 32 | 2051.0 | 423.9 | 507.3 | 244.2 | 250.5 | 87.79% | 5/5 |
| clutter | 256/249 | 32 | 3187.2 | 3187.5 | 745.8 | 384.0 | 388.5 | 87.81% | 5/5 |

**Decision.** Auto beat Direct in 15 of 20 cases, also beating the faster of Direct and Cached in those 15. It lost 5.68% on small Linear. On large Block512 and One64, leaving the queue alone missed worthwhile 32² sorts. A probe is interesting for irregular queues whose order cannot be predicted ahead of time. Preserve a plain direct path for known coherent work. On the next independent set, test count-dependent thresholds and a longer sample stride for sparse disruption. Include queue creation and consumption.

[Probe checks](probe/check.csv) · [timings](probe/timing.csv) · [pipeline statistics](probe/stats.csv)

## Validation and reproduction

Depth ranges are checked directly. A separate run reads the GPU permutation, checks every ID is in range and appears once, verifies nondecreasing keys, and recomputes both probe counts on the CPU. Outputs start with an invalid sentinel during validation. Every variant matched the supplied-order direct visibility bitwise, also checked after each timed dispatch. The exact output scatter relies on one writer per slot. Reordering a floating-point accumulation would require a separate argument.

GTX 970, 582.78 driver, 1 ns timestamps, Vulkan SDK 1.4.363.0, Slang 2026.17, x64 MSVC. Separate SPIR-V and Vulkan synchronization validation. Five launches per series. Per workload, two warm rounds and five randomized measured rounds. Median of launch medians, p95 from all 25 samples. Wins count paired launch medians against Direct. These are controlled steady-state timings on a single GPU.

From this folder in a full checkout, use Python 3.11+ to replay. The live runs use an x64 MSVC developer shell with the Vulkan SDK. Check both variants separately with `--check-only`. In a verification-only session set `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` and `VK_LAYER_VALIDATE_SYNC=1`. Time in a clean shell without forced layers.

```text
python -B bench.py --detail
python -B bench.py --probe --detail
python -B bench.py --check-only
python -B bench.py --probe --check-only
python -B bench.py --run --save fresh
python -B bench.py --probe --run --save fresh-probe
```
