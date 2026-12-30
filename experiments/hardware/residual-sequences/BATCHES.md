# How many receivers should a GPU lane keep live?

**At sixteen receivers, split the work across two threads.** On a fresh seed, a thread carrying all sixteen planes took 603.072 µs per sequence. Two threads carrying eight each took **460.832 µs**, saving 23.59%. The earlier four-at-a-time control took 585.632 µs, so the split saved 21.31% there. All three methods compute the same 16 × 131,072 counts on the same resident 16 MiB depth array.

A partition chosen from training measurements saved **25.20%** in aggregate against the [earlier groups of four](README.md) on four other surfaces and fifteen lengths. This measures all receivers already available with matching tile indices. It excludes sorting, queueing time and waiting for queries to arrive.

## A thirteenth receiver is expensive

The [training data](batches/train.csv) vary the number of live planes on Half. One thread keeps a count for each plane, loads each of the 64 depths and compares it with every plane. At 13 receivers the reported register count jumped from 168 to 240. Time rose 34.51% for one additional answer per tile.

| Receivers | Threads per tile | Planes per thread | Registers | Median µs | p95 µs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 4 | 63 | 163.232 | 174.784 |
| 8 | 1 | 8 | 121 | 265.344 | 294.368 |
| 12 | 1 | 12 | 168 | 396.928 | 440.608 |
| 13 | 1 | 13 | 240 | 533.920 | 595.392 |
| 16 | 1 | 16 | 245 | 644.928 | 718.720 |
| 16 | 2 | 8 | 121 | 492.704 | 552.224 |
| 16 | 4 | 4 | 63 | 495.552 | 559.200 |
| 16 | 8 | 2 | 39 | 542.624 | 613.536 |
| 16 | 16 | 1 | 29 | 657.760 | 745.536 |

For this table each group of 32 contiguous threads visits 32 consecutive tiles. With two threads per tile the next group revisits the same tiles to process the remaining planes. Another option interleaves the two visits within a group of 32 using runs of 16 tiles. At sixteen receivers that alternative took 493.504 µs. The difference from 492.704 µs is too small here to favor either ordering confidently.

Revisiting each tile twice can therefore be cheaper than making every lane handle all the receivers at once. Dividing the work among sixteen threads lost even against the single thread. [Pipeline statistics](batches/stats.csv) report registers. Occupancy, physical memory traffic, cache hit rates, stalls and spills were unavailable. These timings do not isolate the cause of the jump.

## Picking the groups

Use the training median `c[k]` of each kernel `k` with width `w[k]`. For a total of `n` ready receivers, the [reader](batches.py) solves

```text
F(0) = 0
F(n) = min over 1 ≤ w[k] ≤ n of F(n − w[k]) + c[k].
```

Prefer fewer dispatches for equal costs. Issue the larger groups first and use the kernel name to settle ties within a width. This optimizes an **additive prediction**. It cannot account for actual inter-dispatch cache reuse, clock variation or pipeline changes. The [selection file](batches/selection.csv) freezes every choice before any held-out timing. Whole-sequence timestamps in the [test data](batches/held.csv) measure the actual cost.

| Receivers | Greedy 4, 2, 1 | All in one thread | Balanced to six | Selected | Selected partition |
| ---: | ---: | ---: | ---: | ---: | --- |
| 3 | 225.024 | 138.432 | 138.112 | 137.792 | 3 |
| 4 | 155.392 | 156.416 | 156.512 | 155.776 | Previous 4 |
| 5 | 255.104 | 180.704 | 180.288 | 180.384 | 5 |
| 7 | 373.536 | 222.592 | 285.248 | 222.720 | 7 |
| 8 | 298.592 | 251.168 | 299.584 | 247.968 | Two threads of 4 in one dispatch |
| 12 | 441.888 | 373.632 | 376.640 | 373.120 | 12 |
| 13 | 541.696 | 499.488 | 469.504 | 408.416 | 7 then 6 |
| 14 | 556.864 | 531.680 | 493.056 | 434.912 | Split 8 then 6 |
| 15 | 661.600 | 567.808 | 512.160 | 464.672 | Split 8 then 7 |
| 16 | 585.632 | 603.072 | 530.368 | 460.832 | Two threads of 8 in one dispatch |

Each row gives GPU µs per sequence on Repeat. The balanced rule uses the fewest groups of at most six and makes the sizes differ by at most one. At seven the learned policy avoided two extra passes over the depth array and saved **40.38%** against greedy. At thirteen it chose two passes despite the extra logical reads. Sixteen finished slightly sooner than fifteen on all four test surfaces. The reduction was 0.50–1.05%. A test with a padded receiver and guarded writes would be needed to exploit this for fifteen.

The five policies include the earlier direct singles as a control. Summing the 60 equally weighted medians in µs gives 56,843.232 for singles, 23,275.040 for greedy, 19,150.592 for a single thread per tile, 19,196.704 for balanced and 17,409.312 for selected. The best of those five in hindsight at each point sums to 17,398.432. Against the single-thread and balanced policies the selected schedule saved 9.09% and 9.31%. These totals are sums of medians over a test grid, with no workload frequency model.

Selected beat greedy at all 56 points with a different schedule and in 277 of their 280 paired launches. At the other four points both policies submit the same `quadQ` dispatch. Selected trailed by 0.10–0.25% by median there. On All at four its pooled p95 was 164.544 against 157.728 µs even with identical commands. Some policies also use identical code at other lengths, so small ranking differences are inconclusive. The largest median gap to the fastest of the five policies was 0.70% on Repeat at six.

## Checking the layout and results

The [shader](share.slang) uses `G` threads per tile, `P` planes per thread, and switches to another set of planes after a run of `R` tiles. For global thread index `i` the tile is `floor(i/(RG))R + (i mod R)`. Its first receiver within the dispatch is `(floor(i/R) mod G)P`. This gives every tile one thread for each distinct group of `P` receivers. Inputs and outputs keep their usual batch order. No subgroup operation or explicit shared memory is required.

```text
python batches.py --detail
python batches.py --check-only
python batches.py --run --save new-groups
```

Use the [previous toolchain and device](README.md#reproduction-and-accuracy). The [shared inputs](stream.hpp) have matching sums and change counts from the previous run. Five launches on Half measure each kernel in seven randomized timed rounds. The held-out workloads are Repeat, Groups, All and Wide. Each has five launches, five timed rounds, five policies and lengths 2 through 16. Each input gets the same 1,024 conditioning dispatches and two warmup rounds. Medians are over launch medians. Pooled p95 ranks are 34 of 35 and 24 of 25.

The [host](batches.cpp) checks every count after timing against the independent integer reference. A separate [poisoned suffix test](batches/check.csv) exercises all 37 kernels at the last legal batch offset on all five inputs, checks 219,545,600 answers and verifies that preceding outputs stay untouched. All 37 modules passed SPIR-V validation. A separate run used Vulkan synchronization validation. There are 1,295 calibration intervals and 7,500 test intervals.
