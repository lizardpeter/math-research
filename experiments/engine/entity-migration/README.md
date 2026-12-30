# Entity movement and stable IDs

**How often entities switch state determines whether packing pays.** A resident active prefix took 320.4 µs against 2,364.4 µs for indexing the same entities in 64-byte records. Packing from the initial records inside the interval still saved 70.12%. At 16,384 pair swaps per tick the active list won all five launches over packed columns. With just 1,024 active entities it also beat converting from scratch.

Values are µs per sixteen-tick sequence, including structural changes and stable-ID position reads.

| Case | records | list | packed | two | convert |
| --- | ---: | ---: | ---: | ---: | ---: |
| steady | 5408.8 | 2282.8 | 259.2 | 631.0 | 670.5 |
| normal | 5396.2 | 2364.4 | 320.4 | 789.6 | 706.6 |
| repeat | 5427.5 | 2325.0 | 329.2 | 760.2 | 713.9 |
| dense | 3466.4 | 4101.7 | 496.0 | 1230.8 | 881.3 |
| sparse | 1339.3 | 143.8 | 86.3 | 590.4 | 541.8 |
| churn | 6299.5 | 4086.6 | 6813.9 | 8321.2 | 7371.1 |
| reads | 6637.9 | 3505.8 | 2014.4 | 3408.6 | 2629.1 |

There are 65,536 integer entities. Records scans all records and checks membership. List updates only the active IDs, keeping records at stable addresses. Packed keeps three position and three velocity columns with active IDs in a prefix. It exchanges six values per entity along with both ID maps on a membership swap. The three updates use eight 32-bit lanes per AVX2 vector. Convert charges the initial column fill from the same input records using an existing active ID order. All start with preallocated arrays, command lists and ID lookup tables.

Two splits the active range with a persistent second thread, signals it via a condition variable and waits before the sparse reads. Thread startup is excluded. With 128 membership swaps per tick it took 789.6 µs and had p95 of 1,135.6 µs against 320.4 and 418.5 µs on one thread. No pinning or clock adjustments. This result concerns a small update and one handoff each tick.

Normal and Repeat keep half the entities active with two seeds. Steady removes changes. Dense activates seven eighths. Sparse activates one in 64. Churn exchanges half the active count in pairs, allowing repeated IDs. Reads increases probes from 256 to 32,768 per tick. The independent reference applies the same commands in stable ID space, updates by membership bit and compares every read, final position and membership. Packed variants also verify velocity and both directions of the ID map. Next measure the change threshold before migrating between layouts.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [CPU timing loop](../cpu.hpp)
