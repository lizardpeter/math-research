# Choosing a ray order for SIMD traversal

**The useful key was the dimension in which the rays differed.** All rays from one point benefited from direction sorting, saving 80.01% against unsorted AVX2. Shuffled parallel rays benefited from origin sorting. With mixed origins and directions the joint key saved 38.98%, repeated at 38.08%. Each of those improvements won all five launches. The same extra work lost heavily when all rays missed the root.

Times in µs cover 8,192 closest-hit queries against a fixed CPU bounding volume hierarchy. The three sorting columns include clearing the histogram, counting, prefix conversion, stable placement, AVX2 traversal and writing results to the original ray positions.

| Case | scalar | avx | origin | direction | both |
| --- | ---: | ---: | ---: | ---: | ---: |
| coherent | 1889.4 | 365.9 | 429.4 | 442.3 | 442.5 |
| scramble | 2338.9 | 1385.7 | 512.6 | 1457.9 | 527.6 |
| mixed | 4014.0 | 2556.9 | 1842.3 | 2511.6 | 1560.1 |
| repeat | 4069.4 | 2548.4 | 1882.1 | 2550.7 | 1578.0 |
| pinhole | 3179.9 | 1909.7 | 2077.2 | 381.8 | 393.4 |
| miss | 136.0 | 71.8 | 161.7 | 160.1 | 175.7 |

There are 1,024 solid axis-aligned boxes in 16×16×4 cells with a balanced binary hierarchy. The scalar path tests one ray at a time. Each AVX2 packet of eight rays visits a child when any ray can still improve its hit. Origin uses 256 cells. Direction has 64 bins for signed horizontal speeds from {1, 2, 4, 8} on each axis, with forward speed eight. Both uses 16,384 bins. A stack visits the lower leaf ID first, so strict improvements preserve ties. Misses keep a sentinel.

Coherent scans neighboring origins. Scramble shuffles exactly those rays. Mixed and Repeat change the directions as well. Pinhole puts all origins at the same point, and Miss moves every origin outside the root and points away. Closest hit IDs and distances are verified by enumerating all boxes in integer eighths of forward distance, exact for these directions. Hierarchy building and generating the queries are excluded. These are CPU box intersections. General triangles, varying depths of traversal and hardware ray tracing need their own measurements.

The packet p95 on Scramble fell from 1,506.4 to 527.1 µs with origin sorting. On Coherent it rose from 369.0 to 469.3 µs. Check a cheap decision based on the incoming spread before always sorting.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [CPU timing loop](../cpu.hpp)
