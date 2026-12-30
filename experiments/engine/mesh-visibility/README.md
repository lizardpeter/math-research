# Conservative visibility for mesh groups

**The strict depth inequality matters.** In the tie fixture every patch has the same depth as its occluder. The smaller original primitive ID must win. Rejecting equality would discard every patch and change 54,930 pixels. Keeping ties gave exact results on every image. On Partial the hierarchy skipped 273 of 512 patches, saving 47.21% against already grouped geometry. Another seed saved 46.36%.

Each entry is µs to rasterize one 256² integer depth and primitive-ID image on one CPU thread.

| Case | raw | group | resident | built | culled |
| --- | ---: | ---: | ---: | ---: | ---: |
| open | 1059.8 | 990.5 | 817.3 | 1040.7 | 860.6 |
| wall | 1058.6 | 992.0 | 818.3 | 100.2 | 50.9 |
| partial | 1063.7 | 990.8 | 816.0 | 538.2 | 430.8 |
| repeat | 1061.7 | 992.9 | 815.1 | 543.2 | 437.2 |
| holes | 1059.5 | 996.0 | 821.8 | 1033.8 | 857.7 |
| ties | 1060.8 | 994.2 | 816.3 | 1036.8 | 859.9 |
| ordered | 818.2 | 864.3 | 814.8 | 448.7 | 406.0 |

There are 512 screen-aligned 16×16 patches with 25 vertices and 32 flat-depth triangles each. Raw starts with a shuffled triangle stream except on Ordered. Group pays to place the stream into 32-entry runs by patch ID, preserving input order within each. Resident uses the original patch-local grid order with no placement. Built pays placement and hierarchical testing. Culled uses resident geometry and pays for hierarchical testing. The CPU rasterizer includes a direct-mapped software cache of 32 transformed vertices. Counts describe this model, not hardware vertex invocations.

The occluder prepass image and fixed patch bounds are inputs. Copying the initial image is timed. The hierarchy computes the maximum of the nearest depth in each 8×8 cell. For every pixel in a patch the visible depth is at most the maximum over touched cells. If the nearest possible patch depth is strictly greater than that maximum, no sample can replace the current value. Existing holes and unsampled triangle interiors can only loosen this bound. The proof uses a smaller-is-closer convention.

On Partial there were 49,029 vertex evaluations in raw order, 12,800 grouped and 5,975 after rejection. Even with placement, Built saved 49.40% against Raw. The solid wall skipped all groups. One hole in each 8×8 cell prevented all rejection and increased time 4.37% against Resident. Ties incurred 5.34% extra.

The independent reference enumerates cells in local coordinates, considers both triangles on the diagonal and chooses the smallest depth and ID. Every pixel is checked. Tie errors in the archive count pixels differing from the starting image on the all-equal scene, exactly the errors from dropping all equal groups. This test excludes perspective clipping, prepass generation and GPU submission.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [CPU timing loop](../cpu.hpp)
