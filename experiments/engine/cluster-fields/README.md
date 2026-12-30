# Lighting eight samples per cluster

**SIMD accounted for most of the improvement.** Computing all eight positions in parallel with the original light records took 398.1 µs for five frames. Moving the fields into four columns took that to 341.9 µs, a further 14.12% saving. The second seed saved another 18.67% against the vectorized record path.

Each entry is µs for five complete updates, including active checks, motion, cluster list reconstruction and RGB accumulation. The buffers have reserved capacity. No allocation or drawing is charged.

| Case | records | hot | columns | copies | avx | avxCols |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 139.1 | 138.7 | 142.0 | 131.4 | 51.3 | 47.7 |
| standard | 1055.9 | 1039.8 | 1026.8 | 1037.7 | 398.1 | 341.9 |
| repeat | 1063.4 | 1053.7 | 1032.1 | 1044.0 | 408.1 | 331.9 |
| large | 6333.5 | 6026.3 | 5794.4 | 6037.9 | 2035.9 | 1657.9 |
| many | 4216.0 | 3980.0 | 3983.8 | 3924.0 | 1619.9 | 1390.3 |
| missing | 122.3 | 117.8 | 122.1 | 115.6 | 51.7 | 50.4 |

Each of 256 cells has eight sample locations. Every frame a light visits each cluster touched by its bounding box. Its contribution in each channel is a small integer color times `max(0,r²−distance²)`. The independent accumulator evaluates every active light at every location without any cluster rejection. It uses 64-bit distances. Even the loose bound 4,096 × 60² × 7 fits signed 32 bits. All 30,720 channels are compared after every trial. The first implementation failed the reference check because the SIMD column path skipped field updates. All recorded measurements use the corrected path.

Records read through 64-byte entities. Hot writes 16-byte lights. Columns separate the three coordinates and packed radius/color. Copies puts the entire 16-byte light into each list entry. AVX and avxCols broadcast one light at a time into eight sample lanes using records and columns respectively. The scalar source controls also use the optimizing compiler.

Standard and Repeat have 1,024 lights of radius 12–27. Tiny uses 96 and Many uses 4,096. Large changes radius to 60, raising list entries from 41,306 to 268,840. Copying light data into those lists still took 6,037.9 µs, versus 1,657.9 µs with vectorized column access. A smaller record alone made Large's p95 worse, 7,538.3 vs 6,789.3 µs. Missing omits 30 in 32 lights each frame instead of 2 in 32. There the vectorized column improvement over vectorized records dwindled to 2.51%. On Tiny its p95 regressed from 52.0 to 60.3 µs. These are CPU integer light fields with an unusually regular sample pattern.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [CPU timing loop](../cpu.hpp)
