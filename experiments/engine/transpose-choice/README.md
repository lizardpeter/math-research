# When a matrix traversal should switch

**A size threshold misses a reversal caused by just one extra cache line per row.** At 1024², using the same 8×8 AVX2 transpose kernel in 32×32 blocks took 513.6 µs vs 553.4 µs in strips. Increase each input and output row by 16 unused 32-bit words and strips take 391.7 µs vs 430.2 µs for blocks. There are just as many live values in both cases.

Each entry is µs per batch. Batch length is `max(1, floor(262144 / n²))` transposes of the same buffers, from 64 at 64² to one at 384² and up. Compare methods within rows. The p suffix adds 64 bytes between adjacent rows beyond the live data.

| Case | plain | strip | b16 | b32 | b64 | choose |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 395.4 | 53.6 | 54.6 | 53.6 | 53.3 | 53.2 |
| 128 | 408.8 | 70.3 | 69.9 | 64.3 | 70.7 | 70.8 |
| 192 | 397.5 | 73.0 | 73.5 | 65.9 | 66.7 | 72.6 |
| 256 | 619.7 | 90.4 | 89.8 | 86.0 | 85.9 | 90.2 |
| 384 | 229.1 | 48.5 | 48.6 | 46.4 | 48.4 | 46.3 |
| 512 | 846.7 | 119.8 | 106.9 | 100.1 | 94.2 | 100.3 |
| 512p | 422.0 | 79.0 | 78.8 | 73.4 | 74.8 | 74.6 |
| 768 | 1652.7 | 244.4 | 227.9 | 199.1 | 195.4 | 204.9 |
| 1024 | 3078.1 | 553.4 | 540.1 | 513.6 | 509.0 | 509.3 |
| 1024p | 1545.3 | 391.7 | 488.9 | 430.2 | 408.5 | 444.6 |
| 1536 | 7073.3 | 1857.4 | 1768.1 | 1741.0 | 1540.7 | 1658.2 |
| 2048 | 26817.1 | 4745.6 | 4398.0 | 3629.8 | 3424.2 | 3675.7 |
| 2048p | 14571.6 | 3458.3 | 3319.7 | 2973.1 | 2837.8 | 2955.0 |

Plain iterates by input row and writes a strided output. The remaining methods use the same AVX2 network of 32-bit, 64-bit and 128-bit shuffles. Strip processes eight rows across the entire width. B16, B32 and B64 restrict that sweep to a square macroblock. Choose tests n once per batch, taking Strip through 256 and B32 above. This rule was fixed before running and includes the decision.

B32 led B64 at 128² in all five launches (64.3 vs 70.7 µs). At 512² B64 won all five (94.2 vs 100.1). With padded 512² B32 won all five again. At 2048², where the two live matrices total 32 MiB, Choose saved 22.55% against Strip but B64 was still faster at 3,424.2 µs. Padded 2048² with B64 took 2,837.8 µs. Even when Choose beat Strip on the median for padded 512², its p95 was worse at 184.1 vs 169.7 µs.

Every word of the result and the padding sentinel is checked. Buffers exist before timing. Padding here is a layout provided by the producer. Converting an existing image would have to be priced separately. The result supports including stride in a selector. It does not establish a particular cache miss rate or a universal tile size.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [CPU timing loop](../cpu.hpp)
