# How long can a receiver wait for its neighbors?

**With 350 µs between arrivals, waiting for four packets put 150 of 200 over 600 µs.** Both serving packets immediately and limiting the wait to 120 µs had zero such misses. With packets ready together and ordered by the same tiles, sharing depth loads took 639.2 µs against 776.6 µs to process four at once without sharing. All five launches improved.

The [earlier receiver test](../residual-sequences/BATCHES.md) started with all work available on the GPU. These are host wall-clock times. Synthetic arrival timestamps gate consumption using the steady clock. Waiting, waking late, packing, coherent staging, transfer commands, submission, GPU execution, queue synchronization, readback and scattering to original order all count. Inputs are prebuilt in host arrays. The clock starts at release of the first packet. A packet finishes once its answers are in the original CPU array. The benchmark starts each new submission only after completing the previous one.

## Throughput can hide latency

Eight packets of 16,384 queries share a GPU-resident 16 MiB depth input. Timings below are median µs from first release to last result. The 600 µs target is a benchmark parameter chosen for individual packets. Pool the eight packet latencies over all 25 measured trials. The p95 uses sorted rank 190 of 200.

| Release pattern | Single | Ready | Four | Share | Place | Budget |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aligned burst | 1358.8 | 773.2 | 776.6 | 639.2 | 891.5 | 636.1 |
| Shuffled burst | 1682.1 | 1266.5 | 1256.7 | 1439.8 | 1049.6 | 1452.3 |
| Quarter match | 1876.5 | 1313.1 | 1323.5 | 1486.2 | 1310.4 | 1549.8 |
| Unrelated | 1674.0 | 1271.2 | 1254.9 | 1463.1 | 1424.9 | 1506.8 |
| 350 µs gaps | 2647.3 | 2643.6 | 2884.6 | 2813.4 | 2949.8 | 2640.0 |
| 80 µs gaps | 1417.4 | 990.7 | 1036.5 | 895.8 | 1150.1 | 912.0 |
| Late fourth | 1960.0 | 1945.0 | 2181.9 | 2119.1 | 2256.9 | 1975.9 |

Single submits each packet separately. Ready drains up to four available packets and Four waits for four. Both use a single independent thread per query. Share also waits for four but uses one thread per position across packets. It reuses the 64 depth reads if all IDs match and takes separate paths otherwise. Place first uses a one-to-one mapping by tile index modulo 16,384 to line up the packets on the CPU. It reverses the placement after readback. It requires distinct keys within each packet. Budget uses Share with up to four packets but never deliberately waits past 120 µs from the oldest release. A backlog can exceed that limit.

- The shuffled burst contains the same logical work as aligned. Placement saved 16.48% against Four, with 116 misses against 180. At one quarter matching the saving shrank to 0.99%, three wins in five and a worse packet p95. On unrelated inputs it cost 13.55% more.
- At 80 µs gaps Budget took 1.8% longer than Share to finish but reduced packet p95 from 623.1 to 534.0 µs. Ready had five misses, Budget six and Share thirteen.
- Late fourth releases packets at offsets 0, 25, 50 and 810 µs and repeats 960 µs later. Ready had eight misses against 150 for Share. At 350 µs gaps the budget policy raised p95 to 441.9 µs against 338.1 µs for immediate service. A waiting limit alone gives no completion guarantee.

[GPU kernels](arrival.slang) use 128 threads per workgroup. The [input generator](../residual-packets/fixture.hpp) supplies exact depths. All 131,072 answers per sequence are checked against independent 64-bit evaluation after the timer. The [arrival archive](results/latency.csv) records every packet and submission count, including 8,400 measured packet latencies. The test uses a dedicated spinning host thread, synthetic traffic and a single queue. Overlapped submission and unrelated rendering load remain open.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt with `VULKAN_SDK` to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K, GTX 970 driver 582.78, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable. Register counts come from a separate build statistics run. The shaders passed SPIR-V validation and a separate run used synchronization validation.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [Registers](results/stats.csv)
