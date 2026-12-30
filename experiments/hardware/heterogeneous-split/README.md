# Splitting one job across AVX2 and Vulkan

**A fraction of points is a poor proxy for a fraction of work.** Ordered Grid puts just 122,765 of 2,667,986 iterations in the last quarter. Giving that quarter to one AVX2 thread took 255.0 µs vs GPU-only 298.0, winning all five launches by median. Its p95 slightly regressed, 351.2 vs 348.4 µs. The identical points in shuffled order put 673,892 iterations there. The same split took 1,374.8 vs 469.6 µs on GPU alone and lost every launch.

Each entry is wall-clock µs from a host-resident array of 131,072 packed points to an ordered host-resident output. Column pK assigns the last K/64 of the points to one CPU thread and the rest to a GPU dispatch. Serial uses the same 4/64 division as p4 but waits for the GPU before CPU work.

| Case | cpu | gpu | p1 | p2 | p4 | p8 | p16 | serial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 173.4 | 241.8 | 239.2 | 237.1 | 238.1 | 224.8 | 207.9 | 245.4 |
| grid | 1452.2 | 298.0 | 287.6 | 294.4 | 307.6 | 288.9 | 255.0 | 315.1 |
| shuffle | 5066.9 | 469.6 | 449.5 | 448.0 | 454.3 | 745.5 | 1374.8 | 767.0 |
| repeat | 5088.5 | 472.0 | 485.4 | 449.3 | 458.3 | 725.9 | 1371.7 | 738.2 |
| dense | 6191.9 | 495.1 | 488.7 | 491.0 | 487.3 | 876.4 | 1637.8 | 879.5 |
| cheapTail | 4446.8 | 424.5 | 424.3 | 427.1 | 453.4 | 414.1 | 753.4 | 421.9 |
| hardTail | 5243.3 | 490.3 | 482.3 | 472.8 | 480.7 | 869.7 | 1503.4 | 843.4 |

The test uses fixed-point Mandelbrot escape counts with 12 fractional bits and a limit of 96 iterations (four for Short). The GPU receives a contiguous prefix. Timing includes command recording, input copy to coherent mapped staging memory, transfer, dispatch, readback, concurrent CPU work after submission, queue wait and final prefix copy. Buffers and kernels already exist. Host output clearing, fixture generation and reference checks are outside timing. All paths use a single output array. An independent scalar 64-bit implementation with explicit floor division checks every result. Active coordinates stay below 8,192 in magnitude before the quadratic update, keeping subsequent active tests within signed 32-bit range. Dead AVX lanes are masked permanently.

On Shuffle, overlapping p4 saved 40.77% vs Serial, yet switching from GPU-only to p2 saved just 4.60%. The p2 gain repeated at 4.81% on another permutation but won only three of five launch medians there. On Dense every point took the maximum iterations. The best split by median, p4, beat GPU-only in only two launches. CheapTail and HardTail replace the last eighth with immediate exits and long-running interiors respectively. On Short, CPU alone won at 173.4 µs, 28.29% below GPU-only, beating every split.

These are observed fixed allocations with no prediction or sorting charged. The best per row is a hindsight result. Prefer a single device unless the work distribution and the location of input and output justify a split. This test does not compare against an all-core CPU implementation or an image that can stay GPU-resident.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt with `VULKAN_SDK` to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K, GTX 970 driver 582.78, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable. Register counts come from a separate build statistics run. The shaders passed SPIR-V validation and a separate run used synchronization validation.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [Registers](results/stats.csv) · [Shader](escape.slang)
