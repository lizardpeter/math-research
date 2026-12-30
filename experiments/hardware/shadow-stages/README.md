# What is the cost of arranging the depth taps?

**The separate conversion and build first beat direct shading at six batches.** The [earlier test](../shadow-reuse/) skipped from four to eight. With both missing neighbors measured, five lost by 6.28% and six won by 4.77%, in all five launches each. Combining conversion and construction still moved the crossover to four. The reason shows up in the GPU timestamps.

[Schedule and buffer sizes](stages.cpp) · [Existing conversion shaders](../shadow-reuse/prepare.slang) · [Existing query shaders](../shadow-packets/packets.slang) · [Runner](bench.py) · [Complete timings](results/whole.csv) · [Intervals](results/stages.csv) · [Extra barriers](results/extra.csv) · [Allocation records](results/memory.csv)

## Same input to same output

These are complete GPU sequence times in μs for scattered difficult footprints on the GTX 970. Each batch has 131,072 queries. The 32 MiB input starts in interleaved scalar words. Direct reads it as supplied. Each conversion groups four taps together and writes another 32 MiB. The timing includes all dispatches and required barriers. Lower is better.

| Batches | Direct in place | Convert, then build | Convert and build together |
| ---: | ---: | ---: | ---: |
| 1 | **205.152** | 756.288 | 556.032 |
| 2 | **402.080** | 827.616 | 631.424 |
| 3 | **598.944** | 906.336 | 704.512 |
| 4 | 798.976 | 984.736 | **786.016** |
| 5 | 997.248 | 1,059.904 | **860.192** |
| 6 | 1,197.984 | 1,140.896 | **937.280** |
| 7 | 1,395.776 | 1,216.576 | **1,017.888** |
| 8 | 1,596.224 | 1,293.088 | **1,093.600** |
| 16 | 3,192.768 | 1,918.528 | **1,716.544** |

The fused path saved just 12.960 μs at four batches. Its five launch medians ranged from 782.816 to 788.448 μs, with pooled p95 of 793.152 μs against 803.488 μs for direct. When both paths instead started packed, one build plus two query dispatches took 368.704 μs versus 398.752 μs for direct packed.

**Changing the fallback pattern changes the decision.** With eight batches and the difficult tiles grouped, the in-place proof took 598.528 μs versus 862.176 μs for fused conversion. Both grouped and scattered inputs have 87.5% uniform answers. Rough depth has none. At eight batches there, fusion took 2,157.440 μs against 1,597.024 μs for direct, a 35.09% regression. No proof variant beat its same-input direct baseline at any tested length on rough depth.

## Where fusion saved time

Four batches, scattered inputs, separate diagnostic recordings. Each marked sequence has six timestamp writes, including boundaries around both setup slots. The first slot converts or fuses conversion and build. The second slot builds when needed. The query interval includes all four dispatches. A dash is an empty slot. The recorded total includes every marker even when a slot is empty.

| Path | First μs | First barrier interval μs | Second μs | Second barrier interval μs | Queries μs | Marked total μs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct in place | — | — | — | — | 798.400 | 800.704 |
| In-place proof | — | — | 213.792 | 0.928 | 851.840 | 1,068.416 |
| Packed input, build once | — | — | 223.008 | 0.928 | 301.984 | 525.376 |
| Convert then direct | 453.664 | 0.928 | — | — | 797.184 | 1,252.928 |
| Convert then build | 453.888 | 0.928 | 228.480 | 0.928 | 301.376 | 985.056 |
| Fused | 475.456 | 0.928 | — | — | 312.288 | 789.408 |

Adding the bound calculation to conversion increased the first interval by **21.568 μs**. It removed a separate 228.480 μs build. The fused shader computes residual extrema as it writes packed values, avoiding the subsequent full read of that new buffer. The marked query interval actually increased by 10.912 μs. The unmarked total saved 198.720 μs over separate conversion and build. These are differences of medians. Each original marked record must sum to its elapsed total.

**A barrier interval includes the timestamp machinery.** Empty adjacent slots on direct measured 0.576 μs. Producer-to-consumer barrier intervals commonly read 0.928 μs. The extra markers shifted the total median by at most 0.668% across the 42 measured combinations. An additional control inserted 16 redundant barriers after setup, preserving every required dependency. The median difference per extra barrier across 210 paired launch medians was −0.002 μs. The sign changes across repeats. This control could not resolve a marginal cost. It cannot measure the waiting that a required producer-to-consumer dependency would impose without instrumentation. Use the unmarked totals for decisions.

## Peak live buffer allocations

[The device wrapper](../shadow-reuse/device.hpp) now records each successful Vulkan allocation and its memory type. A separate run creates one path at a time, allocates only its buffers plus 16-byte placeholders for unused bindings, uploads into those buffers and verifies the sequence before freeing them. All six allocations are live at the same time. Each request matched its allocation size on this driver.

| Four-batch path | Device-local allocations | Host staging | Peak sum |
| --- | ---: | ---: | ---: |
| Direct from either layout | 40 MiB + 32 B | 32 MiB | 72 MiB + 32 B |
| Build once in supplied layout | 42 MiB + 16 B | 32 MiB | 74 MiB + 16 B |
| Convert then direct | 72 MiB + 16 B | 32 MiB | 104 MiB + 16 B |
| Convert then build or fuse | 74 MiB | 32 MiB | 106 MiB |

Four batches retain 6 MiB of receivers and 2 MiB of answers. The depth proof occupies 2 MiB. Fusion eliminates a pass but still needs the packed destination. The timing harness keeps every layout and room for 16 batches, reaching 98 MiB device-local and 88 MiB staging. Its **186 MiB** combined high-water mark belongs to the benchmark harness. The per-path measurements reuse the same host allocation for transfers. These totals measure successful buffer memory allocations, excluding driver-private allocations, process memory, pipeline state, physical residency and CPU vectors. They are neither bandwidth nor cache counters.

## Reproduce

Run `python bench.py --detail` to validate the archive. An x64 MSVC developer prompt with `VULKAN_SDK` supports `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the shared [input generator](../shadow-reuse/inputs.hpp) and neighboring studies. The recorded environment was an NVIDIA GTX 970, driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 and MSVC 19.44. [Pipeline register counts](results/stats.csv) were 24 for conversion, 27 for the packed build and 32 for the fused shader. No cache, traffic, stall or occupancy counters were available.

Five launches with seven shuffled rounds after two warm-ups produced 9,555 intervals. Complete, marked and redundant-barrier sequences are separate trials. Marked and redundant-barrier runs cover four and eight batches only. Each table reports medians of launch medians. Pooled p95 uses the 34th of 35 ascending observations. Allocation, initial upload, validation, readback, shader compilation and presentation are outside the timestamp intervals.

The [correctness run](results/check.csv) checked 69,730,304 counts per scene against independent 64-bit enumeration and compared every converted depth word in 39 configurations per scene. The separate buffer allocation test also checked every path at 1, 4, 8 and 16 batches. All eight shader modules passed SPIR-V validation. The synchronization validation pass and the original CPU and GPU reuse checks, including all four single-tap changes, passed after sharing the generator and recording buffer allocations.
