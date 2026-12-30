# Fusing box filters and detail reconstruction

**Fuse the last consumer first.** Keeping a separable filter and doing the final work during the vertical pass saved 13.25–18.78% across the three random radii versus writing the filtered image and dispatching again. Fusing everything into a single workgroup kernel helped at the two smaller radii. At radius four the two-pass path won all five launch comparisons, including a second seed and a border stress image.

Entries are GPU µs per 512×256 image. Timestamps bracket all dispatches and the intervening memory dependencies. The input is GPU-resident. Transfers and setup are outside this interval.

| Case | three | two | reload | shared |
| --- | ---: | ---: | ---: | ---: |
| r1 | 33.568 | 27.264 | 28.832 | 23.808 |
| r2 | 37.824 | 31.680 | 52.928 | 29.600 |
| r4 | 47.584 | 41.280 | 130.176 | 44.608 |
| r4b | 47.680 | 41.344 | 130.176 | 44.608 |
| border | 47.520 | 41.248 | 129.984 | 44.544 |

The input is unsigned 16-bit luminance in a 32-bit slot. Each output packs the integer box mean and a second value sharpened by the center-minus-mean detail whenever its magnitude exceeds 128. Edges clamp. Each channel is checked against a 64-bit CPU sum of the full square. The correctness pass first poisons all intermediate images and output. Border has bright outer pixels and alternating low-contrast interiors. Only 3,024 of its 131,072 detail values differ from the input.

Three stores both 512 KiB intermediates, horizontal and vertical sums. Two stores only the horizontal sums. Reload dispatches once but reads the entire square per output. Shared computes horizontal sums for a 16×8 tile plus halo rows, stores them in 1 KiB of group memory and synchronizes before vertical filtering. The 128-thread group computes 160 horizontal sums at radius one and 256 at radius four. These are logical work counts. Driver statistics report 25 registers for Shared, 19 for Horizontal and 18 for Combine. Shared also reports 1,536 stack bytes. The counters here cannot establish the cost of individual stalls or spills.

At radius one Shared took 23.808 µs vs 27.264 for Two. Radius two still saved 6.57%. At radius four Shared rose to 44.608 µs vs 41.280 for Two. Reload took 130.176 µs, over three times as long as Two. Its single dispatch did not compensate for the additional reads and arithmetic.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt with `VULKAN_SDK` to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K, GTX 970 driver 582.78, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable. Register counts come from a separate build statistics run. The shaders passed SPIR-V validation and a separate run used synchronization validation.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [Registers](results/stats.csv) · [Shaders](filter.slang)
