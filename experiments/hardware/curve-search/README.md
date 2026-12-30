# Choosing compiled expressions from an equality search

**An eight-operation expression beat the five-operation hand factorization.** The selector considers just the 12 generated expressions and picks the lowest median on Train. It chose v10. On Fresh it took 30.432 µs against 35.264 for Hand and 53.312 for Direct, winning all five paired launch medians against both. A five-operation search candidate, v6, was within 1% of v10. For Single, Hand beat the selected variant in every launch and at p95 (8.864 vs 9.344 µs).

Each value is GPU µs for a dispatch of 131,072 independent FP32 outputs. Compilation, transfer and readback are outside the timestamps. All cases ran in shuffled order. Selection is replayed from Train alone.

| Case | direct | hand | v2 | v3 | v4 | v5 | v6 | v7 | v8 | v9 | v10 | v11 | v12 | v13 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 53.312 | 35.264 | 32.768 | 35.232 | 30.752 | 32.768 | 30.720 | 30.720 | 30.720 | 32.832 | 30.400 | 35.712 | 45.152 | 35.904 |
| fresh | 53.312 | 35.264 | 32.800 | 35.232 | 30.752 | 32.800 | 30.720 | 30.720 | 30.720 | 32.800 | 30.432 | 35.744 | 45.152 | 35.840 |
| edges | 53.280 | 35.168 | 32.768 | 35.168 | 30.688 | 32.736 | 30.720 | 30.656 | 30.720 | 32.768 | 30.368 | 35.712 | 45.088 | 35.808 |
| single | 9.152 | 8.704 | 8.608 | 8.672 | 8.896 | 8.640 | 8.896 | 8.864 | 8.896 | 8.640 | 8.896 | 8.960 | 8.992 | 8.992 |

## Why count alternatives instead of materializing them?

[The generator](search.py) starts from a cubic Bézier ordinate with controls 0, s, s, 1. Set `v=1−u` and `k=3`. Direct is `u³+k·s·u²·v+k·s·u·v²`. Hand is `u·(u²+k·v·s)`. The selected v10 is `u·(((s·v)·k)·(u+v))+u·(u·u)`, as printed by `python search.py`. In real arithmetic the sum in parentheses is one.

The bounded equality search uses a sorted multiset of products for each class, explores binary reassociation and commutation, factors common products and reduces `A·u+A·v` to A. Rewrites only introduce children with fewer symbols. Recursing to closure gives 58 classes and 19,003,632 derivations, including duplicates. Counting by operation count allows direct extraction by rank without storing millions of source strings. Six expressions come from the shortest tier and six span longer tiers. This is saturation within that one directed grammar. It does not cover arbitrary polynomials, minimax approximation or all compiled programs.

Every expression has degree at most three in u and one in s. Exact evaluation on a 4 by 2 integer grid proves the polynomial identity. Separately, the device runs `u ← 0.75·start + 0.25·curve(u,s)` for 32 dependent steps, or one on Single. Inputs are dyadic multiples of 1/32,768 including endpoints. Edges repeats a grid of nine boundary and midpoint values per axis. Every output is compared to a double-precision de Casteljau recurrence. Maximum observed absolute error was 1.34 × 10⁻⁷ against a 10⁻⁶ rejection threshold. This is a sampled FP32 check.

All variants report 14 registers. The driver reports 512 binary bytes for v10 and 448 for Hand. Source cost, binary size and register count were insufficient to predict runtime. The figures do not identify a specific native instruction schedule. The GPU search and build are offline costs. Re-test short and long dependence chains separately before deployment.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt with `VULKAN_SDK` to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K, GTX 970 driver 582.78, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable. Register counts come from a separate build statistics run. The shaders passed SPIR-V validation and a separate run used synchronization validation.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [Registers](results/stats.csv) · [Generator](search.py)
