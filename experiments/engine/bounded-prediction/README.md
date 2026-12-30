# Bounding temporal predictions for moving samples

**Which lanes move can matter more than how many move.** Every frame after the first, 512 out of 4,096 samples jump to random positions in both Group and Spread. With the jumps together, first-order prediction saved 64.65% over full AVX2. With one jump in every packet, only 72 of 65,536 outputs could be predicted. Recomputing values and gradients made the predictor 72.71% slower than Full.

Each entry is µs for a sequence of 16 frames, including first evaluation, all history accesses, decisions and output stores. All methods vectorize across eight samples, in frame order.

| Case | full | hold | tangent |
| --- | ---: | ---: | ---: |
| still | 333.1 | 41.0 | 61.1 |
| slow | 333.4 | 180.8 | 61.1 |
| repeat | 332.9 | 175.0 | 57.9 |
| fast | 333.5 | 341.2 | 555.6 |
| group | 331.3 | 181.8 | 117.1 |
| spread | 320.3 | 341.1 | 553.2 |
| edit | 334.6 | 171.8 | 150.9 |

## Error budget

The scalar field is the mean of 32 functions `1 / (1 + ‖p−a‖²)`. Set r to the distance to one source. Its gradient norm `2r/(1+r²)²` is at most 1. Its radial and tangential Hessian eigenvalues are `(6r²−2)/(1+r²)³` and `−2/(1+r²)²`. Both have magnitude at most 2, and the operator norm of the average is at most 2. For displacement d the old value is within ‖d‖ and the tangent approximation is within ‖d‖² in real arithmetic.

Coordinates are integer multiples of 1/4,096. Hold accepts integer displacement length up to 3 and Tangent up to 126, using exact squared integer tests for this range. Both are inside the 1/1,024 absolute budget. Tangent leaves more than 0.000030 for arithmetic error. Every lane must pass, source changes invalidate all history and predictions never replace exact anchors. Full has no history. Hold stores 12 bytes per point, Tangent 20. The real-number bound and measured FP32 behavior are separate. Every output is checked against an independent double accumulation after every trial. The largest observed error across all methods was 0.000248. The negative control `unsafe_error` is the worst change from the previous exact value with no gate.

Slow moves two grid units per axis each frame. Tangent saved 81.67% vs Full and 66.21% vs Hold, with maximum error 0.00003283. Repeat uses another seed and saved 82.61% vs Full. Still favored Hold. Fast moves 180 units per axis and forced all evaluations. Edit changes all sources every fourth frame and still saved 54.90% with Tangent. Unchecked previous values missed by up to 0.1085 in Edit. These are smooth normalized scalar fields. Sharp visibility or specular changes would need a separate bound or invalidation.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [CPU timing loop](../cpu.hpp)
