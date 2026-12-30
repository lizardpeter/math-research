# When to turn a predictor off

**Checking a little motion first can prevent most of the loss, but where we look matters.** On Spread, unguarded Tangent took 556.4 µs against Full at 333.4. Balanced reduced this to 349.0 while still saving 81.56% on Slow. A scene constructed around its sample locations made Balanced lose 60.93% against Full. Checking every packet with a delayed restart capped the worst median penalty observed across these ten inputs at 8.85%.

Each entry is CPU µs for 16 frames of 4,096 outputs. This is a new run with different seeds and a per-frame function shared by the controls and selectors. Compare within this table.

| Case | full | tangent | fixed | rotate | scan | confirm | balanced | allConfirm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| slow | 330.2 | 58.9 | 60.9 | 61.2 | 72.2 | 61.1 | 60.9 | 72.2 |
| repeat | 333.6 | 61.3 | 63.0 | 63.5 | 74.9 | 63.5 | 63.6 | 74.7 |
| fast | 334.5 | 556.2 | 349.1 | 349.6 | 363.8 | 350.1 | 349.5 | 361.2 |
| group | 333.6 | 123.8 | 168.8 | 256.1 | 137.8 | 300.8 | 125.6 | 137.9 |
| spread | 333.4 | 556.4 | 349.1 | 349.5 | 362.3 | 350.9 | 349.0 | 361.6 |
| burst | 331.4 | 184.6 | 170.5 | 171.0 | 182.2 | 192.5 | 182.8 | 197.7 |
| flip | 333.2 | 324.6 | 445.3 | 446.3 | 458.3 | 349.4 | 349.0 | 362.7 |
| alias | 334.0 | 524.3 | 525.3 | 349.9 | 361.6 | 348.3 | 348.8 | 360.2 |
| foil | 333.5 | 534.9 | 349.3 | 349.7 | 361.6 | 349.5 | 536.7 | 361.3 |
| edit | 333.3 | 159.9 | 154.5 | 162.2 | 174.1 | 156.9 | 161.6 | 174.4 |

## Two separate decisions

The first decision chooses whether to compute gradients at all. On frame zero all predictive methods evaluate the field and its gradient. On later frames a packet votes quiet if all eight samples moved at most 126 grid units since the preceding frame. At least half the inspected packets must be quiet. The second decision uses the [original bound](../bounded-prediction/) against each packet's last exact anchor. It always checks every lane before reuse. An unpredicted frame invalidates the history and changed sources force fresh evaluation. A poor first decision costs time but cannot grant permission to violate the bound. Every trial checked every output against double precision. Peak observed error was 0.000146 or less against a limit of 1/1,024.

Fixed checks every sixteenth packet starting at zero. Rotate changes that offset by seven each frame. Scan checks all 512 packets. Confirm applies Rotate and requires two consecutive quiet decisions to reopen prediction after a shutdown. Balanced uses the same restart rule, sampling offset `(5·block + 7·frame) mod 16` within each 16-packet block. AllConfirm applies the restart rule to Scan.

## What broke

- Group jumps every eighth packet with moving phase. The initial check expected Rotate to ignore this small minority. Its phase instead coincided with the jumping packets on frames 4, 8 and 12. Confirm expanded those three false shutdowns to six frames. Balanced and Scan stayed active throughout.
- Alias keeps Fixed's sample quiet while scattering jumps elsewhere. Foil does the same for Balanced. At 536.7 µs Balanced took longer than unguarded Tangent on Foil. AllConfirm took 361.3 µs. Neither scheme is a universal winner.
- Flip alternates jump frames and smooth frames. Immediate restart repeatedly pays for gradients without getting to reuse them. AllConfirm saved 20.86% vs Scan on Flip, but cost 8.85% over Full. On Burst, four jump frames followed by a return to smooth motion, the extra delay cost 15.5 µs vs Scan.
- Fast exceeds the movement limit in every packet. Edit replaces all light positions every fourth frame. The complete check with delayed restart lost 7.98% on Fast and saved 47.67% on Edit. It retained 78.13% and 77.61% savings on the two slow seeds. These observations describe only the tested paths.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [CPU timing loop](../cpu.hpp)
