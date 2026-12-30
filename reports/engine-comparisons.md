# Paired comparisons for engine experiments 54–66

[Findings and limits](engine-experiments.md) · [Rebuild this table](comparisons.py)

These are selected comparisons, including losing cases. Follow each study number for the full method grid, timing boundary, data and numerical checks. The first method is the baseline. Positive savings mean less time. Times are in microseconds. Compare within each row.

The center is the median of five launch medians. Each launch has five measured rounds. The p95 is the 24th of all 25 observations sorted from low to high. Wins count launches where the candidate median was lower. The p95 here is for the timed interval, including the entire stream in 55. Its individual packet latencies have a separate report.

| Study | Case | Baseline → candidate | Median µs | Saved | p95 µs | Wins |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [54](../experiments/hardware/predicted-layout/) | scatter8 | four → lag | 4588.704 → 3643.104 | +20.61% | 4917.504 → 3994.528 | 5/5 |
| [54](../experiments/hardware/predicted-layout/) | flip8 | four → lag | 3939.872 → 4436.832 | -12.61% | 4293.184 → 4781.056 | 0/5 |
| [54](../experiments/hardware/predicted-layout/) | mixed8 | eight → current | 3507.776 → 3339.904 | +4.79% | 3714.720 → 3355.904 | 5/5 |
| [55](../experiments/hardware/receiver-arrivals/) | aligned | four → share | 776.600 → 639.200 | +17.69% | 826.500 → 746.900 | 5/5 |
| [55](../experiments/hardware/receiver-arrivals/) | shuffled | four → place | 1256.700 → 1049.600 | +16.48% | 1348.500 → 1307.800 | 5/5 |
| [55](../experiments/hardware/receiver-arrivals/) | unrelated | four → place | 1254.900 → 1424.900 | -13.55% | 1386.100 → 1546.000 | 0/5 |
| [56](../experiments/engine/character-simd/) | tree | one → pack | 999.900 → 419.600 | +58.04% | 1188.100 → 456.400 | 5/5 |
| [56](../experiments/engine/character-simd/) | repeat | one → pack | 1000.600 → 413.000 | +58.72% | 1105.300 → 485.900 | 5/5 |
| [56](../experiments/engine/character-simd/) | dense | pack → resident | 2214.600 → 2318.000 | -4.67% | 2625.100 → 2478.500 | 2/5 |
| [57](../experiments/engine/ray-order/) | scramble | avx → origin | 1385.700 → 512.600 | +63.01% | 1506.400 → 527.100 | 5/5 |
| [57](../experiments/engine/ray-order/) | coherent | avx → origin | 365.900 → 429.400 | -17.35% | 369.000 → 469.300 | 0/5 |
| [57](../experiments/engine/ray-order/) | pinhole | avx → direction | 1909.700 → 381.800 | +80.01% | 2059.400 → 415.800 | 5/5 |
| [58](../experiments/engine/entity-migration/) | normal | list → packed | 2364.400 → 320.400 | +86.45% | 2958.300 → 418.500 | 5/5 |
| [58](../experiments/engine/entity-migration/) | normal | list → convert | 2364.400 → 706.600 | +70.12% | 2958.300 → 950.300 | 5/5 |
| [58](../experiments/engine/entity-migration/) | churn | list → packed | 4086.600 → 6813.900 | -66.74% | 4700.300 → 7394.000 | 0/5 |
| [59](../experiments/engine/mesh-visibility/) | partial | resident → culled | 816.000 → 430.800 | +47.21% | 885.100 → 548.300 | 5/5 |
| [59](../experiments/engine/mesh-visibility/) | holes | resident → culled | 821.800 → 857.700 | -4.37% | 872.500 → 897.400 | 0/5 |
| [59](../experiments/engine/mesh-visibility/) | open | resident → culled | 817.300 → 860.600 | -5.30% | 954.700 → 1004.700 | 0/5 |
| [60](../experiments/engine/cluster-fields/) | standard | records → hot | 1055.900 → 1039.800 | +1.52% | 1145.100 → 1123.700 | 5/5 |
| [60](../experiments/engine/cluster-fields/) | standard | records → avxCols | 1055.900 → 341.900 | +67.62% | 1145.100 → 370.300 | 5/5 |
| [60](../experiments/engine/cluster-fields/) | standard | avx → avxCols | 398.100 → 341.900 | +14.12% | 505.600 → 370.300 | 5/5 |
| [61](../experiments/hardware/curve-search/) | fresh | direct → v10 | 53.312 → 30.432 | +42.92% | 53.664 → 30.720 | 5/5 |
| [61](../experiments/hardware/curve-search/) | fresh | hand → v10 | 35.264 → 30.432 | +13.70% | 35.552 → 30.720 | 5/5 |
| [61](../experiments/hardware/curve-search/) | single | hand → v10 | 8.704 → 8.896 | -2.21% | 8.864 → 9.344 | 0/5 |
| [62](../experiments/engine/transpose-choice/) | 1024 | strip → b32 | 553.400 → 513.600 | +7.19% | 659.200 → 689.000 | 4/5 |
| [62](../experiments/engine/transpose-choice/) | 1024p | strip → b32 | 391.700 → 430.200 | -9.83% | 512.700 → 586.000 | 0/5 |
| [62](../experiments/engine/transpose-choice/) | 2048 | strip → choose | 4745.600 → 3675.700 | +22.55% | 5748.600 → 3854.500 | 5/5 |
| [63](../experiments/engine/bounded-prediction/) | slow | full → tangent | 333.400 → 61.100 | +81.67% | 362.600 → 61.300 | 5/5 |
| [63](../experiments/engine/bounded-prediction/) | group | full → tangent | 331.300 → 117.100 | +64.65% | 361.700 → 147.500 | 5/5 |
| [63](../experiments/engine/bounded-prediction/) | spread | full → tangent | 320.300 → 553.200 | -72.71% | 363.700 → 575.300 | 0/5 |
| [64](../experiments/hardware/blur-fusion/) | r1 | two → shared | 27.264 → 23.808 | +12.68% | 28.096 → 24.096 | 5/5 |
| [64](../experiments/hardware/blur-fusion/) | r4 | two → shared | 41.280 → 44.608 | -8.06% | 41.600 → 44.992 | 0/5 |
| [64](../experiments/hardware/blur-fusion/) | r4 | three → two | 47.584 → 41.280 | +13.25% | 47.968 → 41.600 | 5/5 |
| [65](../experiments/hardware/heterogeneous-split/) | grid | gpu → p16 | 298.000 → 255.000 | +14.43% | 348.400 → 351.200 | 5/5 |
| [65](../experiments/hardware/heterogeneous-split/) | shuffle | gpu → p16 | 469.600 → 1374.800 | -192.76% | 646.000 → 1472.800 | 0/5 |
| [65](../experiments/hardware/heterogeneous-split/) | shuffle | gpu → p2 | 469.600 → 448.000 | +4.60% | 646.000 → 587.700 | 5/5 |
| [65](../experiments/hardware/heterogeneous-split/) | short | gpu → cpu | 241.800 → 173.400 | +28.29% | 370.100 → 203.800 | 5/5 |
| [66](../experiments/engine/motion-guard/) | spread | full → allConfirm | 333.400 → 361.600 | -8.46% | 337.200 → 401.900 | 0/5 |
| [66](../experiments/engine/motion-guard/) | flip | full → allConfirm | 333.200 → 362.700 | -8.85% | 388.000 → 390.300 | 0/5 |
| [66](../experiments/engine/motion-guard/) | slow | full → allConfirm | 330.200 → 72.200 | +78.13% | 377.300 → 74.900 | 5/5 |
| [66](../experiments/engine/motion-guard/) | group | full → allConfirm | 333.600 → 137.900 | +58.66% | 336.000 → 141.300 | 5/5 |
| [66](../experiments/engine/motion-guard/) | foil | balanced → allConfirm | 536.700 → 361.300 | +32.68% | 588.200 → 387.700 | 5/5 |

The complete timing files contain 16,950 measured intervals across 678 case and method combinations. This excludes warmups and correctness passes. The 25 repeats per combination share hardware and inputs and should not be treated as independent scenes.
