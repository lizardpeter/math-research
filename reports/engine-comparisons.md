# Paired comparisons for engine experiments 54–68

[Findings and limits](engine-experiments.md) · [Rebuild this table](comparisons.py)

These are selected comparisons, including losing cases. Follow each study number for the full method grid, timing boundary, data and numerical checks. The first method is the baseline. Positive savings mean less time. Times are in microseconds. Compare within each row.

The center is the median of five launch medians. Each launch has five measured rounds. The p95 is the 24th of all 25 observations sorted from low to high. Wins count launches where the candidate median was lower. The p95 here is for the timed interval, including the entire stream in 55. Its individual packet latencies have a separate report.

In 67 and 68, rows marked sustained use 12 direct sequences in a separate submission before timing each sequence. All other rows use their original protocol. Lanes and prefix are follow-up experiments with their own matched baselines.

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
| [67](../experiments/hardware/temporal-field/) | slow | direct → packed | 706.016 → 242.432 | +65.66% | 869.696 → 291.232 | 5/5 |
| [67](../experiments/hardware/temporal-field/) | thin | direct → packed | 171.808 → 195.840 | -13.99% | 173.504 → 197.696 | 0/5 |
| [67](../experiments/hardware/temporal-field/) | group | direct → packed | 866.656 → 433.920 | +49.93% | 873.248 → 439.872 | 5/5 |
| [67](../experiments/hardware/temporal-field/) | spread | direct → packed | 706.464 → 816.288 | -15.55% | 871.840 → 1004.512 | 0/5 |
| [67 sustained](../experiments/hardware/temporal-field/) | slow | direct → packed | 564.480 → 220.416 | +60.95% | 571.872 → 226.976 | 5/5 |
| [67 sustained](../experiments/hardware/temporal-field/) | slow | tangent → packed | 307.360 → 220.416 | +28.29% | 317.568 → 226.976 | 5/5 |
| [67 sustained](../experiments/hardware/temporal-field/) | thin | direct → packed | 120.192 → 161.600 | -34.45% | 129.408 → 163.584 | 0/5 |
| [67 sustained](../experiments/hardware/temporal-field/) | fast | direct → packed | 566.432 → 689.216 | -21.68% | 577.152 → 697.280 | 0/5 |
| [67 sustained](../experiments/hardware/temporal-field/) | group | direct → packed | 568.000 → 315.456 | +44.46% | 576.544 → 322.560 | 5/5 |
| [67 sustained](../experiments/hardware/temporal-field/) | spread | direct → packed | 568.224 → 678.880 | -19.47% | 575.552 → 686.784 | 0/5 |
| [67 lanes](../experiments/hardware/temporal-field/lanes/) | four | direct → assist | 709.792 → 394.688 | +44.39% | 881.856 → 484.224 | 5/5 |
| [67 lanes](../experiments/hardware/temporal-field/lanes/) | random | direct → assist | 709.216 → 448.768 | +36.72% | 875.776 → 552.256 | 5/5 |
| [67 lanes sustained](../experiments/hardware/temporal-field/lanes/) | smooth8 | direct → packed | 121.056 → 161.920 | -33.76% | 131.424 → 163.520 | 0/5 |
| [67 lanes sustained](../experiments/hardware/temporal-field/lanes/) | smooth16 | direct → packed | 173.472 → 167.648 | +3.36% | 175.008 → 173.440 | 5/5 |
| [67 lanes sustained](../experiments/hardware/temporal-field/lanes/) | four | direct → packed | 569.472 → 673.984 | -18.35% | 710.336 → 813.440 | 0/5 |
| [67 lanes sustained](../experiments/hardware/temporal-field/lanes/) | four | direct → assist | 569.472 → 337.344 | +40.76% | 710.336 → 396.192 | 5/5 |
| [67 lanes sustained](../experiments/hardware/temporal-field/lanes/) | eight | direct → assist | 568.320 → 334.272 | +41.18% | 575.520 → 343.552 | 5/5 |
| [67 lanes sustained](../experiments/hardware/temporal-field/lanes/) | nine | direct → assist | 570.208 → 676.704 | -18.68% | 614.688 → 687.360 | 0/5 |
| [67 lanes sustained](../experiments/hardware/temporal-field/lanes/) | random | direct → assist | 567.872 → 382.336 | +32.67% | 577.920 → 391.168 | 5/5 |
| [67 lanes sustained](../experiments/hardware/temporal-field/lanes/) | repeat | direct → assist | 568.832 → 382.752 | +32.71% | 617.280 → 408.320 | 5/5 |
| [68](../experiments/hardware/relative-lights/) | ride | direct → local | 865.024 → 334.400 | +61.34% | 1046.112 → 802.272 | 5/5 |
| [68](../experiments/hardware/relative-lights/) | pulse | direct → parts | 1017.376 → 1526.624 | -50.06% | 1042.976 → 1541.536 | 2/5 |
| [68](../experiments/hardware/relative-lights/) | spin | direct → quarter | 865.984 → 490.816 | +43.32% | 1047.776 → 1440.288 | 4/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | ride | direct → local | 563.936 → 257.440 | +54.35% | 570.528 → 263.872 | 5/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | reverse | direct → local | 565.120 → 256.608 | +54.59% | 569.440 → 267.008 | 5/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | drift | direct → predict | 565.088 → 251.456 | +55.50% | 574.144 → 260.448 | 5/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | one | direct → parts | 564.896 → 473.248 | +16.22% | 572.512 → 481.344 | 5/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | pulse | direct → parts | 565.984 → 472.256 | +16.56% | 569.952 → 479.296 | 5/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | split | direct → parts | 565.600 → 637.152 | -12.65% | 572.672 → 644.352 | 0/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | spin | direct → quarter | 565.728 → 381.472 | +32.57% | 579.776 → 392.128 | 5/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | coupled | direct → hybrid | 564.384 → 519.872 | +7.89% | 574.272 → 528.256 | 5/5 |
| [68 sustained](../experiments/hardware/relative-lights/) | chaos | direct → hybrid | 563.072 → 742.176 | -31.81% | 570.624 → 752.512 | 0/5 |
| [68 prefix sustained](../experiments/hardware/relative-lights/prefix/) | first | direct → head48 | 567.552 → 697.888 | -22.96% | 617.536 → 757.184 | 0/5 |
| [68 prefix sustained](../experiments/hardware/relative-lights/prefix/) | middle | direct → head32 | 567.776 → 480.384 | +15.39% | 571.200 → 489.344 | 5/5 |
| [68 prefix sustained](../experiments/hardware/relative-lights/prefix/) | last | direct → head48 | 567.072 → 361.408 | +36.27% | 573.696 → 365.664 | 5/5 |
| [68 prefix sustained](../experiments/hardware/relative-lights/prefix/) | last | parts → head48 | 490.208 → 361.408 | +26.27% | 497.248 → 365.664 | 5/5 |
| [68 prefix sustained](../experiments/hardware/relative-lights/prefix/) | last | direct → adaptive | 567.072 → 417.696 | +26.34% | 573.696 → 421.088 | 5/5 |
| [68 prefix sustained](../experiments/hardware/relative-lights/prefix/) | first | direct → adaptive | 567.552 → 763.200 | -34.47% | 617.536 → 811.104 | 0/5 |

The complete timing files contain 28,725 measured intervals across 1,149 combinations of study, protocol, case and method. This excludes warmups and correctness passes. The 25 repeats per combination share hardware and inputs and should not be treated as independent scenes.
