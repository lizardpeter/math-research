# Where should the two motions meet?

**When the motion changed, dropping the old estimate earlier helped more than optimizing the boundary.** Across a 28-frame gap the fixed split with 16 frames of retention got 12.706% of hidden positions wrong. Reducing retention to four frames brought that to 8.177%. Searching for the split as well reached 7.401%. The same search hurt on a centered crossing and was slower than a fixed split in every timed case.

[Source](boundaries.py) · [Measurements](boundaries.csv) · [Fixed controls](gating.py) · [Previous study](README.md)

## Which part helped?

Each test reconstructs 128 binary positions for 128 frames. The four motion paths are a centered crossing, a crossing near column 35, a pair switching from shared to opposing motion and back, and nine rigid slats. For each of eight new seeds (31901–31908) the initial mask independently hides each position with probability 0.25. For 0, 4, 12 or 28 frames starting at frame index 52, it hides **everything**. All other masks and tie orders are identical for the same seed.

Every frame still gets eight extra direct observations, including during a gap. Each method first requests hidden positions where near-best translations disagree and then fills from the common random order. The locations may differ. A gap measures what happens when **only those eight checks remain**.

Each entry is the median percentage of originally hidden positions that remain wrong after correction. Lower is better. Fixed 4 and search 4 use exactly the same retention rule. Fixed 4 is an additional untimed replay. Fixed 16 and search 16 are also matched. The shared control uses one translation.

| Motion | Gap | Shared | Always split at 64 | Fixed 4 | Search 4 | Fixed 16 | Search 16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Switch | 0 | 0.357 | 0.146 | 0.157 | 0.218 | 0.157 | 0.218 |
| Switch | 4 | 0.774 | 0.782 | 0.782 | 0.697 | 0.782 | 0.703 |
| Switch | 12 | 3.591 | 5.933 | 3.644 | 3.509 | 5.933 | 5.134 |
| Switch | 28 | 9.743 | 13.317 | 8.177 | 7.401 | 12.706 | 11.755 |
| Center | 0 | 0.279 | 0.196 | 0.206 | 0.351 | 0.206 | 0.351 |
| Center | 4 | 0.675 | 0.267 | 0.278 | 0.444 | 0.278 | 0.444 |
| Center | 12 | 1.394 | 0.256 | 0.542 | 0.673 | 0.256 | 0.388 |
| Center | 28 | 2.556 | 2.281 | 1.692 | 1.720 | 1.561 | 1.552 |
| Offset | 0 | 0.209 | 0.217 | 0.241 | 0.270 | 0.241 | 0.270 |
| Offset | 4 | 0.236 | 0.234 | 0.254 | 0.302 | 0.254 | 0.302 |
| Offset | 12 | 0.377 | 0.342 | 0.361 | 0.396 | 0.361 | 0.428 |
| Offset | 28 | 0.403 | 0.439 | 0.439 | 0.442 | 0.439 | 0.649 |
| Slats | 0 | 0.184 | 0.184 | 0.184 | 0.184 | 0.184 | 0.184 |
| Slats | 4 | 3.784 | 3.835 | 3.828 | 3.795 | 3.828 | 3.795 |
| Slats | 12 | 8.184 | 8.183 | 8.184 | 8.184 | 8.184 | 8.184 |
| Slats | 28 | 13.644 | 13.644 | 13.644 | 13.695 | 13.644 | 13.695 |

For switch at 28 frames, search 4 beat fixed 4 on seven of eight seeds and shared on all eight. The median number of wrong positions during the gap fell from 651 with shared motion to 487 with search 4. The worst single frame across those trials fell from 48 wrong positions to 30.

**Watch the direction of error.** At 12 frames on switch the median total error fell from 3.591% with shared motion to 3.509% with search 4, but the rate of missing a real blocker among initially hidden blockers rose from 7.512% to 9.476%. At 28 frames the same rates were 23.540% and 22.597%. These errors rule out treating the predictions as exact visibility.

Offset was supposed to favor moving the cut. Instead, search 16 missed 2.706% of hidden blockers at 28 frames, against 1.355% with fixed 16. During a gap all shifts tie on observed bits. An optimized fit before the gap gives no guarantee about the subsequent trajectory. Even outside gaps a cut that fits the observed positions better can predict the hidden ones worse.

## Skip cuts without changing the optimum

Shift the previous corrected row by each integer from −4 through 4, exposing clear positions outside the row. For each shift form a bit mask of disagreements on currently observed positions. A cut at column `x` assigns columns strictly below `x` to the first motion. For each candidate, minimize the left and right mismatch counts independently and add them. A total count minus a left count gives the right count. This removes the need to enumerate all 81 shift pairs per cut.

There is a second exact reduction. Moving the cut by one column cannot change the total score if every shift agrees on whether that column is wrong. Either nothing changes, or every left count increases by one and every right count decreases by one. Only bits in **the union of the mismatch masks minus their intersection** can change the score. Between these bits test the cut nearest the previous cut. Break remaining ties toward the smaller column. This preserves the optimum and both cut tie breaks over all 113 cuts from 8 through 120.

Start at 64 with clear history and zero velocity. Accept a new cut only when it saves at least one observed mismatch over shared motion. `strict16` requires two. Keep using the accepted cut through the indicated number of subsequent frames without a new improvement. During retention, re-estimate shifts every frame. Ties prefer the prior velocity, then the smallest magnitude, then the smaller signed value. After expiry, use the shared fit. Near-best shifts for observation requests are within two mismatches of the local best. `free0` has no retention. `exhaustive` has the same policy as `free16` and tries every cut.

## What did search cost?

| Python method | Median μs per 128 frames | Mean candidate cuts per frame |
| --- | ---: | ---: |
| One shift | 1,520.8 | — |
| Always split | 2,343.0 | — |
| Fixed 16 | 2,203.9 | — |
| Search 0 | 9,335.5 | 27.92 |
| Search 4 | 9,386.5 | 27.90 |
| Search 16 | 9,457.9 | 27.91 |
| Strict 16 | 9,505.4 | 27.92 |
| Exhaustive 16 | 29,462.3 | 113 |

Search 16 took a median **31.73% of exhaustive time** on paired cases and won all 128 comparisons with identical routes, queries and reconstructed bits. Against fixed 16 it was 4.06 times as expensive on paired cases, improved accuracy 36 times, tied 39 and lost 53. Search 4 beat the unconditional midpoint on accuracy 50 times, tied 21 and lost 57. Its median paired time was 3.94 times as high. The practical next test is to expire the two-motion model when **new direct checks contradict it**, instead of paying to search every frame.

These are CPython measurements on an i7-6700K. They include prediction, search, extra observation selection, the in-memory bit lookup, correction and result recording. The search variants also store their chosen routes. They exclude generation, scoring and any cost of tracing real shadow rays. Each case has an initial correctness run followed by five shuffled rounds. Times are medians of the case medians. The 5,120 intervals cover four paths, four gap lengths, eight masks and eight methods. Durations share the same start frame, so moving the start or changing the paths could change the rankings.

## Reproduce

Run `python boundaries.py --detail` with Python 3.12 and NumPy in this folder. It checks the archive, replays the seven non-exhaustive estimators and prints the extra matched-retention comparisons. Run `python boundaries.py --run fresh.csv --detail` to collect fresh timings and compare the exhaustive route at every frame. Keep the neighboring [online](../online-shadows/) and [motion](../crossing-shadows/) sources.

The independent check enumerates 113 × 81 joint choices on each of 100 random tests. It checks all prior cuts on constant columns. Generation checks that truncating the input to 70 frames preserves the corresponding output prefix on the first seed for each path and gap. All cases verify the eight distinct requests per frame, the received observations and every queried bit. No predictor sees future masks or unrequested hidden values.
