# Where to check a moving shadow when time only moves forward

**Eight additional samples placed where motion hypotheses disagreed cut mistakes on crossing shadows from 6.75% to 1.97% of missing values.** Prioritizing potential light leaks instead cut the share of missed blockers from 14.59% to 1.36%, at the cost of more false shadows. Uniform placement used the same eight checks. These are accuracy results at fixed observation count. The confidence logic took extra CPU time.

The [offline comparison](../crossing-shadows/) could inspect future evidence. Here each method receives one partially observed frame at a time. It can keep its own past state. It never reads future frames. A direct correction in the current frame requires naming a position before seeing the value. The goal is a runtime reconstruction rule. No clip is serialized in this study.

## Accuracy on missing positions

Use the same 128 frames of 128 binary positions and the same masks as the offline study. One means blocked. Each column is the median percentage reconstructed incorrectly among initially hidden positions over 16 additional observation masks. Lower is better. The first five methods have no extra queries. The last three use eight per frame. They carry the corrected state into the next frame.

| Method | Crossing | Moving slats | Arrivals | Random flips |
| --- | ---: | ---: | ---: | ---: |
| Hold previous value | 6.280 | 23.028 | 7.758 | 31.739 |
| Predict from prior motion only | 7.570 | 9.815 | 8.959 | 33.845 |
| Past rank-two basis, current partial fit | 9.981 | 17.955 | 11.863 | 29.288 |
| Align using current sparse evidence | 9.270 | 1.571 | 9.949 | 34.461 |
| Union of plausible shifts | 20.690 | 14.929 | 19.504 | 51.833 |
| Uniform eight | 6.750 | 1.419 | 7.166 | 27.521 |
| Disagreement first, eight | **1.967** | **1.290** | 4.655 | **25.490** |
| Potential light leaks first, eight | 2.247 | 1.334 | **4.588** | 30.654 |

**What current observations buy.** On the moving slats, shifting by the last velocity reduced hold's 23.03% to 9.82%. Re-estimating the shift with the current observations reduced it to 1.57%. But for independent crossing shadows, a single velocity with no corrections lost to hold. On the four fully unobserved frames, alignment made a median of 54 mistakes on the slats. Confidence sampling reduced that count to 42.5.

**The objective matters.** Among true blockers in initially hidden positions, the following percentages were mistakenly left visible. The last two columns count the greatest number missed in any one frame of each arrivals clip. The first of those gives the median peak over masks, the second gives the largest peak across all 16 masks.

| Method | Crossing | Moving slats | Arrivals | Random flips | Arrivals peak, median | Arrivals peak, max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Align | 20.552% | 3.957% | 13.518% | 50.599% | 27.5 | 31 |
| Uniform eight | 14.592% | 3.505% | 9.879% | 41.020% | 23 | 29 |
| Disagreement first | 4.382% | 3.313% | 6.610% | 40.769% | 21.5 | 26 |
| Potential leaks first | **1.359%** | **2.825%** | **4.079%** | **31.597%** | **17.5** | **20** |

On random flips, prioritizing potentially visible blockers **increased overall error** from 27.52% to 30.65% versus uniform probing. It reduced missed blockers but introduced more spurious shadows. The extreme control that marks every hole dark has zero missed blockers, yet gets 62–78% of hidden bits wrong depending on the clip. Checking every missing bit directly gives zero error and sets the other extreme.

## How the methods work

A scanline and its evidence mask are stored as two 128-bit bitsets in Python integers. The initial previous frame is clear. Try nine translations of the previous reconstruction from −4 to +4. Positions entering from outside the scan are clear. Rank the shifts by Hamming mismatch on observed positions, breaking ties by distance to previous velocity, then absolute shift and signed shift. There is no supplied motion.

- **Hold** carries forward missing values. **Predict** shifts the previous frame by the previously estimated velocity. It uses this frame's observations only to overwrite visible evidence and estimate the velocity for next time.
- **Align** uses this frame's measured positions to choose its shift immediately. **Union** marks a position blocked if any shift within two mismatches of the minimum predicts a blocker. The union feeds into the next frame, so excess darkening can persist. This set has no statistical coverage guarantee.
- **Rank two** computes a two-vector right singular basis from up to eight earlier reconstructed scanlines. It fits coefficients by ridge regression with penalty 0.001 on current observed positions, thresholds at 0.5 and falls back to hold at startup or without observations.
- **Uniform eight** starts from align. Eight hidden positions are selected using a precomputed random permutation. **Disagreement first** prioritizes holes on which the near-best shifts differ. **Potential leaks first** checks predicted clear positions within three samples of unexpected newly observed blockers, then clear positions some near-best shift would block, disagreements, and clear positions near predicted edges. Use the same random ordering inside each priority class. Unused budget goes to the remaining holes.

The primary mask hides 5,427 values, including four complete frames. Across all masks the count ranges from 5,280 to 5,512. Every eight-query policy spent exactly 1,024 extra checks per clip, including those on fully hidden frames. The error denominators keep all originally hidden positions, including any that were queried. The 16 masks vary observation gaps over fixed underlying motion.

## A limit on any confidence rule

Suppose a 32-position gap is clear in one world and a new blocker fills the gap in another, with identical history and visible observations. A batch of eight direct queries leaves 24 positions whose values were not inspected. For a predictor that keeps its original answers outside the batch, the two worlds together must incur at least 24 wrong bits there. Our test starts from a clear history. Every tested eight-query rule missed 24 blockers in the sudden-arrival case. Even a model that refits after queries cannot guarantee correctness on arbitrary unobserved bits, since two scenes can coincide on all queried positions and differ elsewhere. Additional geometric information would change the problem.

## Cost and reproduction

[Full scores](results/errors.csv) · [Timings](results/times.csv) · [Program](bench.py) · [Clip generator](../crossing-shadows/bench.py)

Run `python bench.py` with Python 3.12 and NumPy 2.3.5 to check the archive. The reader also checks integer shifts, the abrupt arrival, query budgets, observed bits and prefix consistency of the primary runs. Use `python bench.py --run fresh` to rebuild with new timings. Primary seed 6181 is followed by seeds 8327 through 8342. Every primary output prefix through frames 1, 32, 64, 84 and 109 must agree with running the shorter stream from scratch.

The i7-6700K ran nine shuffled repetitions after checking each case. Numerical libraries were requested to use one thread. On crossing shadows, medians per clip were 63 μs for hold, 645 μs for align, 1,005 μs for uniform probing, 1,650 μs for disagreement and 3,139 μs for the leak-prioritized rule. The rank-two prototype took 16,621 μs. The direct query callback returns a masked bitset from stored truth. It does **no rendering**. Timings exclude input and permutation generation, validation and scoring. The full query control is correspondingly cheap. These prototypes measure CPU bookkeeping and observation counts. They do not demonstrate a renderer speedup.

**Next test.** Allow several independent motions, penalizing unnecessary changes of velocity across the scan. Test each choice under the same observation and correction budgets. Measure whether improved tracking of crossing shadows survives the cost of estimating the motion partition.
