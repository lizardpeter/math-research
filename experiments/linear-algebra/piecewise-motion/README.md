# How many motions should a shadow predictor remember?

**Two independent shifts cut crossing errors from 1.97% to 0.87% with the same eight extra observations per frame.** On rigid slats, the same split more than doubled the error. A follow-up used the recent disagreement between two fits to choose when to split. On fresh observation masks it retained most of the improvement on crossing shadows and matched the median error of one shift on slats. All of these methods required more CPU bookkeeping than the one-shift control.

This extends [causal reconstruction](../online-shadows/) on 128 frames of 128 binary positions. Every method starts with clear history, sees the same partial observations and gets either zero or eight extra checks per frame. No method sees future evidence. One bit means a blocker. The error rate counts incorrect bits among all positions hidden before additional checks. The missed blocker rate counts false visibility among initially hidden blockers.

## Experiment A · Spend a penalty on changes of motion

Split the output scanline into equal blocks of width 64, 16 or 8. Each block may select any translation between −4 and +4 of the entire previous reconstruction. This lets a blocker move across a block boundary. Source positions beyond the scanline are clear.

Write $C_i(j)$ for the count of observed mismatches on block $i$ at shift $j$. For a sequence of labels $v$ minimize

$$
E(v)=\sum_i C_i(v_i)+p\sum_{i>0}[v_i\ne v_{i-1}].
$$

The second term charges $p$ mismatches whenever adjacent blocks choose different shifts. Among equal scores prefer the smallest summed absolute change from each block's previous velocity. Multiplying the primary cost by $1+8n$ for $n$ blocks makes a one-point primary improvement more important than any possible tie break.

For a path ending in label $j$, the best preceding path either keeps that label or pays the penalty to switch. The forward step for the primary score is

$$
F_i(j)=C_i(j)+\min(F_{i-1}(j),p+\min_k F_{i-1}(k)).
$$

The same recurrence runs backwards for $B$. The best score of any path using $j$ on block $i$ is $F_i(j)+B_i(j)-C_i(j)$ because both sweeps include the local cost. The program applies these formulas to the scaled objective, then removes the secondary part by integer division. Backtracking yields a single best path. For eight-check policies, gather every label within two **primary** points of the global minimum at its location. Check missing bits on which these alternatives disagree first. Use the same random ordering as before inside each class. Fill leftover budget from the remaining holes.

### Median error among hidden positions

Each entry gives the percentage wrong across 16 additional masks. The left number uses zero extra observations and the right uses eight per frame. The one-shift control uses the original predictor's tie rule, which prefers small absolute velocities after prior-velocity ties. The chain solver instead keeps the next block's label on residual backtracking ties, then uses the first minimum.

| Block width and penalty | Crossing | Moving slats | Arrivals | Random flips |
| --- | ---: | ---: | ---: | ---: |
| One shift | 9.270 / 1.967 | 1.571 / 1.290 | 9.949 / 4.655 | 34.461 / 25.490 |
| 64, free | **2.538** / 0.870 | 3.175 / 2.646 | **6.623** / 4.182 | 35.029 / 25.906 |
| 16, free | 3.272 / **0.838** | 5.714 / 4.806 | 6.914 / **4.086** | 36.029 / 27.435 |
| 16, penalty 1 | 5.845 / 2.264 | 1.571 / **1.269** | 8.229 / 4.786 | 36.468 / 27.512 |
| 16, penalty 4 | 8.990 / 1.941 | 1.571 / 1.290 | 9.885 / 4.654 | 35.212 / 25.732 |
| 8, penalty 1 | 6.049 / 2.264 | 1.571 / 1.272 | 8.008 / 4.823 | 36.001 / 27.834 |

**Why a small penalty matters.** With eight checks on crossing shadows, the median number of changes along the 16-wide partition fell from 2.91 per frame to 0.73 at penalty one and 0.02 at penalty four. Thin moving edges supply only a few mismatches per frame. There is little evidence to pay for separating them. On rigid slats a single shared velocity can transport an almost invisible region using evidence from the rest of the scan. Independent fits can lose that information.

A fixed split missed 2.19% of hidden blockers on crossing shadows versus 4.38% for a single velocity, but the earlier leak-prioritized rule still did better at 1.36%. On random flips, even holding the previous frame beat every zero-query motion fit in the table. No motion model here guarantees visibility.

## Experiment B · Remember when a split was useful

The follow-up fixes a single midpoint partition. Compute the best joint observed loss and the sum of the two best separate losses from the same previous reconstruction. If separate fits strictly improve the current loss, use both. Keep using them through the next 0, 4 or 16 frames unless renewed evidence extends that period. This is a choice between two models. No future motion or ground truth enters that choice.

Each half uses the original one-shift tie rule. When fitting one shift, initialize both half velocities from it. While fitting two, retain the most recent shared velocity for the next joint fit. Alternatives for probing come from the selected model. The direct two-half implementation skips the chain tables. Its tie rule and observation masks differ from A. Compare methods **within** each table.

Two extra paths stress the decision. On **offset**, both fronts cross near column 35, far from the partition. On **switch**, two blockers move together, then oppositely over frames 42–83, then together again. Use 16 new masks per path. Every method uses 1,024 extra observations per clip.

| Path | One shift | Always split | Split now | Keep 4 | Keep 16 | Keep 16 beats one shift |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Crossing | 2.072% | 0.973% | 2.047% | 1.139% | 0.983% | 16/16 |
| Moving slats | 1.291% | 2.657% | 1.291% | 1.291% | 1.291% | 0/16 |
| Arrivals | 4.739% | 4.277% | 4.878% | 4.349% | 4.314% | 15/16 |
| Random flips | 25.618% | 25.816% | 26.200% | 25.849% | 25.844% | 5/16 |
| Offset | 1.368% | 1.386% | 1.379% | 1.386% | 0.867% | 10/16 |
| Switch | 3.095% | 1.946% | 2.901% | 1.821% | 1.821% | 16/16 |

**The best prediction can require retaining a decision through a gap in the evidence.** On crossing shadows, immediate selection made 1,798 mistakes across the masks versus 1,790 with one shift. Remembering the split for 16 frames reduced this to 826. The median worst frame improved from 13 errors to 8. On moving slats the matching medians hide three extra errors in total, 1,199 versus 1,196. Random flips caused frequent false evidence for splitting. The 16-frame rule used two motions for a median 127 of 128 frames and increased total errors from 22,205 to 22,360.

## Cost and reproduction

[Chain solver](bench.py) · [Errors](results/errors.csv) · [Timings](results/times.csv) · [Decision test](gating.py) · [Fresh masks](stress/errors.csv) · [Decision timings](stress/times.csv)

Python 3.12 and NumPy 2.3.5 on a single i7-6700K thread. The prototype uses Python integers as bitsets. Each time includes motion estimation, partitioning, confidence, query selection, masked bit lookups and producing the updated state for 128 frames. It excludes scene and observation generation, permutation setup, checks and scoring. One checked warm-up per case precedes seven shuffled timings on the first seed. Microseconds per crossing clip follow.

| Method | Min | Median | Max |
| --- | ---: | ---: | ---: |
| A · one shift, eight checks | 1594 | 1607 | 1804 |
| A · two halves, eight checks | 3191 | 3300 | 4683 |
| A · width 16 free, eight checks | 9416 | 10000 | 10791 |
| B · one shift | 1609 | 1645 | 2532 |
| B · always split | 2258 | 2367 | 3250 |
| B · keep 16 | 2405 | 2483 | 2495 |

This is a reconstruction study at fixed observation counts. The extra queries read bits from stored truth. No renderer speedup follows from these timings. All seeds for one path share the same underlying motion.

Run in this directory with the adjacent studies present.

```sh
python -B bench.py --replay
python -B gating.py
python -B bench.py --run fresh-chain
python -B gating.py --run fresh-gate
```

A uses primary seed 6181 and masks 8327–8342. B uses 13771–13786. The chain tests enumerate all assignments on 150 short problems, checking the best path score, prior tie break and every near-optimal label. The five original controls must match the [earlier archive](../online-shadows/results/errors.csv) on every mask. The default reader checks primary predictions and prefixes. `--replay` checks all masks. The decision test replays all scores and independently checks the fixed split with the original estimator on the primary seed. Both studies check observed values, query counts and reconstructed values at all queried positions.

**Follow-up.** [Testing 113 motion boundaries](BOUNDARIES.md) separates the effect of how long to retain a motion estimate from where to put the split. It includes four gap lengths, paired fixed controls and the cost of searching.
