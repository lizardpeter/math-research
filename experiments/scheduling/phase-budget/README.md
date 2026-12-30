# When should a renderer change shading methods?

**Switching before the expensive phase may help the peak.** On a replay of the 24-phase cycle, entering the direct shader one phase earlier raised the predicted mean by 0.026 ms and cut the worst held-out phase by 0.095 ms. This assumes each change adds 100 μs to the entering phase. At 250 μs the policy with a deadline stayed on direct shading for the entire cycle.

**These are offline estimates.** Individual passes were [timed on a GTX 970](../../rendering/visibility-reuse-gpu/). This study recombines those times. The additional transition costs are sensitivity tests. No new GPU dispatches were measured here. A runtime policy would also have to recognize the phase and pay for selection.

[Solver and exhaustive checks](schedule.py) · [240 replay cases](replay.csv) · [Input timings](../../rendering/visibility-reuse-gpu/results/timings.csv) · [Measured errors](../../rendering/visibility-reuse-gpu/results/quality.csv)

## Test on two later launches

Fit a schedule on the median times for each phase and method in launches 1–3. Freeze it, then substitute times from launches 4 and 5. Means average all 48 held-out phase times. Worst is the largest individual phase with any assumed entry cost. The same content repeats in each launch. This tests timing variation on known sequences.

| Sequence | Approximate phases allowed | Extra μs per change | Policy | Changes | Mean ms | Worst ms |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Cycle | 12 | 100 | Fixed direct | 0 | 2.6024 | 3.0948 |
| Cycle | 12 | 100 | Greedy or minimum total | 3 | 2.2543 | 3.1902 |
| Cycle | 12 | 100 | Limit predicted peak | 3 | 2.2805 | 3.0948 |
| Cycle | 24 | 250 | Best fixed, cached | 0 | 2.4419 | 3.7628 |
| Cycle | 24 | 250 | Greedy | 4 | 2.2767 | 3.3402 |
| Cycle | 24 | 250 | Minimum total | 3 | 2.2730 | 3.3402 |
| Cycle | 24 | 250 | Limit predicted peak | 0 | 2.6024 | 3.0948 |
| Wipe | 12 | 100 | Fixed direct | 0 | 2.9462 | 3.0649 |
| Wipe | 12 | 100 | Greedy | 4 | 2.6944 | 3.0649 |
| Wipe | 12 | 100 | Minimum total | 2 | 2.6838 | 3.0649 |

In the first comparison, six repair phases followed by six cached and twelve direct phases minimized training time. The peak constraint substituted one more direct phase for the last cached phase. The switch moved ahead of narrow depth steps. Its new worst time matched the held-out direct peak. It still exceeded the **training** limit of 3.0536 ms. A ceiling based on past median times provides no hard guarantee.

On the wipe with 24 permitted approximations and a 1,000 μs switch penalty, the minimum-total schedule trained slightly faster than fixed repair. On the held-out launches it lost, 2.7495 versus 2.7376 ms. The greedy method tied the dynamic program in several cases. In the cycle at 250 μs their estimated means differed by just 0.0036 ms. Such margins leave little room for a more expensive selector.

## Constraints and cost model

Each phase can use fused direct (`F`), spatial repair (`R`) or cached lighting (`C`). In the recorded data, `F` matched the direct reference, while `R` and `C` had observed maximum absolute deviations below $5.1\times10^{-6}$ in linear irradiance. Charge one unit for every approximate phase. A cap of $k$ therefore limits the sum of the observed phase maxima to at most $k$ times that allowance for these inputs. This is a conservative accounting rule from the measured errors. It is neither a per-pixel proof on unseen images nor a perceptual error metric.

For a cyclic sequence, minimize the sum of phase times plus a fixed charge whenever the current choice differs from the previous one. Include the transition from the last phase back to the first. Test 0, 6, 12, 18 and 24 permitted approximate phases, and transition costs of 0, 25, 100, 250, 500 and 1,000 μs. Internal pass work and synchronization are in the source measurements. Additional pipeline changes, cache disruption, synchronization and selector overhead between phases still need direct timing.

- **Fixed** chooses the fastest training method permitted on every phase. Only fused direct is feasible for a cap below 24.
- **Greedy** takes the largest per-phase savings over fused direct until the allowance runs out. Switching is charged when scoring.
- **Optimal** keeps the cheapest prefix for each first choice, last choice and number of approximate phases. Future costs depend only on these values. Closing the loop gives the least-cost path under this model.
- **Limited** additionally rejects any transition whose entering time would exceed the slowest fused training phase. It checks the closing transition against the first phase too.

## Verification and next step

Run `python schedule.py` with the sibling rendering study in place. It reads both CSVs, checks the quality gate, uses integer nanoseconds and compares both solvers with enumeration of all 2,187 seven-phase paths for multiple caps and penalties on each sequence. It prints the full CSV to standard output.

Time mixed pipelines directly. Compare an early switch with the original [on-GPU selector](../../rendering/visibility-reuse-gpu/) on new camera paths, including prediction, barriers and cold caches. Test whether a margin computed from previous timing variation helps avoid missed deadlines.
