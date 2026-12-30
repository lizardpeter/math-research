# Can a cheap analytic predictor reduce area-light noise?

**Yes, when it tracks the visible part of the light.** At 16 samples, a guessed edge reduced normalized RMS error from 15.49% to 7.87% for a nearby shadow boundary. With the shadow facing the other way the same predictor increased error from 11.89% to 22.21%. A fully blocked light is another trap. Sampling visibility alone returns zero every time. Subtracting the unoccluded integrand introduced 13.61% RMS error.

**When simple projected blockers are available, test exact integration first.** An exact rectangle sweep took 294.1 ns on a notched shadow. Concentrating samples in the uncertain band still cost 354.5 ns and left 6.44% error. General geometry may be much more expensive to project or integrate. This experiment starts with *projected masks already supplied*.

[Estimators, oracle and generator](control.cpp) · [Summary and runner](bench.py) · [All seed blocks and launch timings](results.csv) · [Underlying lighting integral](../panel-irradiance/)

## Fixed sample budget

RMS error as a percentage of the **unoccluded** irradiance at each receiver. Lower is better. The grid jitters one sample in each cell of a 4×4 partition. The fitted control uses two independent 4×2 sets. Each entry below uses 16 visibility tests per estimate.

| Projected mask | Independent uniform | Grid | Grid with unoccluded control | Grid with guessed edge | Fitted control |
| --- | ---: | ---: | ---: | ---: | ---: |
| Single edge | 25.49 | 15.49 | 12.49 | 7.87 | 13.54 |
| Steps | 23.68 | 13.74 | 13.16 | 11.71 | 13.78 |
| Notch | 22.89 | 16.54 | 16.28 | 17.56 | 15.84 |
| Grille | 26.31 | 20.08 | 16.60 | 18.18 | 16.85 |
| Reversed edge | 21.13 | 11.89 | 14.06 | 22.21 | 12.83 |
| Clear | 28.22 | 13.61 | 0 | 11.89 | 0 |
| Dark | 0 | 0 | 13.61 | 14.06 | 0 |

## What did the extra computation buy?

Times are nanoseconds per receiver on one i7-6700K thread. The final column gives the weighted error difference of the candidate relative to the grid. The weight is mean squared **fractional** error times nanoseconds. A negative difference favors the candidate. This metric estimates repeated-sampling efficiency for independent unbiased estimates. It is only a proxy for the tradeoff. The exact method's latency and availability matter even when its sampling variance is zero.

| Mask and candidate | Grid ns | Candidate ns | Candidate RMS % | Exact sweep ns | Δ MSE × ns, approximate 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Edge, guessed edge | 194.4 | 267.9 | 7.87 | 111.4 | −3.00 ± 0.07 |
| Reversed, guessed edge | 191.2 | 302.4 | 22.21 | 111.4 | +12.21 ± 0.19 |
| Steps, guessed edge | 238.7 | 351.9 | 11.71 | 419.8 | +0.31 ± 0.10 |
| Steps, uncertain band | 238.7 | 341.2 | 4.12 | 419.8 | −3.93 ± 0.07 |
| Notch, uncertain band | 222.7 | 354.5 | 6.44 | 294.1 | −4.62 ± 0.08 |
| Grille, uncertain band | 337.5 | 479.1 | 17.89 | 582.9 | +1.73 ± 0.22 |
| Grille, unoccluded control | 337.5 | 422.0 | 16.60 | 582.9 | −1.97 ± 0.16 |

The simple guessed edge receives its threshold for free. Even so, its lower error on steps failed to offset its extra cost. On the grille the band leaves almost the entire panel unresolved. Reducing that case to one sample per strip caused 44.01% RMS error. On the single edge, the band collapsed and the integral was exact in 99.7 ns with zero visibility samples. The full sweep handles either edge orientation.

## Estimators and conditions

For a uniform square panel $[-1,1]^2$ and a parallel facing receiver at offset $(a,b)$ and distance $z=0.55$, the integrand is $V(x,y)g(x,y)$ with binary visibility and

$$
g(x,y)=\frac{z^2}{((x-a)^2+(y-b)^2+z^2)^2}.
$$

The rectangular integral of $g$ follows by corner inclusion and exclusion of the primitive below, evaluated at $u=x-a$, $v=y-b$, $A=\sqrt{u^2+z^2}$ and $B=\sqrt{v^2+z^2}$. Differentiating once in each coordinate recovers $g$.

$$
F(u,v)=\tfrac12\left(\frac{u}{A}\arctan\frac{v}{A}+\frac{v}{B}\arctan\frac{u}{B}\right).
$$

- **Fixed control.** Integrate a predictor $P g$ exactly and add the sampled residual $(V-P)g$ using area weights. `clearCV` sets $P=1$. `proxyCV` predicts visibility for $x<0.08$ on every mask. The single-edge threshold is 0.123. No clamping is applied. A poor predictor can produce negative estimates.
- **Cross-fitting.** `fitCV` uses each half's visible fraction as a constant multiplier of $g$ for the other half. Conditional on the fitted weight, the other half's control residual has zero expectation under ideal independent jitter. Average both corrected estimates. `pairs` uses the same two grids without correction. On the single edge fitting improved RMS from 18.93% to 13.54%, yet the ordinary 4×4 grid was more efficient after timing.
- **Conservative band.** For a horizontal strip take the smallest left boundary $L$ among overlapping blockers, defaulting to 1. Everything left of it is clear. Take the smallest left boundary $R$ among blockers covering the strip's full height and reaching the right edge, again defaulting to 1. Everything to the right is blocked. Integrate the clear region analytically. Sample only $[L,R)$, skipping empty intervals. `band` uses one strip with up to 16 samples. `strips` and `strips4` use four strips with up to four or one sample each. This combines a visibility proof with stratification and changes the sampling domain. A guessed edge alone cannot justify discarding samples.
- **Exact sweep.** Split at blocker heights, merge overlapping blocked intervals in each slab, and sum the analytic integrals of the gaps. Sorting and integration are timed per estimate. The separate oracle partitions at all horizontal and vertical boundaries. It checks the band claims in every cell. The sweep matched its integral to $10^{-12}$ absolute error. A composite Gauss rule independently checked the primitive on two rectangles for all receivers to $10^{-11}$.

## Reproduction and uncertainty

Use `python bench.py` to print RMS, signed error and its interval, variance, worst observed error, launch ranges, tests and error weighted by time. From an x64 MSVC developer prompt on an AVX2 CPU, `python bench.py --run new.csv` compiles, checks, times and repeats the bias audit. The destination must be new.

- MSVC 14.44, Windows x64, `/O2 /arch:AVX2 /fp:precise /std:c++17`, double precision. These are scalar estimator implementations compiled for AVX2. No GPU work, cache counters or claim of eight-wide evaluation. Timing includes jitter generation, mask tests, analytic evaluation, band construction or sweep as applicable and output stores. Seed setup, input projection, error analysis and reference generation are excluded. Tests are rectangle comparisons, not hardware ray queries.
- Seven masks, 32 receiver positions, ten methods. MT19937 seeds 8731–8750 each generate 2,048 estimates, giving 40,960 per case. Shuffle seed 55211, two warm-ups. Each of five launches repeats the same seeds. The raw CSV stores each block's error once and all five times in microseconds. The reader converts to nanoseconds per estimate and takes the median of launch medians. For example the steps band ranged from 340.3 to 346.9 ns.
- Paired differences use the same seed indices, with timing medians held fixed. Intervals use Student's $t$ over 20 block means. They describe random-sampling uncertainty for the fixed fixtures and exclude timing noise, other scenes and multiple-comparison adjustment.
- **Bias audit.** Three stochastic cells had initial signed-error intervals missing zero. A separate run with 512 fresh seeds starting at 70001 and 1,048,576 estimates per cell gave mean signed errors of −0.0033% ± 0.0156% for edge `proxyCV`, −0.0095% ± 0.0334% for notch `clearCV` and −0.0406% ± 0.0825% for grille `strips4`. None repeated the initial discrepancy. The unbiasedness argument assumes ideal sampling. Finite tests cannot prove it.

**Next test.** Build bounds from projected triangles and include the projection cost. Compare against exact clipping and a stratified sampler with equal wall time. Test both orientations, textured emitters and animated blockers. Preserve the direct method wherever a geometric proof is unavailable.
