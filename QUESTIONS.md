# Open questions

These questions build on the [recorded experiments](README.md#experiments). The [backlog](TODO.md) tracks which comparisons are complete and what to try next.

## Can a search find a better memory layout?

The [shadow layout study](experiments/hardware/shadow-packets/LAYOUT.md) found a large gain for sparse GPU work when the shader could read four consecutive samples from one tile. The same change helped much less when every lane needed data. The useful design question is which layout, instruction sequence and assignment of lanes work together on a given device.

Start with an offline search. Treat the producer and consumer as a pair. A packed representation has a different cost when a previous pass can write it directly than when an extra pass must convert a texture. Generate a small set of equivalent candidates first. Expand the search only where measurements separate them.

| Choice | Candidate variations | Control |
| --- | --- | --- |
| Storage | Field order, alignment, padding, block size, lossless packing | Same values, access order and output |
| Execution | SIMD across queries or samples, workgroup dimensions, grouping by unresolved mask | Same logical work, including any reordering cost |
| Code generation | Load width, loop unrolling, independent accumulators, register lifetimes | Same physical layout and numerical contract |
| Arithmetic | Equality-preserving rewrites, separately tested bounded approximations | Exact comparison or a declared error limit |

First discard incorrect implementations and duplicates in compiled code. Time the survivors with realistic reuse, changed data and fallback distributions. Keep candidates that improve the tradeoff among total latency, slow frames, memory footprint and error. An implementation is dominated if another is at least as good on every selected measure and better on one.

Check the chosen variant on workloads excluded from tuning. Compare it with the strongest hand-tuned implementation, the best fixed choice over the training set and the cost of choosing at runtime. Record device, driver, compiler flags, variant identity and input layout with each result. Retune or use a validated default when assumptions change. Prefer the simpler fixed implementation if a runtime selector cannot recover its own cost.

## Can a compiler choose where an expression runs?

Search equivalent expressions separately from bounded approximations. Extend the choices to per-object, per-light, per-tile and per-sample evaluation. Compare against hand-tuned specialization and a fixed-rate baseline. Require numerical or image-error checks under the actual rounding rules. Measure generated variants, GPU register use, spills, group divergence, frame-time tails and compilation cost.

The [panel grid](experiments/rendering/panel-grid-gpu/) combined an [edge polynomial](experiments/approximation/polygon-edge/) with bilinear reconstruction. The [moving visibility experiment](experiments/rendering/visibility-reuse-gpu/) added GPU selection. An open alternative uses the [spatial Jacobian](experiments/rendering/panel-irradiance/). Bound field error, Jacobian error multiplied by tile radius, Taylor remainder and arithmetic error together. A fit with small value error can have poor derivatives.

[Spire](https://graphics.cs.cmu.edu/projects/spire/) explores shading choices including evaluation frequency. [MegaLibm](https://blog.sigplan.org/2024/06/03/a-dsl-for-implementing-math-functions/) explores the implementation of numerical functions.

## When can a spatial decision be reused?

If two shapes have a conservative separation margin $s>0$ and a proven upper bound $v>0$ on their closing speed, they remain separated for $0\leq t<s/v$. Account for rotation and deformation. Schedule a new check by expiry and invalidate immediately on unmodeled changes. Compare against a conventional broad phase on dense and sparse workloads. Count invalidations, queue overhead and worst-tick time, and check every rejection against exhaustive replay.

The underlying idea comes from [kinetic data structures](https://graphics.stanford.edu/~drussel/unstructured/Kinetic_data_structures_doc/Kinetic_data_structures/Kinetic_data_structures/Chapter_main.html).

## Does moving to the right coordinates beat a larger model?

Extend the [moving-edge test](experiments/linear-algebra/moving-shadow/) to two crossing fronts with unknown velocities, missing observations and sudden appearance. Compare fixed-coordinate SVD, Haar, shifted bases and direct feature tracking at equal byte budgets. Include motion estimation and the cost of identifying regions without correspondence.

## Can a cheap predictor reduce the cost of integration?

For a costly integrand $f$ and inexpensive $g$ with a known integral, sample the residual $f-g$ and add back the integral of $g$. Try this on area lights with partial visibility and on unrelated numerical quadrature problems. Compare error per millisecond against sampling $f$ directly. Weak correlation or an expensive predictor can erase the gain. For randomized tests, include repeated independent seeds and uncertainty intervals.

## Can a scheduler spend a fixed error budget where it saves the most time?

Build a small measured menu of exact and approximate methods per work group. Minimize total time subject to an explicit error allowance and a limit on the number of active variants. Compare a fixed policy, a greedy cost-per-error rule, and a small dynamic program. Check whether switching costs, correlated errors, and memory contention invalidate the predicted savings.
