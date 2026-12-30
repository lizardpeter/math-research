# Open questions

These proposals have no measured speedup yet. Each has a control and a condition that could make the idea fail.

## Can a compiler choose where an expression runs?

Search equivalent expressions separately from bounded approximations. Extend the choices to per-object, per-light, per-tile and per-sample evaluation. Compare against hand-tuned specialization and a fixed-rate baseline. Require numerical or image-error checks under the actual rounding rules. Measure generated variants, GPU register use, spills, group divergence, frame-time tails and compilation cost.

A starting experiment would combine the [edge polynomial](experiments/approximation/polygon-edge/) with [spatial reuse](experiments/rendering/panel-irradiance/). To use both, bound the field error, Jacobian error multiplied by tile radius, Taylor remainder, and arithmetic error. A fit with small value error can have poor derivatives.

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
