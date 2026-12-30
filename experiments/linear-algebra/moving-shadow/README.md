# A moving edge defeats low rank in fixed coordinates

Imagine a hard shadow sweeping one sample to the right on each frame. At position $i$ and time $j$, visibility is $V_{ij}=1$ if $i\geq j$ and zero otherwise. One parameter describes the motion. How much rank does a fixed-coordinate representation need?

## Result

For 256 positions and 256 frames the visibility matrix is triangular with ones on the diagonal, so its rank is 256. More importantly, even approximate low rank is expensive for this example.

| Method | Measured result |
| --- | --- |
| Best rank 8 in Frobenius norm | 15.90% relative Frobenius error, peak element error 0.938 |
| Best rank 64 in Frobenius norm | 5.48% relative Frobenius error |
| First rank reaching at most 1% relative Frobenius error | 243 |
| Dyadic Haar transform along position | Exact, at most nine nonzero coefficients per column including the mean |
| Shifted coordinates | Exact, one profile on 511 possible offsets plus the known edge position in each frame |
| Analytic threshold | Exact, a single comparison given the edge position |

Run `python rank_check.py` with NumPy. [The test](rank_check.py) verifies the singular values and the truncated reconstruction errors, then reconstructs each sample from both alternative representations. [Recorded output](results/numeric.txt)

## Why it happens

The inverse of $V$ is the first-difference operator with an initial boundary value. Its tridiagonal Gram matrix yields singular values for $V$ of

$$
\sigma_k=\frac{1}{2\sin((2k-1)\pi/(4N+2))},\qquad 1\leq k\leq N.
$$

The optimal rank-$r$ relative Frobenius error is the square root of discarded squared singular values divided by the total squared sum under the same root. This spectrum decays slowly. A Haar wavelet sees a single edge in at most one interval per level. Changing variables to $i-j$ makes the step stationary.

## Takeaway

Model motion or a known discontinuity before compressing the residual. In lighting, try tracking emitter coordinates and separating visibility from the smooth material response. A shadow with many moving blockers may have no cheap alignment. Measure tracking overhead, sparse indices, storage, reconstruction and errors at disocclusions. Coefficient counts alone cannot settle those costs.

[Shifted proper orthogonal decomposition](https://arxiv.org/abs/1512.01985) addresses moving phenomena with changes of coordinates. [All-Frequency Shadows](https://graphics.stanford.edu/papers/allfreq/) uses wavelet sparsity with precomputed light transport. This toy problem isolates the representation issue.
