# Conservative depth tests on sloped surfaces

Can we skip a block of shadow comparisons with a proof that every sample gives the same answer? The conventional baseline stores minimum and maximum depth. An alternative stores a plane and the smallest and largest deviations from that plane.

## The predicate

Depth increases away from the light. A texel is lit when stored depth $S$ is at least receiver depth $R$. The receiver is affine on the 8×8 sample grid. The test classifies an entire tile as lit, shadowed or unknown.

* **Min/max.** Bound $S-R$ by $[S_{min}-R_{max},S_{max}-R_{min}]$.
* **Plane.** Fit $P$ through three stored corner depths and measure $e=S-P$ at all texels. Bound $S-R$ by the range of $P-R$ plus $[e_{min},e_{max}]$. The affine part reaches its extrema at corners.
* **Both.** Intersect the two valid intervals.

If the lower endpoint is at least zero, all samples are lit. If the upper endpoint is negative, all are shadowed. Otherwise keep the original comparison loop. The plane predicts depth, and the residual range accounts for every prediction error. The proof does not depend on the quality of the fit.

## Results

Each row contains 4,096 synthetic tiles. Uniform counts how many tiles have a unanimous result under exhaustive comparison. The other columns count the tiles each test proved uniform.

| Fixture | Uniform | Min/max | Plane | Both |
| --- | ---: | ---: | ---: | ---: |
| Flat with small noise | 3,870 | 3,870 | 3,523 | 3,870 |
| Parallel ramps with small noise | 3,870 | 92 | 3,523 | 3,523 |
| Unrelated slopes | 1,376 | 478 | 1,209 | 1,235 |
| A depth step | 2,280 | 88 | 1,210 | 1,227 |
| Rough depth | 1,425 | 8 | 90 | 98 |
| Exact equality | 4,096 | 5 | 4,096 | 4,096 |

The tests made zero incorrect classifications across 24,576 tiles. On flat tiles the plane fit amplifies corner noise. On rough depth both bounds can be too wide to help. [Recorded output](results/numeric.txt)

## Reproduce and extend

Run `python depth_check.py` with NumPy. [The test](depth_check.py) uses PCG64 seed 1729. It scales the plane by seven to eliminate fractions. The selected ranges fit in signed 64-bit arithmetic. It checks containment of the brute-force difference interval as well as every non-unknown decision.

The [CPU and GPU follow-up](../../hardware/shadow-packets/) folds the plane intercept into the two residual extrema, storing two slopes and two extrema. It compares the plane and min/max tests, including build times and the number of groups able to skip the filter. The joint test and incremental updates remain [open experiments](../../../TODO.md#experiment-8).

Real filters may sample between texel centers. Include the entire bilinear footprint, the receiver reference used for each contributing texel, slope bias, quantization, border handling and every possible filter radius. Reversed depth changes the inequalities. Unknown coverage always requires the original path. The experiment covers point comparisons on the stated grid.

For context, [Shadow Algorithms for Real-time Rendering](https://michael-schwarz.com/research/publ/files/shadowcourse-eg10.pdf) covers hierarchical depth ranges. [Microsoft's shadow-map overview](https://learn.microsoft.com/en-us/windows/win32/dxtecharts/common-techniques-to-improve-shadow-depth-maps) explains slope-dependent bias.
