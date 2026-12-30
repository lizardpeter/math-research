# When do projected shadows need any samples?

**With three overlapping triangles, integrating just the visible boundary took 1,346.9 ns per receiver.** Clipping the light into visible pieces took 2,177.1 ns. Both tracked the independent reference to roundoff on these views. A 4×4 sampler that integrated each individual blocker and estimated the overlap took 1,328.3 ns, almost the same time as the boundary method, yet left **22.34% RMS error**.

A different answer emerged on four disjoint shadows. The sum over intersections needed only five terms, including the light itself. It beat boundary integration in all five launches. With seven overlapping triangles that same approach became the slowest analytic method by a large margin. **How many shadows overlap matters as well as how many objects cast them.**

[Geometry and estimators](lighting.hpp) · [Independent checks](oracle.hpp) · [Timed loop](bench.cpp) · [Reader and runner](bench.py) · [All measurements](results/) · [Earlier rectangle study](../panel-control/)

## Three ways to integrate the same light

Median ns per estimate on one i7-6700K CPU thread. Each call projects the 3D triangles anew. The last column counts the mean number of polygons submitted to the alternating sum, including the starting panel or texture cells. A polygon with three vertices can still have zero area.

| Scene | Triangles | Clip visible pieces | Visible boundary | Alternating sum | Mean terms |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Blade](results/blade.csv) | 1 | 493.4 | 508.0 | **451.6** | 2.0 |
| [Mirrored blade](results/reverse.csv) | 1 | 484.7 | 501.4 | **454.2** | 2.0 |
| [Overlapping](results/overlap.csv) | 3 | 2,177.1 | **1,346.9** | 1,810.8 | 8.0 |
| [Shared edge](results/mesh.csv) | 2 | 1,392.4 | 1,809.9 | **659.7** | 3.5 |
| [Disjoint](results/scattered.csv) | 4 | 2,809.7 | 1,347.2 | **1,105.9** | 5.0 |
| [Narrow overlap](results/sliver.csv) | 2 | 1,280.7 | **747.6** | 777.3 | 4.0 |
| [Crowded](results/crowd.csv) | 7 | 5,717.2 | **5,034.0** | 16,841.0 | 63.4 |
| [Four texture cells](results/texture.csv) | 3 | **3,680.0** | 3,727.8 | 6,018.6 | 27.0 |
| [Fully blocked](results/dark.csv) | 1 | **134.9** | 177.1 | 378.5 | 2.0 |

The leading analytic method in each row beat each other analytic method in all five paired launches. On the disjoint case the alternating sum saved 60.64% over clipping and 17.91% over the boundary. On the crowded case the boundary saved 70.11% over the alternating sum. The textured panel nearly erased the boundary advantage on the very same three moving blockers. Clipping won by just 1.28%. These are implementation comparisons on small generated inputs.

### Why a boundary integral works

Let $u,v$ be panel coordinates relative to the receiver and $Z=0.55$ the gap between parallel planes. With unit emission the diffuse geometric integrand is $g=Z^2/(Z^2+u^2+v^2)^2$. The planar vector field

$$
F=\frac{(u,v)}{2(Z^2+u^2+v^2)}
$$

has divergence $g$. The outward flux through a counterclockwise edge from $a$ to $b$ equals

$$
\frac{\det(a,b)}{2h}\operatorname{atan2}(h,Z^2+a\cdot b),
\qquad h^2=Z^2\|b-a\|^2+\det(a,b)^2.
$$

This follows by integrating the reciprocal quadratic along the segment. A zero-length edge contributes zero. Each constant texture cell scales its own flux by its emission.

- **Clip.** Start with a panel rectangle. Split the remaining inside fragment at each of the three half-planes of a triangle. Its outside fragments are disjoint up to their edges. Pass them to the next blocker and discard the covered interior.
- **Contour.** For each oriented edge, find the parameter ranges covered by other triangles. Sort and merge the intervals. Add unblocked parts of the panel and subtract exposed parts of triangle edges inside it. Internal fragment edges never need integration. Near-coincident supporting lines trigger clipping to resolve ownership. All 24 shared-edge views used this fallback, which charges both the failed attempt and clipping.
- **Subsets.** Expand visibility as $\prod_i (1-I_i)$ where $I_i$ denotes coverage by shadow $i$. Integrate the polygon intersection at each visited subset, alternating signs and skipping descendants of empty intersections. The number of terms can reach $2^n$ per cell. Roundoff cancellation is another reason to test dense cases separately.

## What can sampling buy at the same time budget?

Take the largest tested grid side for each estimator that fits a **1,000 ns median cost ceiling**. Entries show side, measured ns and RMS as a percentage of that view's unblocked irradiance. Each cell in an $n\times n$ grid gets one jittered sample. A dash means even the smallest tested grid missed the ceiling. These are measured menu choices, with no interpolation between sample counts. A ceiling on a median does not guarantee a deadline.

| Case | Plain grid | Unblocked control | Largest blocker | Individual blockers | Local overlap | Fastest analytic if affordable |
| --- | --- | --- | --- | --- | --- | --- |
| Narrow overlap | 6 / 698 / 8.29% | 4 / 502 / 18.80% | 4 / 940 / 13.94% | 4 / 947 / 5.87% | 4 / 985 / **1.45%** | Boundary, 748 ns |
| Disjoint | 4 / 561 / 17.25% | 4 / 699 / **8.76%** | 2 / 759 / 19.28% | — | — | — |
| Crowded | 4 / 721 / **7.83%** | 4 / 878 / 16.42% | 2 / 799 / 36.92% | — | — | — |
| Textured | 6 / 848 / **8.63%** | 2 / 754 / 68.85% | — | — | — | — |

The reader also reports the 500 ns ceiling and a ceiling set separately to each scene's fastest analytic method. The tested sample counts are coarser for controls than for the plain grid. For example, the next plain grid on disjoint shadows, 6×6, takes 1,101 ns for 8.41% RMS. Changing the budget by 11% makes the apparent advantage of the unblocked control much smaller. No estimator was selected on a new machine from these times.

The controls add an analytic integral to a sampled residual. `clear` uses the unblocked light. `one` subtracts the largest projected triangle by area before clipping to the panel. `sum` subtracts every individual occlusion. If a point lies under $k$ shadows, the last predictor is $1-k$ and the correction is $\max(0,k-1)$. This predictor can be negative. Clamping either the predictor or the final estimate changes the problem.

**Sample only where the predictor can be wrong.** `local` bounds each triangle, intersects every pair of boxes, clips those intersections to the panel and surrounds their union by one rectangle. It integrates the same predictor as `sum` and samples the correction only inside this rectangle, weighted by its area. An empty rectangle eliminates sampling. At a fixed 4×4 grid on the narrow overlap, the rectangle covered 7.19% of the light on average. RMS fell from 5.87% to 1.45%. Boundary integration still finished sooner and eliminated sampling error. On the crowded fixture the rectangle covered 77.66%. A local 4×4 control cost 4,272 ns for 28.97% RMS versus 721 ns for 7.83% on the plain grid. A single local sample even produced a peak absolute error exceeding 15 times the unblocked integral.

On the disjoint and shared-edge controls, `sum` also had effectively zero error. With a single sample it took 1,057 and 627 ns respectively. The residual vanishes by construction on those fixtures. One observed zero residual cannot certify disjointness in a new scene.

## Verification, uncertainty and reproduction

- Each scene has 24 views covering eight motion phases and three receiver offsets. All vertex heights lie strictly between receiver and panel. Blockers are opaque and two-sided. Texture gain is constant within each quadrant. The input is the short list of potential blockers. Scene traversal, material scattering beyond this diffuse kernel and GPU execution are outside the test.
- [The reference](oracle.hpp) checks projected point containment against 512 independent 3D segment queries per triangle and view. It cuts vertical slabs at edge intersections, merges covered spans, integrates in $y$ using an antiderivative and uses subdivided 16-point Gauss quadrature in $x$. This shares the projected vertices but uses no edge fluxes. Additional checks cover single-triangle integrals and 2,048 points per view for overlap support. Across [216 views](results/checks.csv) the largest absolute difference for the three analytic methods was below $5.4\times10^{-15}$. This is empirical agreement in double precision. General degenerate geometry and floating-point robustness remain open.
- Each timing covers 288 estimates, including projection, predictor construction, random sampling when used and result stores. Inputs are shuffled repetitions of 24 small scenes. Scene generation, verification, output reduction and I/O are outside the timer. Report the median of five launch medians, each over 20 seed blocks after two warm-ups. Scene and method order vary by launch. All five launches must reproduce each block's error statistics. The archive contains 28,800 block times in ns before division by 288.
- Each method and scene contributes 5,760 estimates to the error summary. Repeated timing launches do not create new accuracy samples. The 4×4 narrow-overlap `sum` bias was +0.124 ± 0.106 percentage points and crowded `local` was −0.796 ± 0.717. These two intervals missed zero. An [extra run](bias.cpp) using [128 fresh seed blocks](results/bias.csv) of 576 estimates each measured −0.025 ± 0.042 and +0.133 ± 0.218 respectively. The narrow-overlap local RMS was 1.46% and crowded local RMS was 29.72% on that repeat. Intervals use the mean of block biases plus or minus a nominal two-sided 95% Student multiplier times the standard error. They describe sample variation on these views, with no multiple-comparison adjustment. They give no guarantee about new scenes.
- Use `python bench.py --detail` to inspect the archive. Use `python bench.py --run fresh` from a Windows x64 MSVC developer prompt to build, run checks and collect a new directory. The recorded build used MSVC 19.44 with `/O2 /fp:precise /arch:AVX2`. This scalar algorithm uses a small warm working set. Enabling AVX2 does not establish vector occupancy. Hardware cache, bandwidth, branch and stall counters were unavailable.

**Next experiment.** Build connected components of overlapping projected bounds, then choose the alternating sum for small components and exposed edges for dense ones. Charge for the graph, include false overlaps from long thin triangles and compare with a fixed boundary solver. Two distant dense clusters could also use separate residual rectangles to avoid sampling empty space between them.
