# A connected chain can still be cheap to integrate

**Seven shadow triangles form one connected chain, yet only six pairs overlap and no triple can overlap.** Testing that condition reduced analytic lighting time from 3,133 to 2,007 ns per receiver compared with choosing by component size. The fastest implementation for that scene skipped the component decision altogether and took 1,957 ns. It became nearly six times as expensive as boundary integration with seven densely overlapping triangles.

In a different scene, all 21 pairs of bounding boxes overlapped while the seven thin shadows were completely separate. Paying for a more precise geometric test helped there and hurt on genuinely dense shadows.

[Graph and solvers](groups.hpp) · [Timed loop and checks](groups.cpp) · [Independent reference](../triangle-light/oracle.hpp) · [All nine methods](results/timings.csv) · [Graph counts and errors](results/check.csv)

## The condition that matters

Project each opaque triangle onto the light for the current receiver. Make a vertex per remaining triangle and connect pairs whose projected boxes intersect. Reject a box entirely outside the panel. One refinement checks the edges of both triangles for a separating line. It requires all three vertices of the other triangle to lie strictly outside with a signed determinant below $-10^{-12}$. Uncertain contacts remain connected.

Any common intersection of three shadows implies all three pairwise overlaps. **Without a three-cycle in the graph, at most two shadows cover any point.** This is sufficient even if the graph has a longer cycle or a single large connected component. If $L$ integrates the light over a region and $T_i$ denotes each shadow, visibility in that case is exactly

$$
L(P)-\sum_i L(P\cap T_i)+\sum_{ij\in E} L(P\cap T_i\cap T_j).
$$

False edges may cause empty intersection work. A three-cycle need not have a common intersection. We treat its presence as a reason to consider the boundary solver. For separate components the occluded regions do not overlap, so we subtract their occluded integrals independently from the whole panel. Repeating this per constant-emission cell handles the textured cases.

## Measured comparisons

One i7-6700K thread, median ns per evaluation including fresh projection, graph construction wherever used, decisions and result stores. The earlier [boundary solver](../triangle-light/) integrates only exposed edges. The earlier subset solver clips the panel to every visited set of triangles with alternating signs.

- **Inside** starts a subset directly from the projected triangle when it is wholly inside the cell. It skips graph construction. This controls for a cheaper first clip.
- **Prune** adds bounding boxes and skips subsets unless every pair is connected. It always uses the alternating sum.
- **Parts** integrates components larger than two by their visible boundary and uses the pruned sum elsewhere. **Cycle** instead requires a three-cycle to switch.
- **Refine** adds separating-line checks to Cycle. The archive also includes separating-line checks with the size rule (`tight`) and clipping visible fragments from the earlier study.

| Scene | Boundary | Earlier subsets | Inside | Prune | Parts | Cycle | Refine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Four separate | 1,331 | 1,102 | 860 | **678** | 691 | 691 | 696 |
| Three overlapping | **1,293** | 1,824 | 1,626 | 1,659 | 1,355 | 1,365 | 1,414 |
| Shared edge | 1,797 | 651 | **455** | 476 | 485 | 486 | 506 |
| Seven in a chain | 3,036 | 4,176 | 3,640 | **1,957** | 3,133 | 2,007 | 2,118 |
| Three pairs and one single | 2,757 | 2,821 | 2,322 | **1,464** | 1,474 | 1,476 | 1,545 |
| Dense four plus three singles | 2,892 | 5,335 | 4,864 | 2,827 | 2,148 | **2,082** | 2,219 |
| Same with four emission cells | 6,883 | 12,441 | 12,454 | 8,067 | 5,862 | **5,852** | 5,998 |
| Thin diagonal triangles | 2,370 | 1,887 | 1,399 | 1,495 | 2,508 | 2,499 | **1,160** |
| Crowded | **4,967** | 16,990 | 16,743 | 16,647 | 5,083 | 5,156 | 5,744 |
| Dense seven | **3,526** | 21,438 | 20,639 | 20,740 | 3,649 | 3,655 | 4,182 |

- On the chain, Cycle saved **35.95% over Parts** and **33.90% over Boundary**. The pooled p95 of the 192-evaluation block means fell from 3,907 ns with Parts to 2,377 ns with Cycle. Prune still saved the cost of deciding.
- The mixed scene actually used both solvers in each evaluation. Cycle saved 28.00% over Boundary and 26.34% over Prune. With textured emission its saving over Boundary fell to 14.98%.
- On needles, Refine removed all 21 false edges. It saved 53.59% against Cycle and 17.09% against Inside. On dense seven, refinement removed zero edges and added 14.44% to Cycle. Cycle itself took 3.65% more than Boundary there, with p95 rising from 3,849 to 4,514 ns.
- All preceding differences held in five paired launches. On the crowded control, Cycle cost 3.80% more than Boundary but won one launch. Inspect the full archive for the textured three, narrow overlap and partly off-panel controls.

## Checks and limits

Each of 13 scenes has 24 views. The [reference](../triangle-light/oracle.hpp) checks projected containment against 512 segment tests per triangle and view. Vertical slab integration with Gaussian quadrature independently checks each integral. Across all nine methods the worst absolute error was $6.22\times10^{-15}$ or less. The graph audit clips every pair to the panel and checks excluded intersections and component membership. The false-edge diagnostic treats areas at or below $10^{-12}$ as zero. This tolerance is used for reporting and checks, never to drop edges at runtime. Near-collinear boundary cases can invoke the earlier clipping fallback.

Run `python bench.py --detail` to inspect stored results. Use a Windows x64 MSVC developer prompt and `python bench.py --check-only` or `python bench.py --run fresh` to rebuild. The recorded build used MSVC 19.44 with `/O2 /fp:precise /arch:AVX2`. All methods use scalar double-precision geometry with bit masks for adjacency. No SIMD throughput inference follows from the compiler flag.

The 7,605 timed blocks have 192 shuffled evaluations each. Five launches per scene used two warm-ups and 13 measured rounds. Report medians of launch medians and nearest-rank p95 over 65 block means. Timed values are checked against clipping after the timer. The list of up to seven potential blockers is supplied. Generating candidates, larger scenes, material scattering beyond the diffuse kernel and general floating-point robustness remain open.

**Next test.** Only pay to refine boxes when projected triangles occupy a small fraction of their bounding rectangles. A wrong performance decision can change the solver, while any geometric rejection must still pass the full separating-line test.
