# Research backlog

**Next decision.** Repeat the GPU comparisons on a second architecture before choosing portable defaults. The current Vulkan device inventory exposes only a GTX 970. [Engine findings](reports/engine-experiments.md) · [Paired comparisons](reports/engine-comparisons.md) · [Earlier research log](reports/2026-12-30.md)

Checked items link to reproducible findings. Open items are proposed tests. A negative result closes a task when the evidence and limitations are recorded. [Study template](STUDY.md) · [Research questions](QUESTIONS.md)

## Experiment 8

**Measure the cost of building once and querying many times.** The starting fixture is the scattered 32 MiB slope case from [Experiment 7](experiments/hardware/shadow-packets/). The simple cost model predicts a first win at two batches on the GTX 970 and three on the i7-6700K with data already laid out. The [measured sequences](experiments/hardware/shadow-reuse/) confirmed both predictions on this fixture. GPU conversion moved the first tested win to four batches with a fused build.

### First comparison

- [x] Keep the existing result files intact. Start from the [harness](experiments/hardware/shadow-packets/packets.cpp) and [shaders](experiments/hardware/shadow-packets/packets.slang). Replay the original controls before adding new methods.
- [x] Hold the depth array fixed for 1, 2, 3, 4, 8 and 16 batches of 131,072 queries. Change receiver positions or planes each batch. Give every method the same sequence and retain the answers for independent checking.
- [x] Compare the fastest direct path with a full rebuild per batch, one build reused across batches, and reuse with packing charged. Start all end-to-end comparisons from the same input representation. Give the direct paths the same opportunity to amortize conversion.
- [x] Time the entire sequence in one interval. Include allocation if incurred per sequence, conversion, classification, summary writes, barriers, dispatches, fallback and any sorting or scatter back to original order. Keep the timing of individual stages separate from the total.
- [x] Check every integer answer against direct enumeration. Change a single depth value at a time, including a fitted corner, and force a query that depends on it. Reject any stale answer or incorrect early exit.
- [x] Save paired launch data, per-sequence median and p95, buffer sizes and the first measured winning batch count. Compare actual totals to the [estimate](experiments/hardware/shadow-packets/LAYOUT.md#when-might-a-rebuild-pay-for-itself). Record where the estimate fails.

### Stress the winner

- [x] [Profile conversion, construction, barriers and queries](experiments/hardware/shadow-stages/) in separate GPU trials. Measure live buffer allocations and identify the limits of the barrier timings.
- [x] Repeat on grouped, scattered and rough depth at 32 MiB.
- [x] [Vary the fraction and placement of unresolved queries](experiments/hardware/reuse-masks/) with both sizes, new seeds and complete CPU and GPU sequences.
- [x] [Update moving and disappearing occluders](experiments/hardware/shadow-updates/) at 0%, 1%, 5%, 25%, 50% and 100%, plus a fine sweep at high change. Detect state transitions on the GPU from exact flags.
- [x] [Test query-only depth with changing subsets of taps](experiments/geometry/masked-depth/). Count passing taps with a split proof and compare against direct reconstruction.
- [x] [Generate change flags and coverage from moving rectangles](experiments/geometry/weighted-motion/). Charge for invalidation and test overlapping blockers and unequal tap weights.
- [x] [Include binning from unassigned rectangles](experiments/geometry/layer-updates/) with arbitrary overlap up to the object capacity. Check changing base depth and coverage separately.
- [x] [Compare min/max, three planes and their intersection](experiments/geometry/paired-bounds/). Measure total time and account for storage and logical reads with and without packing.
- [x] [Test robust fits and the first receiver](experiments/geometry/receiver-plane/) on new outlier distributions, changing slopes and abrupt jumps. Charge for construction.
- [x] [Answer while building and update during fallback](experiments/geometry/refresh-on-fallback/). Charge for detection, writes, barriers and every later query.
- [x] [Compare two stored directions and delayed replacement](experiments/geometry/slope-chords/). Charge reads and writes, test compact records, weighted bounds and integer thresholds.
- [x] [Test depth textures](experiments/hardware/depth-textures/) with overlapping footprints, partial coverage, bilinear comparisons, slope bias, near and far limits, atlas borders and three filter widths in separate dispatches. Bound the entire possible final filter or evaluate the reference path.
- [x] [Vary query order and distance](experiments/hardware/texture-order/) while holding the filter and answer distribution fixed. Separate grouping from address locality.
- [x] [Charge for binning queries](experiments/hardware/texture-bins/) with duplicate or empty cells and restoring the original order. Compare with direct and proof-only controls.
- [x] [Compare a complete soft-shadow pass](experiments/rendering/shadow-frame/) against its strongest tested direct implementation on held-out camera paths. Record whole-frame times, slowest phases and image differences per device and driver.

**Decision rule.** Retain an exact fast path only for regimes with zero incorrect classifications and repeatable total-time savings after setup. Flag any tail regression. If an inexpensive selector cannot reliably identify a winning regime, keep direct filtering as the default. A speedup on a prepacked buffer alone is insufficient for an engine recommendation.

## Automated layout and shader search

**Start small.** Use the shadow test as the first workload. [Search design and controls](QUESTIONS.md#can-a-search-find-a-better-memory-layout)

- [x] [Compare one, two, four and eight consecutive samples](experiments/hardware/layout-search/) with independent load width, accumulation, unrolling and selected workgroup sizes. All normalized SPIR-V hashes differed. Native instruction identity remains unknown.
- [x] [Shift just the depth descriptor](experiments/hardware/layout-search/#change-just-the-starting-offset) by 0, 16 and 32 bytes. Rotate buffer slots, check every answer and compare with an aligned-sector model.
- [x] [Test CPU SIMD across queries and samples](experiments/hardware/simd-fallback/) with two mask-based switches and an assembly audit.
- [x] [Compare workgroup size, lane assignment and compaction](experiments/hardware/gpu-fallback/) including a global queue, indirect dispatch, restoring order and a second set of inputs.
- [x] [Sweep alignment, padding, blocking, traversal order and precision](experiments/hardware/residual-packets/). Keep exact integer variants separate from lossy compression and approximations with error budgets.
- [x] [Record CPU vector instructions and spills](experiments/hardware/vector-pressure/), [GPU registers and subgroup participation](experiments/hardware/residual-packets/), and [inventory profiling access](experiments/hardware/vector-pressure/#hardware-evidence-and-blockers). No per-kernel cache, DRAM, stall or occupancy measurements were obtained.
- [x] [Select one fixed shader](experiments/hardware/layout-search/) and compare against a hand-tuned control, the best fixed choice in hindsight and direct controls on unseen fixtures. Include offline tuning time and binary size.
- [ ] Repeat selection and alignment tests on a different GPU architecture. Include conversion and test runtime fallback decisions. [Blocked by a single available Vulkan adapter](experiments/hardware/vector-pressure/#hardware-evidence-and-blockers).
- [x] [Search algebraic rewrites, common subexpressions and minimax fits](experiments/approximation/panel-algebra/). Check compiled numerical error, register counts and actual GPU latency.
- [x] [Repeat the computation-frequency comparison](experiments/rendering/repriced-shading/) using the faster arithmetic in direct and adaptive shaders.

- [x] [Test adaptive depth production](experiments/hardware/predicted-layout/). Measure a producer that writes the selected [slot order](experiments/hardware/lane-permutation/) directly. Test abrupt reversals, random masks and the cost of stale predictions.
- [x] [Measure arrival latency](experiments/hardware/receiver-arrivals/). Test the [ready receiver schedules](experiments/hardware/residual-sequences/BATCHES.md) with actual arrival order, sparse tile matches, staging, scatter and a latency limit.

## Engine research series

- [x] [Skinning eight characters at a time](experiments/engine/character-simd/). Compare SIMD across characters with independent skeleton traversal. Charge packing and skinning.
- [x] [Choosing a ray order for SIMD traversal](experiments/engine/ray-order/). Measure ray sorting, traversal and restoration of pixel order.
- [x] [Entity movement and stable IDs](experiments/engine/entity-migration/). Compare record and component layouts with structural changes and sparse access.
- [x] [Conservative visibility for mesh groups](experiments/engine/mesh-visibility/). Test conservative mesh visibility and triangle order with depth ties and vertex reuse.
- [x] [Lighting eight samples per cluster](experiments/engine/cluster-fields/). Include cluster updates and omissions in a light record layout comparison.
- [x] [Choosing compiled expressions from an equality search](experiments/hardware/curve-search/). Measure equality saturation candidates against a compiled arithmetic baseline.
- [x] [When a matrix traversal should switch](experiments/engine/transpose-choice/). Select a traversal with a measured working-set crossover, including decision cost.
- [x] [Bounding temporal predictions for moving samples](experiments/engine/bounded-prediction/). Reuse predictions inside a checked error budget and stress abrupt changes.
- [x] [Fusing box filters and detail reconstruction](experiments/hardware/blur-fusion/). Fuse passes with a shared intermediate and measure the full pipeline.
- [x] [Splitting one job across AVX2 and Vulkan](experiments/hardware/heterogeneous-split/). Split a common workload across CPU and GPU with transfers and joining charged.
- [x] [When to turn a predictor off](experiments/engine/motion-guard/). Test a motion guard against scattered jumps and adversarial sampling in the bounded predictor.
- [x] [Bounded temporal lighting on the GPU](experiments/hardware/temporal-field/). Test temporal lighting prediction on the GPU with packed history and an RGB error budget.
- [x] [Lighting in a moving coordinate system](experiments/hardware/relative-lights/). Measure relative motion and partial invalidation using actual light records on the GPU.

- [x] [Share refreshes across four GPU lanes](experiments/hardware/temporal-field/lanes/). Sweep light count and scattered changes at the eight-request limit.
- [x] [Test one ordered partial sum](experiments/hardware/relative-lights/prefix/). Change which lights move while preserving the set of inputs across reorderings.

**Follow-up questions for 67 and 68.** Do two lanes per sample cover the nine-to-sixteen request gap efficiently? Does grouping lights by motion pay after constructing the order, updating visibility and invalidating moved slots? A second GPU architecture is still needed to check portability.

## Workloads tested

The area links go to the corresponding studies. Each timing applies to its own workload and hardware.

| Area | First comparison | Include in the cost or correctness check |
| --- | --- | --- |
| [Lighting](experiments/engine/cluster-fields/) | Complete light records vs separate arrays for fields read together | Cluster list traversal, animated updates, missing lights |
| [Geometry](experiments/engine/mesh-visibility/) | Original triangle order vs spatially grouped mesh data | Reordering, vertex reuse, conservative visibility and depth ties |
| [Shadows](experiments/rendering/shadow-frame/) | Direct texture filtering vs summaries updated only where needed | The full [Experiment 8](#experiment-8) sequence |
| [Physics](experiments/geometry/motion-outliers/) | Scalar pairs vs SIMD batches and separation bounds with expiry times | Invalidation after motion changes, missed contacts, worst tick |
| [Animation](experiments/engine/character-simd/) | Per-bone transforms vs SIMD across characters sharing a skeleton | Hierarchy dependencies, packing, skinning and pose error |
| [Ray tracing](experiments/engine/ray-order/) | Original ray order vs direction or spatial grouping | Sorting, traversal coherence, restoring pixel order |
| [Entity systems](experiments/engine/entity-migration/) | Per-entity records vs contiguous component blocks | Iteration time, structural changes, sparse access and synchronization |

## Independent research tracks

- [x] **Adaptive shading.** [Test continuous depth, colored emitters, normal detail and moving highlights](experiments/rendering/curved-reuse/). Measure mean and slowest phase. Use exact geometric decisions and direct fallback.
- [x] [Test directional two-point interpolation](experiments/rendering/directional-reuse/) under changing curvature against both fixed axes, four corners and direct shading.
- [x] **Low-rank representations.** [Compare shifted SVD, wavelets, runs and learned templates](experiments/linear-algebra/crossing-shadows/) with missing observations and equal byte budgets.
- [x] [Limit reconstruction to past samples and current observations](experiments/linear-algebra/online-shadows/). Compare false visibility, confidence corrections and worst frames.
- [x] [Separate motion into independent regions](experiments/linear-algebra/piecewise-motion/) with a cost per boundary. Test retaining a second motion after evidence disappears.
- [x] [Search for the split and vary gap length](experiments/linear-algebra/piecewise-motion/BOUNDARIES.md) with matched fixed controls and the cost of searching.
- [x] **Geometric proofs over time.** [Check pair and grid expiry](experiments/geometry/motion-expiry/) against exhaustive replay. Include forced teleports and shared motion.
- [x] [Compare staggered updates, a dynamic tree and AVX2 exception scans](experiments/geometry/motion-outliers/). Include migrations, jumps, exact contacts, startup and peak ticks.
- [x] [Test an adaptive exception budget](experiments/geometry/adaptive-exceptions/) on larger populations, unequal extents and sudden changes in the fast group.
- [x] **Control variates.** [Measure variance, bias and cost](experiments/rendering/panel-control/) with partial visibility, a reversed predictor and a rectangle sweep.
- [x] [Project triangle blockers and construct predictors](experiments/rendering/triangle-light/). Compare against three analytic methods under common time ceilings.
- [x] [Group shadows by intersecting bounds](experiments/rendering/shadow-groups/) and test different analytic solvers per component. Include graph cost and false overlaps.
- [x] **Scheduling model.** [Replay fixed, greedy and optimized schedules](experiments/scheduling/phase-budget/) with an empirical error allowance, simulated change costs and a peak constraint.
- [x] [Measure actual mixed-pipeline execution](experiments/scheduling/live-choice/), switching, synchronization and prediction costs on unseen paths. Compare sequence and worst phase.
- [x] [Stress near-tie decisions and misaligned probes](experiments/scheduling/live-choice/STRESS.md). Compare the costs of misses and the worst phases.
- [x] [Compare seeded and fixed probe starts](experiments/scheduling/probe-cost/) on identical surfaces. Include prediction cost, a switch margin and removal of an impossible route.
- [x] [Reuse a decision across multiple frames](experiments/scheduling/probe-cost/HOLD.md). Measure the saved work, indirect command cost, stale predictions and worst phase under abrupt changes.
- [x] [Measure the cost of detecting a stale decision](experiments/scheduling/feedback/) from current fallback counts. Include switches away from direct shading.

- [ ] [Ray bounds in a full scattering loop](experiments/hardware/panel-rays/). Charge for local coordinates, ordering, visibility and accumulated radiance error. Retest threshold mixtures and diagonal rays on a second GPU.

- [ ] [Fog with shadow textures](experiments/hardware/fog-runs/). Include the real cost of visibility and the unrolled fallback. Stress density clamps and multiple volumes.
- [ ] [Smooth materials in motion](experiments/hardware/ggx-lobes/). Compare stable highlights before and after exposure on two GPU architectures. Include nearly opposed directions.

- [ ] [Routing under changing exposure](experiments/hardware/gloss-routing/). Vary list length and bright outliers. Check HDR error after exposure, charge for existing mask traversal and test direct fallback for uniformly rough materials.
- [ ] [Robust shadow selection](experiments/hardware/continuous-shadows/). Stress sparse, moving update rectangles and borderline pilot votes. Include invalidation, depth rendering, per-light scheduling and nonuniform sample patterns. Repeat across architectures.
- [ ] [Repeat the compiled search](experiments/hardware/kernel-search/). On another architecture, vary light record size, mask creation cost and cache footprint. Check whether long lists still determine the result.
- [ ] [Choosing a reconstruction method](experiments/hardware/differential-tiles/). Compare optimized direct evaluation with one or two field anchors using live geometry and visibility, including scheduling overhead.

## Completed experiments

- [x] [1 · Bound spatial reuse of panel lighting](experiments/rendering/panel-irradiance/) with full-rate normals.
- [x] [2 · Test low rank on a moving edge](experiments/linear-algebra/moving-shadow/) against Haar wavelets and a change of coordinates.
- [x] [3 · Search FP32 polygon-edge approximations](experiments/approximation/polygon-edge/) and check the restricted input domain.
- [x] [4 · Prove uniform depth comparisons](experiments/geometry/depth-bounds/) on an integer grid.
- [x] [5 · Time the panel grid on a GPU](experiments/rendering/panel-grid-gpu/), including the single-light regression.
- [x] [6 · Compare adaptive methods under motion](experiments/rendering/visibility-reuse-gpu/) against fused direct shading.
- [x] [7 · Measure AVX2 and GPU shadow filtering](experiments/hardware/shadow-packets/) with equal coverage and different fallback distributions.
- [x] [8 · Time complete shadow query sequences](experiments/hardware/shadow-reuse/) including conversion, build, barriers and fallback.
- [x] [9 · Check collision proofs over time](experiments/geometry/motion-expiry/) against an exhaustive oracle and a grid with multiple rebuild policies.
- [x] [10 · Test analytic light controls](experiments/rendering/panel-control/) with independent seeds, biased-looking outliers rechecked, and a rectangle sweep.
- [x] [11 · Recover moving binary signals](experiments/linear-algebra/crossing-shadows/) at equal storage budgets with unknown shifts and missing data.
- [x] [12 · Replay measured lighting choices](experiments/scheduling/phase-budget/) under explicit assumptions about switching and an empirical error allowance.
- [x] [13 · Search 70 shader variants](experiments/hardware/layout-search/) on a GTX 970 and test the selected layout with offsets of 0, 16 and 32 bytes.
- [x] [14 · Measure updates across moving depth](experiments/hardware/shadow-updates/) with contiguous and scattered changes from 0% to 100%, including a finer crossover sweep.
- [x] [15 · Prove partial counts on a moving mask](experiments/geometry/masked-depth/) using a static base surface with bounded depth shifts. Compare with direct evaluation under the same query-only contract.
- [x] [16 · Bound reuse on curved surfaces](experiments/rendering/curved-reuse/) with colored emitters, a moving highlight, sharp steps and continuous changes of height.
- [x] [17 · Choose the lower-curvature direction](experiments/rendering/directional-reuse/) and test tighter geometric coefficients against direct shading and four corners.
- [x] [18 · Measure GPU decisions inside a sequence](experiments/scheduling/live-choice/) including probes, pipeline changes, synchronization and regional compaction on new paths.
- [x] [19 · Stress the GPU selector](experiments/scheduling/live-choice/STRESS.md) near break-even and with easy strips placed precisely at or away from the probe locations.
- [x] [20 · Reassign AVX2 lanes at fallback](experiments/hardware/simd-fallback/) and compare conversion, direct controls, mask density switches and two ways to construct the same vector.
- [x] [21 · Search the full-rate panel expression](experiments/approximation/panel-algebra/) with the same direct controls, new minimax fits, compiled shader statistics and held-out accuracy.
- [x] [22 · Recheck sharing against the faster shader](experiments/rendering/repriced-shading/) with identical geometry gates, looped and unrolled endpoint controls and same-run direct comparisons.
- [x] [23 · Track missing samples without future evidence](experiments/linear-algebra/online-shadows/) and spend eight direct checks per frame on uncertain positions or potential light leaks.
- [x] [24 · Choose one motion or several online](experiments/linear-algebra/piecewise-motion/) with an exact chain solver, equal probe budgets and a follow-up on new masks and changing motion.
- [x] [25 · Project two moving blockers](experiments/geometry/weighted-motion/) and prove weighted sums including exact overlap, cold start, key invalidation and synchronization.
- [x] [26 · Compare two depth bounds](experiments/geometry/paired-bounds/) with two storage widths, three plane fits and matched grouped and shuffled cases.
- [x] [27 · Anchor a plane to the first receiver](experiments/geometry/receiver-plane/) and compare robust estimates and exact residual bounds on fresh outliers, drift and abrupt changes.
- [x] [28 · Share sparse fallback within a subgroup](experiments/hardware/gpu-fallback/) and compare three workgroup sizes, global compaction and an earlier tuned control on new seeds.
- [x] [29 · Refresh a failed receiver-aligned proof](experiments/geometry/refresh-on-fallback/) while reading its taps. Check the full state history, sudden changes, alternation, mixed transitions and drift.
- [x] [30 · Handle exceptions to shared motion](experiments/geometry/motion-outliers/) and compare AVX2, global grids, staggered local updates and a dynamic tree on ten trajectories.
- [x] [31 · Integrate projected triangles](experiments/rendering/triangle-light/) including projection, textured lighting, overlapping blockers and sampling at measured time ceilings.
- [x] [32 · Charge for sampling and switching](experiments/scheduling/probe-cost/) on identical moving surfaces, with faster lighting and a reduced two-method selector.
- [x] [33 · Reuse an indirect command](experiments/scheduling/probe-cost/HOLD.md) for two, four or eight frames while preserving per-pixel geometry checks.
- [x] [34 · Combine two slope proofs](experiments/geometry/slope-chords/) using a division-free weight search, compact storage, integer rounding and a repeated-slope replacement control.
- [x] [35 · Measure shadow setup stages](experiments/hardware/shadow-stages/) and live Vulkan buffer allocations. Fill the missing five-, six- and seven-batch comparisons.
- [x] [36 · Vary fallback placement and frequency](experiments/hardware/reuse-masks/) with two working sets, unseen seeds and charged conversion.
- [x] [37 · Test moving boundaries](experiments/linear-algebra/piecewise-motion/BOUNDARIES.md) over four gap lengths. Compare exact search, skipped cuts and shorter retention on fresh masks.
- [x] [38 · Test filters on D32 depth textures](experiments/hardware/depth-textures/) with overlapping footprints, three radii, atlas edges, slope bias, ties and depth limits.
- [x] [39 · Test query order at two scales](experiments/hardware/texture-order/) with paid inverse placement, record movement, proof construction and restoring output order.
- [x] [40 · Select analytic solvers per component](experiments/rendering/shadow-groups/) including graph construction, false overlaps, mixed scenes and tests for three-cycles.
- [x] [41 · Build spatial bins with collisions](experiments/hardware/texture-bins/) including empty bins, prefix scans, workgroup costs, single-bin pressure and the final scatter.
- [x] [42 · Start with unassigned moving blockers](experiments/geometry/layer-updates/) including arbitrary overlap, layer additions and removals, and base depth edits.
- [x] [43 · Choose the exception budget online](experiments/geometry/adaptive-exceptions/) at two larger populations with varying extents and bursts.
- [x] [44 · Detect stale shading choices on the GPU](experiments/scheduling/feedback/) and charge for restarting probes after direct shading.
- [x] [45 · Sweep exact depth formats and strides](experiments/hardware/residual-packets/) with a wide fallback, subgroup census and two warmup protocols.
- [x] [46 · Find the AVX2 accumulator spills](experiments/hardware/vector-pressure/) and compare repeated scans, full histograms and lookup tables.
- [x] [47 · Compare whole GPU shadow frames](experiments/rendering/shadow-frame/) on unseen paths with every output checked and production included.
- [x] [48 · Remove the D32 transfer and test certified visibility words](experiments/rendering/shadow-frame/CODES.md) with an exact byte fallback on all eight camera paths.
- [x] [49 · Test several terraces in one map](experiments/rendering/shadow-frame/TERRACES.md) with exact rank codes across overlapping and separated intervals.
- [x] [50 · Include production of the residual maps](experiments/hardware/residual-sequences/) and compare with direct groups of two or four ready receivers.
- [x] [51 · Partition simultaneous receivers](experiments/hardware/residual-sequences/BATCHES.md) with register groups, repeated tile reads and held-out timing checks.
- [x] [52 · Duplicate borders for several receiver levels](experiments/rendering/shadow-frame/BORDERS.md) and measure production, exact seams and whole-frame cost.
- [x] [53 · Isolate storage order with one compiled pipeline](experiments/hardware/lane-permutation/) for each of two load widths and measure reversals across fallback masks.
- [x] [54 · Predicting depth order during production](experiments/hardware/predicted-layout/). History saved 20.61% on stable scattered work and lost 12.61% on alternation.
- [x] [55 · Serving receivers as they arrive](experiments/hardware/receiver-arrivals/). With 350 µs gaps, waiting for four missed 150 of 200 deadlines. Immediate service missed none.
- [x] [56 · Skinning eight characters at a time](experiments/engine/character-simd/). Batching across characters saved 58.04% with conversion and 58.72% on a new seed.
- [x] [57 · Choosing a ray order for SIMD traversal](experiments/engine/ray-order/). On shuffled parallel rays, sorting by origin saved 63.01%. In original order it cost 17.35% more.
- [x] [58 · Entity movement and stable IDs](experiments/engine/entity-migration/). Packed updates saved 86.45% against an active list under modest churn and cost 66.74% more with heavy churn.
- [x] [59 · Conservative visibility for mesh groups](experiments/engine/mesh-visibility/). With grouped geometry the partial occluder saved 47.21%. Open space cost an extra 5.30%.
- [x] [60 · Lighting eight samples per cluster](experiments/engine/cluster-fields/). At 1,024 lights, compact records alone saved 1.52%. AVX2 across samples with separate columns saved 67.62%.
- [x] [61 · Choosing compiled expressions from an equality search](experiments/hardware/curve-search/). The selected expression saved 13.70% against the hand-factored shader on a new 32-step input. One step lost 2.21%.
- [x] [62 · When a matrix traversal should switch](experiments/engine/transpose-choice/). The size rule saved 22.55% on 2048² but lost 13.51% on padded 1024². Padding changed the preferred traversal.
- [x] [63 · Bounding temporal predictions for moving samples](experiments/engine/bounded-prediction/). First-order reuse saved 81.67% on slow motion. With jumps spread across packets it cost 72.71% extra.
- [x] [64 · Fusing box filters and detail reconstruction](experiments/hardware/blur-fusion/). Sharing local rows beat two passes by 12.68% for 3×3. It lost 8.06% for 9×9.
- [x] [65 · Splitting one job across AVX2 and Vulkan](experiments/hardware/heterogeneous-split/). A 25% CPU suffix saved 14.43% for ordered points. The same split on the same points shuffled took 2.93× the GPU-only time.
- [x] [66 · When to turn a predictor off](experiments/engine/motion-guard/). With scattered jumps, sampling reduced a 66.89% loss to 4.68%. A pattern designed to fool the sample still cost 60.93% extra.
- [x] [67 · Bounded temporal lighting on the GPU](experiments/hardware/temporal-field/). At 64 lights a 16-byte cache saved 65.66% on slow motion. With eight lights it lost 13.99%.
- [x] [68 · Lighting in a moving coordinate system](experiments/hardware/relative-lights/). A common translation saved 54.35% under sustained load with identical FP32 output. Two independently moving halves lost 12.65% with separate caches.
- [x] [69 · Bounding the solid angle along a ray](experiments/hardware/panel-rays/). Directional separation saved 20.59% for distant rays. Subgroup selection reduced a 75.31% loss near the thresholds to 7.24%.
- [x] [70 · Fitting a scattering phase function](experiments/hardware/phase-fit/). Degree nine passed the error budget but cost 11.35% more at eight samples.
- [x] [71 · Stable GGX highlights](experiments/hardware/ggx-lobes/). The transverse form cleared 99,346 mirror failures at similar cost. Correcting grazing highlights took extra time.
- [x] [72 · Fog integration and early exits](experiments/hardware/fog-runs/). A subgroup decision saved 9.38% with interior shadows and 0.75% with interleaved dense rays.
- [x] [73 · Bounding glossy contributions](experiments/hardware/gloss-bounds/). One central panel and seven off-axis panels saved 78.29% at 16 taps. Rough receivers lost 8.08%.
- [x] [74 · Differential reconstruction in 3D](experiments/hardware/differential-tiles/). After optimizing direct evaluation, sharing saved 13.21% on a smooth wave but lost 41.67% on steps.
- [x] [75 · Choosing a glossy shader inside a workgroup](experiments/hardware/gloss-routing/). Local grouping saved 60.58% on interleaved receivers. One bright outlier defeated the list test.
- [x] [76 · Bounding the width of a soft shadow](experiments/hardware/shadow-intervals/). At one million queries the hybrid saved 31.16% at contact and lost 10.79% on random depth.
- [x] [77 · Searching compiled lighting shaders](experiments/hardware/kernel-search/). Visiting set bits saved 14.34% over the same specialized arithmetic with a fixed light scan on the held-out set.
- [x] [78 · Continuous soft shadows in perspective depth](experiments/hardware/continuous-shadows/). At one million contact queries a full rebuild saved 29.49%. At 131,072 queries updating one tile won and two lost.
- [x] [79 · Restoring only the last shadow footprint](experiments/hardware/atlas-restore/). On 12 fresh workloads a rule charging for both area and extra copies saved 22–87% of GPU restore and redraw time.
- [x] [80 · Skipping groups of shadow comparisons](experiments/hardware/filter-groups/). Proving sectors saved 13.39% on shuffled queries with cached bounds but cost 12.93% on the same queries in spatial order.
- [x] [81 · Scheduling continuous shadow queries on the GPU](experiments/hardware/receiver-order/). Including grouping and scatter, 32² bins cut shuffled queries from 35.16 to 3.44 ms and cost 41.19% extra on a small ordered batch.

## Next measurements

- [ ] 82 · Bound interpolation error for smooth lighting with curvature. Test the cost of classification and full-resolution fallback on moving silhouettes, glossy highlights and normal-map detail.
- [ ] 83 · Search compiled shader variants for an expensive measured operation. Keep a held-out accuracy test, then compare register use, GPU time and tail cost against the direct version.
