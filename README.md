# math-research

Reproducible experiments in mathematical optimization. Each study starts with a problem and a conventional method, then tests what another representation, algorithm, or implementation changes. Counterexamples and regressions belong alongside improvements.

**Start here** · [Engine experiments 54–68](reports/engine-experiments.md) · [Paired timings](reports/engine-comparisons.md) · [Findings and recommendations](reports/2026-12-30-summary.md) · [Research log](reports/2026-12-30.md) · [Backlog](TODO.md) · [Open questions](QUESTIONS.md) · [Study template](STUDY.md)

The [temporal lighting tests](experiments/hardware/temporal-field/) compare per-pixel GPU work with bounded history. [Four-lane refresh](experiments/hardware/temporal-field/lanes/) addresses scattered updates. [Moving coordinate systems](experiments/hardware/relative-lights/) and [ordered sums](experiments/hardware/relative-lights/prefix/) measure when exact reuse survives independent changes.

The [fixed-pipeline test](experiments/hardware/lane-permutation/) shows one storage permutation cutting GPU time in half and doubling it on another input. The [shadow memory layout walkthrough](experiments/hardware/shadow-packets/LAYOUT.md) follows one GPU subgroup from its visibility decisions to its memory accesses. It explains why the same proof can save time or lose it. [Experiment 8](experiments/hardware/shadow-reuse/) measures how much reuse pays for the setup.

## Experiments

| Problem | Methods | What the test establishes |
| --- | --- | --- |
| [Evaluating a polygon edge](experiments/approximation/polygon-edge/) | Rational fit, discrete Remez exchange, FP32 coefficient search | On the restricted interval [0.875, 1], a cubic reduces peak scalar error by about 13.7×. Its compiled intermediate code has no division. |
| [Sharing light across pixels](experiments/rendering/panel-irradiance/) | Spatial derivatives, Taylor bounds, numerical quadrature | A conservative bound selects where a rectangular light's diffuse field can be shared. The normal can change at every pixel. |
| [Timing shared panel lighting on a GPU](experiments/rendering/panel-grid-gpu/) | Vulkan timestamps, bilinear reconstruction, specialized arithmetic | At 1440p on a GTX 970, eight distant panels took 2.05 ms with direct shading and 0.45 ms using a 4×4 grid and cubic. A single panel favored direct shading. |
| [Adapting to moving shadows and depth edges](experiments/rendering/visibility-reuse-gpu/) | Exact fixed-point projection, visibility-mask differences, GPU scheduling | The adaptive pass saved 10.7% against fused direct shading over a 24-frame sequence. The slowest phase cost more. Includes 10,800 timings and an exhaustive projection test. |
| [Compressing a moving edge](experiments/linear-algebra/moving-shadow/) | Truncated SVD, Haar wavelets, coordinate alignment | One moving step needs rank 243 of 256 for 1% relative Frobenius error. A change of coordinates represents it exactly. |
| [Skipping depth comparisons](experiments/geometry/depth-bounds/) | Min/max intervals, plane prediction, residual bounds | Plane prediction finds many more uniform sloped tiles. Simple min/max wins on flat tiles. |
| [When skipping work helps the CPU and GPU](experiments/hardware/shadow-packets/) | AVX2, Vulkan subgroups, register counts, depth layout, build cost | With 87.5% coverage, the original packet test slowed down when hard queries were scattered. Reorganizing fallback and loads helped on both devices. Rebuilding the full 32 MiB case for one use lost. |
| [Reusing depth summaries across batches](experiments/hardware/shadow-reuse/) | Timed sequences, layout conversion, fused summary construction | On the scattered fixture, prepacked GPU depth paid off in two batches. Fusing conversion with summary construction gave a first tested win at four batches from interleaved data. |
| [Reusing collision candidates](experiments/geometry/motion-expiry/) | Integer separation bounds, fixed and adaptive grids, AVX2 motion reduction | On a translated group, relative motion reduced time by 59% against the best fixed interval. Per-pair expiry created large spikes. |
| [Reducing noise in partial shadows](experiments/rendering/panel-control/) | Control variates, stratification, interval proofs and exact integration | A good guessed edge halved RMS error. A reversed edge increased it. For simple projected masks the exact sweep was competitive. |
| [Tracking moving shadows with gaps](experiments/linear-algebra/crossing-shadows/) | Equal-byte tests of quantized SVD, 2D Haar, runs, templates and estimated motion | With missing observations, fitting one moving template worked well on translating slats. It failed when blockers appeared. |
| [Choosing when to change methods](experiments/scheduling/phase-budget/) | Dynamic programming, error allowance and peak constraints | An offline replay moved one switch earlier to reduce the worst phase. Against new timing samples the predicted deadline still failed. |
| [Searching layouts and shader instructions](experiments/hardware/layout-search/) | 70 proof variants, held-out GPU timings, controlled buffer offsets | Eight adjacent words and four-word loads cut held-out query time by 11.6%. A 16-byte shift made the same shader 38.4% slower on random half fallback. |
| [Updating moving and disappearing shadows](experiments/hardware/shadow-updates/) | GPU change detection, partial summary updates and fused queries | With half the map changing, the fused proof saved 9–13% on the ramp fixture. Rough depth always favored direct filtering. |
| [Proving partial shadow counts](experiments/geometry/masked-depth/) | Static plane bounds, moving coverage classes and population counts | A moving diagonal needed no fallback for 87.5% of ramp queries. Splitting the classes saved 53.1% over eight batches including setup. A single use lost. |
| [Sharing colored lights on curved surfaces](experiments/rendering/curved-reuse/) | Integer height residual, bilinear moments, full-rate materials and GPU unrolling | Eight lights cost 39.88% less on a smooth surface and 35.18% more on ripples. Highlight values matched direct shading. |
| [Choosing the direction of lighting reuse](experiments/rendering/directional-reuse/) | Two-point interpolation, curvature estimates and height-dependent bounds | Choosing an axis cut mean shading time by 18.30% on a wave that switched direction. Crossed waves cost 33.17% more. |
| [Choosing shaders inside a live GPU sequence](experiments/scheduling/live-choice/) | Current geometry probes, indirect dispatch, region compaction and fixed controls | Whole-image selection saved 4.63% over direct across four new paths. Choosing the best fixed method per path in hindsight cut that advantage to 0.81%. |
| [Stress-testing sampled shader choices](experiments/scheduling/live-choice/STRESS.md) | Near-tie workloads, controlled probe alignment and switch errors | Nine of 32 decisions near break-even missed the fastest shader. Putting the easy 1.56% of strips directly under the probes cost 41.84%. |
| [Assigning AVX2 lanes during fallback](experiments/hardware/simd-fallback/) | Per-query gathers, contiguous sample vectors, lossless integer narrowing and mask counts | One unresolved lane per packet took 572.6 μs on rows and 2970.6 μs with gathers. Packing a large surface for a single use lost. |
| [Searching full-rate rectangular lighting](experiments/approximation/panel-algebra/) | Dot and cross identities, discrete minimax fits, arithmetic order and unrolling | Rewriting the geometry saved 40.63% on held-out scenes with the original cubic. A quadratic raised the total to 44.63% at full shading rate. |
| [Sharing after simplifying the shader](experiments/rendering/repriced-shading/) | Same-run factorial comparison of direct, corner and directional shading | A 23.62% corner-sharing win on isolated spikes became a 1.54% loss. Perfect per-profile choice could save another 3.31% on average. |
| [Where to check a moving shadow](experiments/linear-algebra/online-shadows/) | Causal motion estimates, online rank two, disagreement and direct probes | With eight probes, prioritizing disagreement cut hidden errors from 6.75% to 1.97% on crossing shadows. A completely hidden arrival still defeated the predictor. |
| [How many motions to remember](experiments/linear-algebra/piecewise-motion/) | Piecewise translation, exact chain costs, global ambiguity and delayed model changes | Two independent shifts cut crossing errors from 1.97% to 0.87% but doubled errors on rigid slats. A short memory helped retain competing motions through gaps. |
| [Weighted coverage from moving geometry](experiments/geometry/weighted-motion/) | Orthographic projection, overlapping rectangles, bit planes, prefix sums and invalidation | Projection and exact overlap still saved 33.38% on the fast ramp over eight batches. Caching coverage lost even when every key repeated. |
| [Storing two depth bounds](experiments/geometry/paired-bounds/) | Min/max, three plane fits, exact intersection and lossless packing | On the shuffled mixture the two bounds solved disjoint sets. Packing them saved 55.83% over direct with one build and eight uses. On curved patches a single median fit was faster. |
| [A plane aligned to the receiver](experiments/geometry/receiver-plane/) | Robust slopes, residual selection, least squares and a first-query anchor | Equal slopes guarantee every uniform decision. Five random spikes cost 74.98% less over eight batches, while a slope jump cost 18.90% more than direct. |
| [Sharing fallback within GPU subgroups](experiments/hardware/gpu-fallback/) | Ballots, local shuffles, three queue widths, indirect dispatch and a hybrid | One unresolved query per subgroup took 31.79% less than the earlier tuned shader. The hybrid saved 5.48% on average over twelve fresh inputs. Whole groups lost. |
| [Refreshing a proof during fallback](experiments/geometry/refresh-on-fallback/) | Direct first result, residual updates, threshold and uniform-only policies | A single direction change favored updating, saving 63.31% against direct. Alternating directions made the same policy 14.12% slower than direct. |
| [Isolating motion outliers](experiments/geometry/motion-outliers/) | AVX2 exception scans, staggered local grids, dynamically updated bounding volume trees | Four fast objects out of 640 took 66.41% less time than the best earlier control. All fast lost 19.76%. Staggered refresh reduced typical late peaks but raised total time. |
| [Projected triangle shadows](experiments/rendering/triangle-light/) | Boundary integration, clipping, alternating sums and localized control variates | Integrating exposed edges saved 38.13% over clipping three overlapping blockers. Disjoint shadows favored an alternating sum. |
| [Changing the shader probe locations](experiments/scheduling/probe-cost/) | Fixed and seeded starting strips, a calibrated margin and pruning | Moving the probes cut an aligned failure by 27.53%. Removing a choice that could never win saved 2.004 μs per frame. |
| [Reusing shader decisions](experiments/scheduling/probe-cost/HOLD.md) | Refresh indirect commands every one, two, four or eight frames | Moving the transition one frame turned a 5.48% saving into an 8.84% slowdown. |
| [Two stored directions](experiments/geometry/slope-chords/) | Delayed replacement, weighted depth inequalities, lossless packing | An integer comparison cut eight batches from 1,755.1 to 589.8 μs on a fractional ridge. Independent slopes lost to direct. |
| [Cost of rearranging the taps](experiments/hardware/shadow-stages/) | Stage timestamps, additional barriers, allocation measurements and full runs | Conversion plus a separate build first won at six batches. Fusion first won at four, retaining the same peak buffer allocation. |
| [Where fallback lands](experiments/hardware/reuse-masks/) | Two working sets, AVX2 and GPU subgroups | At 12.5% random fallback, subgroup sharing saved 34.50% on 512 KiB and cost 13.63% extra on 32 MiB. |
| [Searching 113 motion boundaries](experiments/linear-algebra/piecewise-motion/BOUNDARIES.md) | Causal reconstruction, variable gaps | Skipping equivalent cuts preserved every prediction. Shortening retention improved a 28-frame switch more than relocating the cut. |
| [Depth images and comparison samplers](experiments/hardware/depth-textures/) | Overlapping footprints, exact weights, atlas clamps, min/max | Sixteen gathers saved 56.53% over 49 native samples. Reordering the same receivers made direct filtering 16.24 times slower. |
| [Query order at two scales](experiments/hardware/texture-order/) | Controlled permutations, charged placement and result scatter | Keeping every group of 32 intact while shuffling group order caused a 4.44× slowdown at stride 32. An inverse index helped on a scrambled grid. |
| [Grouping projected shadows](experiments/rendering/shadow-groups/) | Connected components, three-cycles and analytic solver selection | The absence of any three-cycle made a seven-triangle chain cheap. Testing that condition saved 35.95% over choosing by group size. |
| [Spatial bins with duplicate queries](experiments/hardware/texture-bins/) | One- and two-level scans, atomic reservations and original-order writes | Near contact, 16×16 bins saved 72.18%. The same method lost to a visibility proof when most queries were easy. |
| [Updating many overlapping layers](experiments/geometry/layer-updates/) | AVX2 depth, tile lists and exact per-tap counters | Counting blockers saved 74.47% with 15 changes per frame but cost 82.78% extra with all 1,536 moving. |
| [Adapting collision budgets](experiments/geometry/adaptive-exceptions/) | AVX2 scans and temporary grid entries for unequal boxes | Temporary entries saved 19.78% with 16 fast movers. Pricing the cap online lost 68.11% to a fixed fraction during bursts. |
| [Counting failed interpolation groups](experiments/scheduling/feedback/) | GPU feedback and recovery after direct shading | Counting added 1.76–2.73% on the two extremes. None of the feedback policies won a full path. |
| [Exact four-bit depth residuals](experiments/hardware/residual-packets/) | GPU precision, alignment, padding, blocks, traversal and overflow | Four-bit heights above a fitted plane saved 27.07% against a 16-bit proof with half unresolved. A small overflow population erased the gain. |
| [AVX2 register pressure](experiments/hardware/vector-pressure/) | Twelve simultaneous depth thresholds against a single 24-way pass and histograms | Two passes saved 7.97% and 7.95% over one on a million depths. Eleven accumulator spills appeared in the one-pass loop. |
| [Complete dynamic shadow frames](experiments/rendering/shadow-frame/) | GPU production, D32 transfer, filtering, proofs and final pixel color | A fused proof lost 4.11% to the selected direct filter over five held-out cameras. The shared transfer took about 1 ms. |
| [One-bit shadows with a byte fallback](experiments/rendering/shadow-frame/CODES.md) | A direct D32 attachment against packed representations of the same moving frames | Removing the transfer saved 64.73% here. Encoding only the needed comparisons saved another 19.54% against that stronger baseline. |
| [Ranking several receiver levels](experiments/rendering/shadow-frame/TERRACES.md) | Packed threshold ranks, pairs of heights and a D32 attachment | Exact through six levels. Ranked bytes cost 27.86% more time than the fixed D32 baseline on five held-out paths. |
| [Charging for residual production](experiments/hardware/residual-sequences/) | Fused and separate packers, pairs and groups of four | Four-bit packing won at three scattered batches over single dispatches. Four ready receivers sharing one direct pass beat packing on every surface. |
| [Splitting ready receivers across threads](experiments/hardware/residual-sequences/BATCHES.md) | 37 GPU kernels, dynamic programming and four held-out surfaces | Choosing group widths on training timings saved 25.20% across the test grid against greedy groups of four. |
| [Borders for local visibility codes](experiments/rendering/shadow-frame/BORDERS.md) | Exact overlap at terrace steps with a one-bit certificate | The local method saved 6.25% against global ranks and lost 19.84% to the fixed D32 control. |
| [Moving depth slots with the shader held fixed](experiments/hardware/lane-permutation/) | Five permutations, two load widths and six placements | The same scalar proof saved 50.98% on scattered lanes and cost 103.16% more on adjacent lanes. A four-word proof saved 23.21% within its own layout sweep. |
| [Predicting depth order during production](experiments/hardware/predicted-layout/) | Fixed, previous and current arrangements on the GPU | History saved 20.61% on stable scattered work and lost 12.61% on alternation. |
| [Serving receivers as they arrive](experiments/hardware/receiver-arrivals/) | Wall-clock release, staging, shared reads and scatter | With 350 µs gaps, waiting for four missed 150 of 200 deadlines. Immediate service missed none. |
| [Skinning eight characters at a time](experiments/engine/character-simd/) | 3D hierarchy traversal, packing and two-bone skinning | Batching across characters saved 58.04% with conversion and 58.72% on a new seed. |
| [Choosing a ray order for SIMD traversal](experiments/engine/ray-order/) | Origin, direction and joint counting sorts including scatter | On shuffled parallel rays, sorting by origin saved 63.01%. In original order it cost 17.35% more. |
| [Entity movement and stable IDs](experiments/engine/entity-migration/) | 64-byte records, active lists, AVX2 columns and a synchronized worker | Packed updates saved 86.45% against an active list under modest churn and cost 66.74% more with heavy churn. |
| [Conservative visibility for mesh groups](experiments/engine/mesh-visibility/) | Triangle order, vertex reuse, tiled depth and deterministic ties | With grouped geometry the partial occluder saved 47.21%. Open space cost an extra 5.30%. |
| [Lighting eight samples per cluster](experiments/engine/cluster-fields/) | Moving lights, changing active sets and RGB accumulation | At 1,024 lights, compact records alone saved 1.52%. AVX2 across samples with separate columns saved 67.62%. |
| [Choosing compiled expressions from an equality search](experiments/hardware/curve-search/) | Finite polynomial grammar, Vulkan timing and de Casteljau checks | The selected expression saved 13.70% against the hand-factored shader on a new 32-step input. One step lost 2.21%. |
| [When a matrix traversal should switch](experiments/engine/transpose-choice/) | AVX2 transpose, cache blocking and padded row strides | The size rule saved 22.55% on 2048² but lost 13.51% on padded 1024². Padding changed the preferred traversal. |
| [Bounding temporal predictions for moving samples](experiments/engine/bounded-prediction/) | AVX2, a second derivative bound, edits and discontinuous motion | First-order reuse saved 81.67% on slow motion. With jumps spread across packets it cost 72.71% extra. |
| [Fusing box filters and detail reconstruction](experiments/hardware/blur-fusion/) | Multi-pass GPU filtering with shared rows, reloads and halos | Sharing local rows beat two passes by 12.68% for 3×3. It lost 8.06% for 9×9. |
| [Splitting one job across AVX2 and Vulkan](experiments/hardware/heterogeneous-split/) | Fixed-point escape times including staging, concurrency and join | A 25% CPU suffix saved 14.43% for ordered points. The same split on the same points shuffled took 2.93× the GPU-only time. |
| [When to turn a predictor off](experiments/engine/motion-guard/) | AVX2 probes, sampling bias and delayed restart | With scattered jumps, sampling reduced a 66.89% loss to 4.68%. A pattern designed to fool the sample still cost 60.93% extra. |
| [Bounded temporal lighting on the GPU](experiments/hardware/temporal-field/) | RGB prediction, gradient packing and scattered changes | At 64 lights a 16-byte cache saved 65.66% on slow motion. With eight lights it lost 13.99%. |
| [Lighting in a moving coordinate system](experiments/hardware/relative-lights/) | GPU motion detection, group invalidation and quarter-turns | A common translation saved 54.35% under sustained load with identical FP32 output. Two independently moving halves lost 12.65% with separate caches. |
| [Solid angles along a ray](experiments/hardware/panel-rays/) | Even moments, segment bounds and subgroup selection | A directional bound saved 20.14% on diagonal rays. Near the thresholds it cost 75.31% extra. |
| [Fitting a scattering phase function](experiments/hardware/phase-fit/) | Relative Remez exchange and polynomial schedules | Degree nine passed the error budget but cost 11.35% more at eight samples. |
| [Stable GGX highlights](experiments/hardware/ggx-lobes/) | Half-vector geometry and cancellation | The transverse form cleared 99,346 mirror failures at similar cost. Correcting grazing highlights took extra time. |
| [Fog integration and early exits](experiments/hardware/fog-runs/) | Optical depth bounds and summation by parts | A subgroup decision saved 9.38% with interior shadows and 0.75% with interleaved dense rays. |
| [Bounding glossy contributions](experiments/hardware/gloss-bounds/) | Angular separation and a shared error budget | One central panel and seven off-axis panels saved 78.29% at 16 taps. Rough receivers lost 8.08%. |
| [Differential reconstruction in 3D](experiments/hardware/differential-tiles/) | Analytical Jacobians, one or two tile heights and grid specialization | After optimizing direct evaluation, sharing saved 13.21% on a smooth wave but lost 41.67% on steps. |
| [Choosing a glossy shader inside a workgroup](experiments/hardware/gloss-routing/) | Material grouping and a whole-list energy bound | Local grouping saved 60.58% on interleaved receivers. One bright outlier defeated the list test. |
| [Bounding the width of a soft shadow](experiments/hardware/shadow-intervals/) | Depth intervals before blocker search and filtering | At one million queries the hybrid saved 31.16% at contact and lost 10.79% on random depth. |
| [Searching compiled lighting shaders](experiments/hardware/kernel-search/) | 36 variants, three calibration cases and five held-out workloads | Visiting set bits saved 14.34% over the same specialized arithmetic with a fixed light scan on the held-out set. |
| [Continuous soft shadows in perspective depth](experiments/hardware/continuous-shadows/) | Projected depth bounds, incremental updates and GPU selection | At one million contact queries a full rebuild saved 29.49%. At 131,072 queries updating one tile won and two lost. |

All studies use synthetic inputs. Hardware timings measure isolated compute workloads. Full application performance remains an open question.

## Reproduce the studies

Use Python 3.12, NumPy and Rust. The recorded environment used NumPy 2.3.5 and rustc 1.100.1 on Windows x64. The Rust search has no crate dependencies. No private datasets or game assets are required.

```sh
python -m pip install numpy==2.3.5
python verify.py
```

To inspect the archive with Python and NumPy, run the following command from the repository root. It checks CSV structure, runs the registered result readers and compares a freshly computed [scheduling replay](experiments/scheduling/phase-budget/) with the saved table. It needs no GPU or compiler. Hardware timings themselves require a new benchmark run to reproduce.

```sh
python verify.py --records-only
```

For the optional [polygon edge](experiments/approximation/polygon-edge/) shader checks, put `slangc`, `spirv-val`, `spirv-dis` and `dxc` on PATH or supply their directory.

```sh
python verify.py --shaders
python verify.py --shaders --bin /path/to/sdk/bin
```

The runner checks numerical assertions and reports the results. It leaves the recorded observations untouched. The individual experiment pages also explain how to run just one study. The [panel grid](experiments/rendering/panel-grid-gpu/), [moving shadows](experiments/rendering/visibility-reuse-gpu/), [CPU and GPU packet](experiments/hardware/shadow-packets/), [reuse](experiments/hardware/shadow-reuse/), [motion](experiments/geometry/motion-expiry/) and [area-light](experiments/rendering/panel-control/) benchmarks have opt-in hardware runners. Run `python bench.py` inside any of those folders to inspect the recorded measurements with Python alone.

The [curved surface](experiments/rendering/curved-reuse/), [changing depth](experiments/hardware/shadow-updates/) and [partial coverage](experiments/geometry/masked-depth/) tests also use `python bench.py` to inspect recorded timings. The [shader search](experiments/hardware/layout-search/) has two readers. Use `python bench.py` for the search and `python offset.py` for its controlled alignment test.

[Crossing shadows](experiments/linear-algebra/crossing-shadows/) includes an offline NumPy benchmark with equal byte budgets and extra observation masks.

## Adding a problem

Keep each question under `experiments/<area>/<problem>/`. Use the [study template](STUDY.md) and add a row to this index. A useful study makes it possible to reproduce a comparison, identify where the candidate fails, and decide which measurement would change the conclusion.

Link a completed study from the [backlog](TODO.md) and record the next measurement that could change the decision. If the study has a read-only benchmark report, register its script in [verify.py](verify.py) so a machine without the original hardware can check the archive.
