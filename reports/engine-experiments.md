# Engine experiments from 54

[Earlier findings](2026-12-30-summary.md) · [Experiment index](../README.md) · [Backlog](../TODO.md)

All results below use standalone synthetic inputs. Times are specific to the operation and workload in the linked study.

[Paired comparisons with p95 and launch wins](engine-comparisons.md) · [Rebuild the table](comparisons.py)

## GPU lighting results from 67 and 68

The two studies and their follow-ups added 11,775 timed intervals across the original and sustained protocols. The table below uses sustained medians in µs per eight-frame sequence of 256×256 samples. The controls evaluate all visible lights each frame. Every listed win and loss held in all five paired launch medians.

| Input | Direct | Alternative | Time saved |
| --- | ---: | ---: | ---: |
| 64 lights, slow motion | 564.480 | [16-byte predictor](../experiments/hardware/temporal-field/) 220.416 | 60.95% |
| 8 lights, slow motion | 120.192 | Same predictor 161.600 | −34.45% |
| Four refreshes per 32 lanes | 569.472 | [Four lanes per refresh](../experiments/hardware/temporal-field/lanes/) 337.344 | 40.76% |
| Nine refreshes per 32 lanes | 570.208 | Same shader with fallback 676.704 | −18.68% |
| Shared translation | 563.936 | [Exact relative reuse](../experiments/hardware/relative-lights/) 257.440 | 54.35% |
| Quarter-turns | 565.728 | Four canonical frames 381.472 | 32.57% |
| Moving lamp last | 567.072 | [Cache the first 48 lights](../experiments/hardware/relative-lights/prefix/) 361.408 | 36.27% |
| Moving lamp first | 567.552 | Same cache 697.888 | −22.96% |

Start with relative coordinates when a shared motion is available. For residual movement, a packed gradient can extend reuse at a controlled error. Whether that pays depends on the cost of direct evaluation and how many samples per subgroup need a refresh. If only a few lamps change, grouping them together near the end of the light list can make a smaller exact cache useful. These tests did not charge for constructing that order. The next test would compare a real per-frame light list builder, including reassignment, against leaving the list alone.

All four studies check full-resolution detail and a moving highlight. They assume stable correspondence, explicit reset bits and supplied group visibility. Exact cache methods in 68 had to preserve the complete direct FP32 image. Predictive methods had a 1/1,024 absolute RGB budget. The original timing of one partial-cache test changed sign under sustained load. See the [individual launch data](../experiments/hardware/relative-lights/) before choosing a default.

## Where to start

The most repeatable first trials are **batching characters that share a skeleton** and **evaluating one light across eight samples**. Both saved time with data preparation included. For GPU lighting, the measurements above separate the benefit of exact motion invariance from the benefit of approximate prediction.

| Candidate | What to measure first | When to keep the existing path |
| --- | --- | --- |
| [Character SIMD](../experiments/engine/character-simd/) | Count visible characters per compatible rig. Packing and skinning saved 580.3 µs per 512-character batch. | Unrelated rigs cannot use this mapping without additional work. |
| [Clustered lighting](../experiments/engine/cluster-fields/) | Check how often samples share a light list. Using columns after SIMD saved a further 56.2 µs over five standard updates. | A low active count reduced the incremental benefit of columns to 2.51%. |
| [Bounded prediction](../experiments/engine/motion-guard/) | Count packets whose eight lanes all move slowly. Include gradient refreshes and source edits in the budget. | Fast, scattered and alternating motion all favored direct evaluation over the full scan with delayed restart. |
| [Compiled shader search](../experiments/hardware/curve-search/) | Benchmark the actual dependency length. All 14 programs reported the same register count. | The winning 32-step variant lost the one-step comparison to hand factoring. |
| [Filter fusion](../experiments/hardware/blur-fusion/) | Combine vertical filtering and the final consumer, then compare against sharing rows locally. | For a 9×9 footprint, two dispatches beat both one-dispatch variants. |

## What changes the decision

- In 54, previous-frame placement beat a fixed four-word layout on stable scattered work. An informed static rotation was still 207.392 µs faster than history over six frames there. In 55, reordering helped only when requests addressed related tiles.
- In 57 and 65, reordering the same inputs changed whether sorting or dividing the work between devices paid off. In 58 the deciding cost was movement between active and inactive storage. In 62 a change of row pitch reversed the preferred traversal.
- In 59, strict depth comparison preserved primitive IDs on ties. In 63 and 66, a motion estimate could choose a slower algorithm but could never bypass the error check. Keep performance decisions separate from correctness decisions.

## Scope and reproduction

The machine exposed an i7-6700K and one Vulkan GPU, a GTX 970 with driver 582.78. Driver statistics cover compiled variants. Per-kernel cache misses, physical DRAM traffic, stalls and occupancy remain unmeasured. No second GPU architecture was available. Test the chosen variants on the target device and measure the complete target pass before projecting any frame-time effect. Adding savings from these different fixtures would be misleading.

From the repository root, run `python verify.py --records-only` to replay the archives and check the linked comparison sheet. Run `python reports/comparisons.py --write` to regenerate that sheet after intentional changes. Each study links its sources, controls, raw results and rebuild commands.

## 54 · Predicting depth order during production

With all map writes and dependencies charged, the last vote helped on repeated sparse work. It was stale on all 24,576 groups when the input alternated. If receivers were available at production, a current vote recovered 23.31% against history on that sequence. A fixed eight-word layout beat both on random input. Regenerating this cheap procedural signal on demand won whenever the map could be omitted.

A fresh Vulkan inventory still exposed only one discrete adapter, the GTX 970. The second architecture comparison remains open.

[Method, controls and data](../experiments/hardware/predicted-layout/)

## 55 · Serving receivers as they arrive

Aligned bursts saved 17.69% against an equally batched direct control. Reordering shuffled bursts before sharing saved 16.48% including scatter. With unrelated tiles the same reordering cost 13.55% more. At 80 µs gaps limiting the wait cut packet p95 from 623.1 to 534.0 µs at a small cost to whole-stream time. The traffic is synthetic and the waits run on the host clock.

[Method, controls and data](../experiments/hardware/receiver-arrivals/)

## 56 · Skinning eight characters at a time

AVX2 across characters with pose conversion reduced 999.9 to 419.6 µs on 512 matching skeletons. A new seed saved 58.72%. Even a single long dependency chain per character benefited because different characters were independent. Permanently packed input lost by median on dense meshes.

[Method, controls and data](../experiments/engine/character-simd/)

## 57 · Choosing a ray order for SIMD traversal

Including sorting and restoring IDs, origin sorting saved 63.01% on shuffled parallel rays while adding 17.35% in their original order. Direction sorting saved 80.01% from one origin. A joint key worked better on two mixed seeds. A separate integer brute-force search checked every closest hit.

[Method, controls and data](../experiments/engine/ray-order/)

## 58 · Entity movement and stable IDs

Packing the active prefix saved 86.45% over an active list across 16 ticks at 128 pair swaps per tick. Starting from records and charging conversion still saved 70.12%. At 16,384 swaps, packing instead cost 66.74% extra. A persistent second thread lost on the tested updates including its barriers.

[Method, controls and data](../experiments/engine/entity-migration/)

## 59 · Conservative visibility for mesh groups

An 8×8 hierarchy skipped 273 of 512 patches on Partial. It saved 47.21% with resident geometry, repeated at 46.36% on a second seed. With one hole per cell no patches passed the proof and it lost 4.37%. Dropping depth ties would have changed 54,930 primitive IDs.

[Method, controls and data](../experiments/engine/mesh-visibility/)

## 60 · Lighting eight samples per cluster

Compact light records alone saved 1.52% with 1,024 moving lights. AVX2 on eight samples per cluster plus separate columns took 1,055.9 to 341.9 µs for five frames. The columns accounted for 14.12% off the already vectorized time. The every-light reference caught a missing update before timing.

[Method, controls and data](../experiments/engine/cluster-fields/)

## 61 · Choosing compiled expressions from an equality search

Of 12 generated shader variants, v10 won calibration. On a new 32-step input it saved 42.92% against the direct expression and 13.70% against hand factoring, at the same reported register count. With one step it lost 2.21% against hand factoring. The largest observed absolute error was 1.34 × 10⁻⁷.

[Method, controls and data](../experiments/hardware/curve-search/)

## 62 · When a matrix traversal should switch

A 64-byte increase in row pitch reversed the choice between plain AVX2 strips and 32×32 blocks on the same 1024² transpose. A timed size rule saved 22.55% at 2048² and lost 13.51% on padded 1024². Include stride in any future tuning table.

[Method, controls and data](../experiments/engine/transpose-choice/)

## 63 · Bounding temporal predictions for moving samples

First-order reuse with an explicit curvature bound reduced slow motion from 333.4 to 61.1 µs at an absolute budget of 1/1,024. Moving the same number of jumping samples from whole packets to one lane of every packet reversed a 64.65% win into a 72.71% loss. The packet distribution deserves a cheap guard.

[Method, controls and data](../experiments/engine/bounded-prediction/)

## 64 · Fusing box filters and detail reconstruction

Combining the vertical pass with final reconstruction saved 13.25–18.78% against three dispatches. Sharing rows in one dispatch saved another 12.68% at radius one but lost 8.06% at radius four. Re-reading the full 9×9 neighborhood in one dispatch cost over three times the two-pass time.

[Method, controls and data](../experiments/hardware/blur-fusion/)

## 65 · Splitting one job across AVX2 and Vulkan

A 25% CPU suffix overlapped with Vulkan saved 14.43% on ordered Grid at a small p95 penalty. Shuffling exactly the same work made that split 2.93× slower than GPU alone. Overlap itself saved 40.77% vs the matching serialized 6.25% split on shuffled input, but a much smaller 3.125% CPU suffix only saved 4.60% vs GPU alone. Short jobs favored CPU alone.

[Method, controls and data](../experiments/hardware/heterogeneous-split/)

## 66 · When to turn a predictor off

The follow-up to 63 used new seeds and repeated both controls. Sampling reduced a 66.89% penalty on scattered jumps to 4.68% and retained 81.56% savings on slow motion. Aligning jumps around that sample caused a 60.93% loss. A full packet scan with delayed restart limited the worst observed median penalty to 8.85%, with slow-motion savings of 78.13% and 77.61%.

[Method, controls and data](../experiments/engine/motion-guard/)

## 67 · Bounded temporal lighting on the GPU

A full-rate 64-light shader took 706.016 µs for eight slow frames. Packed temporal prediction took 242.432 µs, 65.66% less, preserving the full-resolution highlight and passing a 1/1,024 absolute RGB budget. At eight lights it lost 13.99%. Replacing one eighth of the samples together saved 49.93%. Spreading those replacements across every 32-lane block lost 15.55%.

[Method, controls and data](../experiments/hardware/temporal-field/)

## 68 · Lighting in a moving coordinate system

Eight frames under sustained load took 563.936 µs for full evaluation and 257.440 µs for a relative cache that preserved every FP32 bit. Removing quarter-turns saved 32.57%. Updating one group after one lamp moved saved 16.22%. Two moving halves lost 12.65%. Partial caches were especially sensitive to timing conditions. Both protocols and the adverse cases are retained.

[Method, controls and data](../experiments/hardware/relative-lights/)
