# The fastest shadow frame needed less depth information

**Two separate improvements survived the whole-frame test.** Drawing directly into a sampled D32 depth attachment cut the mean over five held-out camera paths from 1,253.425 to 442.086 μs on a GTX 970. That 64.73% saving removes a costly transfer in our previous implementation. It would not apply to a pass already rendering directly into its shadow texture.

A different result remains after fixing the baseline. For this tilted planar receiver we can prove which comparisons are independent of the receiver's exact location. Store one bit where that proof applies and a bounded height otherwise. The resulting method took **355.717 μs**, another **19.54%** below the stronger 442.086 μs control. It won all five launches on each held-out path with no difference in the final colors or visibility numerators.

These are complete GPU times for the [same dynamic procedural frames](README.md), from producing the shadow map to writing the 1,024² shaded output. They include the packing work. The scene has one known receiver plane and moving analytic casters. Multiple arbitrary surfaces and other consumers of full depth are outside this result.

## Rerun the controls on the same inputs

Median GPU μs per frame. The training split selected the direct attachment with tiled gathers, `tile`, and the certified word method with linear screen order, `maskRow`. The other methods stayed in the held-out comparison. The first three rows are training cases.

| Path | Copy | Direct attachment | Attachment + ranges | Raw buffer | Byte row | Mask row | Vertical row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Court | 1,252.596 | 437.656 | 599.760 | 584.640 | 404.740 | 351.600 | 377.576 |
| Near | 1,247.364 | 437.328 | 670.344 | 564.232 | **385.388** | 391.648 | 391.736 |
| Grating | 1,247.652 | 437.496 | 680.384 | 565.540 | 374.148 | 324.220 | 350.788 |
| Turn | 1,258.780 | 444.084 | 601.724 | 656.044 | 418.464 | 378.280 | **376.972** |
| Zoom | 1,253.244 | 439.016 | 595.164 | 564.680 | 401.824 | 347.920 | 375.040 |
| Mesh | 1,255.744 | 446.140 | 691.792 | 570.972 | 371.292 | 323.416 | 348.056 |
| Lift | 1,248.140 | 438.756 | 671.620 | 593.352 | 386.276 | 372.068 | 379.940 |
| Drums | 1,251.216 | 442.432 | 669.584 | 617.816 | 403.240 | 356.900 | 373.800 |

- **The strongest direct control changes once.** The coded-corner shader on the depth attachment beat tiled gathers on Mesh, 445.804 versus 446.140 μs. Against the best of the five direct controls per path in hindsight, the frozen mask method still saved 19.52%. Adding expanded tile ranges to the attachment cost 46.12% versus the selected direct path on the held-out mean.
- **Where the time went.** On Zoom, Copy spent 103.98 μs generating depth, 971.97 μs transferring it and 178.23 μs on screen work. The direct attachment spent 261.10 μs in the render pass and 178.34 μs on screen work. Mask row spent 119.52 μs producing the map and 228.73 μs on screen work. Its consumer was slower. The saving came from cheaper production.
- **Negative cases.** With no binary certificate on Near, mask row took 1.62% longer than the dedicated byte shader. On Drums using tiled output with the same bit layout improved 356.900 to 352.660 μs. On Turn, grouping four rows together barely changed the median but improved the slowest phase from 438.112 to 377.216 μs. The best throughput choice need not minimize the worst phase.

| Held-out path | Time saved by mask row | Frame p95 μs, tile / mask row | Slowest phase μs, tile / mask row |
| --- | ---: | ---: | ---: |
| Turn | 14.82% | 447.616 / 438.304 | 444.352 / 438.112 |
| Zoom | 20.75% | 443.808 / 348.704 | 443.392 / 348.224 |
| Mesh | 27.51% | 448.800 / 334.048 | 446.976 / 334.016 |
| Lift | 15.20% | 444.288 / 393.088 | 443.456 / 392.960 |
| Drums | 19.33% | 445.248 / 358.240 | 442.880 / 357.248 |

## Why the receiver can work with six bits or fewer

The [scene](scene.slang) has a planar floor `G(x,y) = 24576 + 3x + 2y`. A caster at integer height `h` writes `G − h` in the light map. The tilted receiver uses one reference per pixel for a 7×7 bilinear PCF filter. A texel passes when its depth equals or exceeds the reference. Each of the 64 distinct taps has offsets `i,j` from −3 through 4 and the receiver phases `u,v` are integers from 0 to 15. Substituting the receiver into the depth comparison gives

```text
h ≤ T
T = 64 + 3i + 2j − floor((3u + 2v) / 16)
45 ≤ T ≤ 84
```

This interval covers **every** possible tap of **every** receiver in the stated model. The minimum follows from offsets (−3,−3) and phases (15,15). The maximum uses (4,4) and zero phases. All intermediate integers occur.

1. Heights at most 45 always pass. Heights above 84 always fail. If every caster is in these two sets, one bit per light-map texel answers every comparison. The implementation tests this property from the known caster heights before using a binary map. It is checked independently at every texel during validation.
2. Otherwise encode `e = clamp(h − 45, 0, 40)`. The original decision is exactly `e ≤ T − 45` because the right side ranges from 0 through 39. The 41 codes need six bits. The shader uses **one byte** to evaluate four comparisons inside each 32-bit subtraction. Set the high bit of every threshold byte, then subtract the packed heights. No byte can borrow from its neighbor. High bits left set are passing taps.
3. For a row with visibility bits 0 through 7 and phase `u`, the numerator is `16 × popcount(bits 0…6) + u × (bit7 − bit0)`. Weight the first row by `16 − v`, the final row by `v` and each middle row by 16. The result is the same integer numerator as the 49 bilinear PCF samples.

A single bit worked on **51 of 64 frames**. Gate heights in Near and five phases of Lift overlap the uncertainty interval. Ignoring the certificate and comparing all heights against 64 once per texel would have produced **9,940,605 wrong visibility numerators** on those 13 frames. There were zero such errors on certified frames. This is why the other frames retain the bounded height values.

The simplification depends on the floor slopes, the bias, the phase grid and the footprint. Multiple unrelated receivers, occluder geometry without a height guarantee, different kernels or different biases require a new bound or a complete fallback. The experiment makes no claim that one bit suffices for general shadow maps.

## GPU methods

- **Copy** regenerates the previous linear D32 buffer, transfers it to a depth image and uses the interior comparison-gather shader. **Tile** draws a single full-screen triangle into the D32 depth attachment. Its fragment shader computes the same depth per light ray. Automatic layout transitions and dependencies expose it to the same tiled screen shader. **Scan** changes screen order to 128×1. **Corners** changes the comparison sampling method. **Ranges** adds the expanded min/max proof after the attachment draw. **Raw** emits one full word per texel to a storage buffer and performs 64 point comparisons there.
- **Byte** produces four horizontal codes per thread. The screen reads up to three words per row to obtain two aligned words, then performs two packed comparisons. **Mask** uses a subgroup ballot for 32 consecutive columns, four rows per subgroup. On an uncertified frame producer and consumer both use the byte path. No CPU result readback or previous-frame prediction is required.
- **Vertical** keeps four successive rows of the same 32-column strip together in memory. Horizontal and vertical layouts have identical logical payloads. Screen variants ending in `Row` write 128×1 spans. The other versions use 16×8 groups. The packed path replaces the depth attachment and its sampling entirely. All variants include producing the current map, synchronizing, projecting, filtering and writing the shaded image.
- Logical storage is 16 MiB for raw words or D32, 4 MiB for bytes and 512 KiB for one bit. The harness reserves buffers and an image for the whole comparison. It does not return memory to the system between variants. The packed methods only serve the stated comparison queries. Other consumers needing unmodified depth would change the comparison.

## Checks and reproduction

```text
python codes.py --detail
python codes.py --check-only
python codes.py --run --save new-codes
```

[Build, proof enumeration and replay](codes.py) · [Depth attachment](attachment.hpp) · [Draw shaders](attachment.slang) · [Packed shaders](packed.slang) · [Shared timing loop](frame.cpp) · [Validation records](codes/check.csv)

With Python 3.10+ the reader exhausts the relative thresholds, clipping boundary cases and all 4,096 horizontal mask and phase pairs. It checks the recorded scene and visibility totals against the [previous reference records](results/check.csv). GPU validation reads all four million texels for each representation, including the depth attachment through a separate load shader. It also checks 805,306,368 final RGBA8 pixels and the same number of diagnostic visibility and route outputs against an independent integer reference. Mismatches abort the run. The negative control above is computed separately.

The [original protocol](README.md#checks-and-reproduction) applies. The 36 modules passed SPIR-V validation. The run used a graphics and compute queue, 32-wide subgroups, a GeForce GTX 970 driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 and MSVC 19.44. A separate run exercised Vulkan synchronization validation. Five launches per split, two warmups and five randomized rounds per path and method follow 160 direct conditioning frames. No clock or driver settings change.

[Training](codes/train.csv) · [Selection](codes/selection.csv) · [Held-out timings](codes/held.csv) · [Separate stage profiles](codes/stages.csv) · [Compute statistics](codes/stats.csv)

The stage timer labeled `raster` covers the producer, including the entire render pass for attachment paths. The `transfer` timer covers a copy only for Copy. For storage buffers it covers the handoff barrier. For the attachment it measures adjacent timestamps after the render pass. Component medians come from a separate profile run. Do not add them to reconstruct a different whole-frame trial.

**Next test.** For several known receiver heights, form the union of their possible integer thresholds and store the number of thresholds below each caster height. A comparison can then use ranks. This could preserve exact answers in a byte even when the physical depth span exceeds a byte. Its construction cost and behavior when the intervals overlap need a separate test.
