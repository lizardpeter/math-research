# One byte still gives exact shadows on six terraces, but loses on time

**Keep the direct depth attachment for these receivers.** On the GTX 970 the fixed methods chosen on three training paths took 472.345 µs for `scan` and 603.942 µs for `rankRow` on the five held-out paths. Ranking cost 27.86% more and won none of the 25 launch comparisons. The tiled D32 path averaged 454.321 µs and beat the fixed scan on four held-out paths. This reverses the [single-plane result](CODES.md).

| Held-out path | D32 tile | D32 scan | Height pairs, row | Rank, tile | Rank, row | Split, row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Turn | 452.568 | 475.240 | 710.768 | 613.692 | 611.564 | 628.840 |
| Zoom | 448.980 | 447.808 | 696.032 | 616.440 | 614.176 | 630.444 |
| Mesh | 453.392 | 479.080 | 667.104 | 588.732 | 586.492 | 603.708 |
| Lift | 454.020 | 461.124 | 684.476 | 598.836 | 596.672 | 613.444 |
| Drums | 462.644 | 498.472 | 712.756 | 612.156 | 610.804 | 628.248 |

Each entry is the median across launches of the median eight-frame time divided by eight, in µs per frame. The headline averages path medians equally. On Mesh the byte map took about 193 µs to produce against 263 µs for tiled D32, but the shading stage took 394 µs against 191 µs. On Turn, the pooled p95 rose from 546.528 µs for scan to 615.552 µs for rankRow. The corresponding slowest phase medians were 546.240 and 615.232 µs. The rank shader used 32 registers against 40 for the tile shader. Neither a smaller representation nor fewer registers guaranteed a faster frame.

All exact variants passed the image checks. Clipping the ranks to 127 produced 12,147,788 incorrect filtered visibility numerators out of 67,108,864 screen pixels in the negative control across the eight paths. The next useful question is whether most filter footprints can prove they stay within a single terrace and use the cheaper comparison there.

**Follow-up.** [Borders for local visibility codes](BORDERS.md) charge for a representation with one receiving terrace per filter footprint.

## Encode the order of the comparisons

Start from the [single-plane bound](CODES.md). At a projected center on terrace `j`, let `a[j]` be that terrace's elevation. An individual tap passes exactly when its total caster height above the original sloped plane is no greater than

```text
T = a[j] + 64 + 3i + 2k − floor((3u + 2v) / 16)
```

Here `i,k` run from −3 through 4 and `u,v` are the subpixel phases 0 through 15. The sampled texel can be on a **different** terrace. Its height includes its own elevation and the moving caster. The threshold uses the elevation at the receiver. This distinction matters at a step.

Take the union `U` of the integer intervals `[a[j]+45, a[j]+84]`. For a height `h` define `R(h)` as the number of **distinct** values of `U` strictly below `h`. For every permitted threshold `T`,

```text
h ≤ T    exactly when    R(h) ≤ R(T).
```

If `h ≤ T` the counted set can only shrink. If `h > T` then `T` itself is counted for `h` and excluded for `T`. Equality must pass. The number of codes is `|U| + 1` including the interval above the largest threshold. Six disjoint ranges need 241 codes. Seven disjoint ranges need 281 and cannot fit in one byte with this representation. Overlap reduces the number required.

Within one terrace all 40 consecutive thresholds are present. Compute the rank at the top left of the filter once, then add 3 per column and 2 per row. The producer computes ranks from the merged intervals. The [CPU check](ranks.hpp) independently builds an ordered set and uses binary search to verify every produced code.

## Why the high bit matters

Three terraces require at most 121 codes. For these, the [previous byte subtraction](CODES.md) is sufficient. Larger codes can use the high bit. The shader first compares the low seven bits independently with a high bit guarding each byte against borrow. When two high bits differ, the threshold's high bit gives the comparison directly. Otherwise use the result of the low-bit comparison. The reader tests every possible byte pair with three neighboring comparisons chosen to stress carries and borrows.

The `rank` variants always use this general test. `split` selects the shorter comparison for the three-terrace fields. `height` packs two unmodified 16-bit heights per word. This control has no rank calculation and the data domain leaves its high bit free for a packed comparison. Methods ending in `Row` write linear spans of 128 pixels. Other methods write 16×8 tiles. All prepare their representation in the timed command. An alternative that clips both ranks to 127 is a separate CPU negative control.

## Inputs and checks

The [procedural camera paths](README.md) now look at 64-texel steps indexed by `(floor(x/64) + 2 floor(y/64)) mod levelCount`. The map includes the step under each caster. The first three paths determine the fixed methods. Choose the lowest mean among the seven unranked controls (including the two height methods), then the lowest among the four ranked methods and the expanded range proof. The last five have different camera motion and height distributions.

| Path | Elevations | Distinct thresholds |
| --- | --- | ---: |
| Court | 0, 256, 512 | 120 |
| Near | 0, 20, 40 | 80 |
| Grating | Six from 0 in steps of 256 | 240 |
| Turn | Six from 0 in steps of 20 | 140 |
| Zoom | 0, 256, 512 | 120 |
| Mesh | Six from 0 in steps of 256 | 240 |
| Lift | Six from 0 in steps of 40 | 240 |
| Drums | 0, 12, 60, 85, 500, 2000 | 197 |

```text
python terraces.py --detail
python terraces.py --check-only
python terraces.py --run --save new-terraces
```

[Build and exhaustive byte checks](terraces.py) · [Height and interval formulas](levels.slang) · [Packed comparison shader](ranked.slang) · [CPU image reference](reference.hpp) · [Verification](terraces/check.csv) · [Training](terraces/train.csv) · [Selection](terraces/selection.csv) · [Held-out measurements](terraces/held.csv) · [Stages](terraces/stages.csv) · [Compute statistics](terraces/stats.csv)

Use the [same Windows toolchain, device and timing protocol](README.md#checks-and-reproduction). The build enables `TERRACES` on the GPU and CPU. There are 12 paths through the renderer, 64 changing frames, 805,306,368 exact RGBA comparisons and an equal number of visibility and route checks. The negative control computes one visibility numerator per pixel in each of the 64 frames, independent of the twelve methods. The separate instrumented runs cover 3,840 additional frames. The 19,200 full GPU intervals include map production, synchronization, projection, filtering and shading. The device is a GTX 970 with driver 582.78. These are synthetic inputs with known terrace elevations. Bounds for arbitrary slopes, moving elevations or differing receiver biases would need to be recomputed and charged.
