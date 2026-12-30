# What one hardware shadow sample can tell us

**The same million shadow queries took 0.605 ms in scanline order and 9.829 ms in random order.** Both used the same 16 comparison gathers on a 2048² depth image. Building conservative bounds first brought those times to 0.385 ms and 0.833 ms. That includes construction and barriers. The proof lost when the filter was small, the receiver was near the surface or the depth was rough.

There was a second surprise. One filtered comparison can encode **all four binary results** in a single scalar. Recovering them helped at atlas edges in one hybrid shader. Using this trick throughout the filter generally lost to a direct comparison gather.

[Shader](filter.slang) · [Weight checks](weights.py) · [Independent enumeration](field.hpp) · [Image and sampler setup](atlas.hpp) · [Runner](bench.py) · [Verification counts](results/check.csv) · [Pipeline statistics](results/stats.csv)

## A stronger direct comparison

The receiver requests a box average of $K\times K$ bilinear percentage-closer filtering (PCF) samples at adjacent texel offsets. Every sample compares the same biased receiver depth against four depths, then blends the comparison results. A 7×7 box therefore touches just 8×8 distinct texels. All results below are from a GTX 970. Times are μs for 1,048,576 queries. All exact candidates matched the explicit integer oracle on the recorded tests.

| Input | 49 native PCF | 64 point loads | 25 centered PCF | 16 gathers | Snap | Coded corners | All coded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 1,392.1 | 1,153.5 | 713.0 | **605.1** | 645.5 | 669.0 | 744.4 |
| Shuffled | 29,039.3 | 25,716.2 | 13,072.2 | **9,828.8** | 10,693.9 | 10,357.4 | 13,091.4 |
| Contact | 1,394.6 | 1,155.5 | 712.7 | **605.0** | 643.1 | 669.0 | 744.4 |
| Steps | 1,398.8 | 1,149.8 | 713.5 | **604.4** | 643.9 | 668.9 | 744.6 |
| Rough | 1,396.5 | 1,154.6 | 712.5 | **603.9** | 645.1 | 668.8 | 744.6 |
| Seams and depth limits | 914.6 | 936.7 | 544.2 | 339.4 | 333.8 | **306.5** | 342.8 |
| New seed | 1,394.2 | 1,151.0 | 713.2 | **603.6** | 646.0 | 669.2 | 744.8 |
| Reported registers | 31 | 32 | 32 | 53 | 45 | 40 | 32 |

The direct gather saved 56.53% over native on open and 56.71% on the second seed. The version with the most registers here won six rows. Register count alone gave the wrong ranking. The seam stress test repeats many addresses and forces clamping. Coded corners beat gather by 9.71% there in all five launches, then lost by 10.56% on open. With [3×3 filtering](results/k3.csv), coding all four pairs of texel pairs took 133.696 μs at seams against 138.144 with gathers. On open the difference was 0.085% and inconsistent.

### Why the weights simplify

For phase $f/16$ with integer $0\le f<16$, one linear comparison has weights $(16-f,f)$ in sixteenths. Add $K$ neighbors and the shared interior weights become

$$
(16-f,16,16,\ldots,16,f).
$$

Take the outer product of the horizontal and vertical weight vectors. Every sample contributes a binary comparison weighted by an integer. The shader returns the numerator, at most $256 K^2$. Dividing by that common constant would give visibility. The reference instead visits every one of the original $4 K^2$ comparisons with duplicates.

- `load` fetches the distinct depths with integer coordinates. `gather` requests four binary comparisons at once and applies their weights directly. Pairs that cross the atlas border collapse both weights onto the clamped texel.
- `pairs` puts the two endpoints at texel centers and pairs the equal interior weights using half-texel phases. For $K=7$ this takes five positions per axis. These coordinates are exactly representable on the tested grid.
- `quick` also pairs endpoints with their neighbors. For a pair of weights $(a,b)$, it samples at $b/(a+b)$ and scales by $a+b$. This is algebraically correct with continuous positions. The sampler quantizes coordinates. On rough depth, **1,037,801 of 1,048,576** outputs changed at $K=7$. The maximum normalized error was 0.001779 and 354,513 exceeded 1/4096. It took 741.472 μs. The exact gather was faster.
- `snap` handles the four corner pairs by gathering. For pairs touching only one fractional edge, every ideal contribution is a multiple of 16. With nearest 1/256-texel phase rounding, one axis is exact and the maximum change is bounded by $32^2/512=2$, below 8, half the grid spacing. Round back to the nearest multiple of 16. Interior phases are one half. The [integer model](weights.py) found a worst single-edge error of 1.75 before correction over the tested phases.

### Four bits in one scalar

For four depth comparison bits in row order, phases $(2/3,4/5)$ give bilinear weights $(1,2,4,8)/15$. The hardware receives the representable phases $(171,205)/256$. Multiply the filtered value by 15 and round. The model's largest distance from the intended integer over all 16 patterns was **0.023453**, safely inside 0.5. Extract the bits and reweight them for the original subpixel phase. `coded` uses this for every pair. `corners` uses it only on the four corners and snaps the edges.

These arguments require the stated sampling behavior. Quantization of the result, non-binary tests or different filtering rules require fresh checks. The Vulkan test compares every output on this device and rejects any discrepancy outside `quick`. There is no portability claim.

## When is an extra proof worthwhile?

Build an 8×8 disjoint min/max table from 16 depth gathers per block. For $K\le7$ the complete footprint touches at most two blocks per axis. `Test` merges the four corner records of that block rectangle on each query. `Wide` pays for a second dispatch that merges each block with its right, lower and diagonal neighbors within the atlas quadrant. It then needs one lookup at the block of the clamped upper-left tap. Each table is 512 KiB.

Return full visibility if the biased receiver depth is at most the minimum and zero if it strictly exceeds the maximum. Equality passes. Otherwise run the unmodified filter. Both proof paths inspect supersets of all taps with nonzero weight. They never conclude full visibility from an unsuccessful search over a smaller radius.

Here the same direct gather is the fallback in both variants. The last column compares `gatherWide` to direct gather. Positive numbers are savings. The contact case spends most of its time falling back.

| [7×7 results](results/k7.csv) | Wide solved | Direct μs | Test μs | Wide μs | Wide saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| Open | 917,670 | 605.120 | 438.688 | 385.376 | +36.31% |
| Shuffled | 917,670 | 9,828.832 | 1,053.536 | 833.280 | +91.52% |
| Contact | 1,544 | 604.992 | 756.832 | 750.688 | −24.08% |
| Steps | 543,727 | 604.448 | 702.496 | 760.160 | −25.76% |
| Rough | 0 | 603.872 | 755.456 | 756.256 | −25.23% |
| Seams | 450,158 | 339.424 | 408.384 | 402.880 | −18.70% |
| New seed | 917,658 | 603.584 | 435.616 | 385.632 | +36.11% |

All seven signs held across five launches. The pooled p95 of open fell from 634.496 to 455.104 μs, shuffled from 10,144.320 to 870.656 μs. Contact rose from 631.200 to 813.952 μs. On seams, the best direct option was 306.464 μs and the best proof 325.952 μs. These are in-sample choices.

**Order matters even after counting busy groups.** The permutation preserves every receiver and its footprint within each 131,072-query batch. Exactly 8,192 of 32,768 consecutive groups of 32 contained fallback on open versus 32,294 on shuffled. Yet the relative gain from the proof was much larger on shuffled, where direct reads were 16.24 times as expensive. These counts describe logical groups. Cache, DRAM, occupancy and stall counters were unavailable. A renderer that already issues coherent queries should use the open comparison. There is no sorting step in this test.

**Pay for setup.** The complete wide path on open took 179.424 vs 86.816 μs direct at one batch, 327.072 vs 307.168 at four, and 385.376 vs 605.120 at eight. The four-batch result went in its favor in only two launches. On shuffled it already won at one. With [one bilinear sample](results/k1.csv) at eight batches, even the best proof on open took 287.072 μs against 224.320 for the best direct method. Shuffled at that width took 356.736 with a proof against 1,009.920 direct.

## Inputs, checks and reproduction

- Four 1024² atlas quadrants share a 2048² D32 float image. The image allocation was 16 MiB. The field generator uses exact multiples of 1/65536, two signed receiver slopes, a reference reduced by the larger absolute slope, clamping to [0,1] and random phases in sixteenths. Slopes affect the common bias. Per-tap sloping references would change the filter algebra. Radius is fixed per dispatch. Box widths 1, 3 and 7 touch 2, 4 and 8 texels per axis.
- Open uses a piecewise linear ramp with small noise. One eighth of its 32×32 regions receive near-surface queries. Contact uses near-surface queries everywhere. Steps adds abrupt depth changes. Rough draws independent depth values. Seams places receivers near quadrant boundaries with explicit equal, near and far tests. Repeat changes the generation seed from 40361 to 109337. Each prefix covers different rows across the image.
- [The negative controls](results/check.csv) matter. Ignoring internal atlas clamps changed 296,817 seam results for the largest filter. Using only the center block's min/max would have certified 155,857 wrong answers on contact. Both correct proofs check the whole possible footprint. The GPU readback checks every block, expanded block and decision against separately enumerated CPU ranges. An additional 465,174,528 output comparisons across exact variants and prefixes matched the integer reference. These counts include repeated inputs across variants.
- [The timing loop](depth.cpp) uses one dispatch for a contiguous prefix of 1, 4 or 8 batches. It includes binding, writes, construction and barriers when required. Allocation, compilation, generation, image and receiver upload, readback and validation are excluded. Persistently resident inputs and a synthetic query pass limit how far the results generalize. No full-frame performance follows from this experiment.
- Use `python weights.py` and `python bench.py --detail` with Python 3.12. From a Windows x64 MSVC developer prompt with `VULKAN_SDK` set, use `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the sibling packet and reuse sources. Build used MSVC 19.44, Slang 2026.23.1, Vulkan SDK 1.4.370.0 and driver 582.78. All 49 SPIR-V modules validated. Synchronization validation ran separately. [Build flags](build.py) select variants at compile time.
- The archive has 21,525 sequence intervals. Five launches each used two warm-up and five measured rounds, shuffling variants and lengths within each fixture. Medians are medians of launch medians. Pooled p95 is the nearest rank over 25 rounds. The pipeline statistics run is separate. Nothing here measures the cost of changing the order of a preexisting query queue.

**Next test.** Change the distance between adjacent queries gradually. Compare whole-group shuffles with individual shuffles at fixed proof coverage. This can separate the effect of address locality from how many groups contain any unresolved work.
