# 76 · Bounding the width of a soft shadow

**The filter radius can be known even when the visibility is unknown.** On a contact-shadow test the coarse depth range alone settled only 263 of 1,048,576 queries. It also proved the radius had to be one on every remaining query. Skipping just the blocker search reduced GPU time from 944.896 to 690.848 µs. An additional narrow visibility test brought it to 650.432 µs. Both timings include rebuilding the depth summaries.

## Exact target

This is a synthetic variable-radius shadow algorithm with integer depth and quantized radii. The reference includes a search for blockers. The proof preserves the chosen algorithm, including its finite sampling pattern. Physical accuracy of the shadow, continuous penumbra radii, per-tap plane bias and other depth mappings are separate questions.

Each receiver uses a fixed slope bias and clamps comparisons to one atlas quadrant. Depth integers in [0,65536] are stored exactly in D32 by scaling with a power of two. Sixteen point loads at the Cartesian product of offsets −7, −2, 2 and 7 supply the depths strictly below receiver depth $z$. Let their count be $n$ and sum be $S$. At zero count use radius one. Otherwise use

$$
r=\min\left(7, 1+\left\lfloor\frac{4(zn-S)}{\max(S,1024n)}\right\rfloor\right).
$$

Sixteen bilinear comparison samples then use axis offsets $r(-16,-5,5,16)/16$ and an independent phase from 0 through 15 sixteenths on each axis. The stored output is the visibility numerator over 4096. Equal depth passes. The integer products fit within 32 bits.

## What can be skipped

1. Gather exact min and max depth on every 8 × 8 block using the [previous depth shader](../depth-textures/filter.slang). A second kernel takes the union of the surrounding 3 × 3 blocks. The ±7 search and the full filter footprint, including phase and bilinear neighbors, are inside that union. Both stages respect atlas seams.
2. If $z$ is at most the minimum, all taps pass. If it is above the maximum, all fail. **wide** ends here or runs the full shader.
3. Otherwise the lower endpoint $d$ satisfies $d<z$. A nonempty blocker mean is at least $d$. The numerator of the radius ratio decreases as the mean increases and its positive denominator never decreases. Substituting $d$ gives an upper radius $R$. The empty case also respects $1\le R$.
4. **tight** covers the smaller box $[p-R,p+R+1]$ on both axes whenever $R\le3$. It spans at most two blocks on either axis, so four reads suffice. A unanimous test skips both operations. **late** instead searches first, checks the true radius, and needs just the first summary pass.
5. **near** only performs that smaller test when $4(z-d)<\max(d,1024)$. This exact integer comparison guarantees $r=1$ without division. **pinned** uses the same inequality to skip the blocker search while still filtering the mixed region. **hybrid** combines these two shortcuts.
6. **empty** assumes a sparse search without a blocker means fully lit. This is an intentionally invalid control. The other seven programs must match an independent CPU reference exactly.

## Timing and failures

Times in GPU µs. Each program that reads a summary pays for building it over all 4,194,304 depth values, including the barriers. Input rows ending in **8** have 1,048,576 receivers. The **1** rows below have 131,072. No summary survives between trials.

| Input | full | wide | tight | late | near | pinned | hybrid | empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| open8 | 946.336 | 380.960 | 386.400 | 765.408 | 387.200 | 320.512 | 326.144 | 759.744 |
| shuffle8 | 22221.792 | 1724.352 | 1733.504 | 14590.528 | 1784.480 | 554.560 | 601.920 | 17427.296 |
| contact8 | 944.896 | 1054.720 | 971.808 | 1019.040 | 990.592 | 690.848 | 650.432 | 943.232 |
| bands8 | 945.664 | 743.872 | 549.056 | 777.728 | 554.336 | 449.152 | 385.376 | 689.280 |
| thin8 | 945.472 | 1053.728 | 979.168 | 1024.512 | 1010.144 | 692.576 | 660.544 | 716.864 |
| wide8 | 1181.856 | 1106.144 | 1076.896 | 1320.096 | 1098.496 | 1088.864 | 1113.952 | 1086.400 |
| steps8 | 988.448 | 1150.528 | 1000.480 | 994.624 | 1046.656 | 818.304 | 773.952 | 851.264 |
| rough8 | 1378.528 | 1485.312 | 1469.504 | 1490.528 | 1491.872 | 1479.584 | 1527.264 | 1382.624 |
| seam8 | 886.784 | 627.520 | 630.496 | 884.192 | 642.880 | 616.096 | 623.552 | 763.840 |

| Input | full | wide | tight | late | near | pinned | hybrid | empty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| open1 | 168.672 | 173.056 | 175.392 | 208.832 | 180.704 | 168.512 | 167.744 | 127.584 |
| shuffle1 | 3083.232 | 287.072 | 292.800 | 1930.368 | 297.984 | 190.944 | 200.832 | 2000.288 |
| contact1 | 167.360 | 296.608 | 278.368 | 280.320 | 291.232 | 248.160 | 245.120 | 168.832 |
| bands1 | 167.840 | 210.592 | 199.776 | 218.976 | 201.376 | 183.872 | 183.680 | 109.824 |
| thin1 | 167.520 | 298.336 | 279.968 | 279.968 | 290.784 | 248.224 | 244.928 | 73.440 |
| wide1 | 176.160 | 255.744 | 242.880 | 276.864 | 256.064 | 248.224 | 248.608 | 139.168 |
| steps1 | 170.880 | 270.400 | 258.880 | 241.536 | 263.840 | 235.360 | 221.696 | 147.072 |
| rough1 | 193.088 | 321.760 | 319.872 | 316.192 | 327.584 | 328.832 | 340.480 | 193.984 |
| seam1 | 138.368 | 212.736 | 214.464 | 241.120 | 216.832 | 212.608 | 212.704 | 115.264 |

On the larger coherent inputs **hybrid** saved 31.16% at contact, 59.25% on bands and 30.14% on thin blockers. It won all five launches on each. The respective pooled p95 values were 706.080, 438.336 and 710.720 µs. The same program lost 10.79% on random depth and 46.46% on the smaller contact workload. At low query counts, building a full-atlas summary can dominate.

**shuffle** only changes query order within each batch of **open**. The full shader took 22,221.792 µs shuffled and 946.336 µs ordered. Compare **pinned** at 554.560 and 320.512 µs respectively. The dramatic shuffled ratio includes the effect of a particularly expensive random access pattern. The ordered comparison is more informative when locality is already good. No cache misses were measured.

### CPU reference counts at the larger size

The first two columns count decisions made by the broad proof and additional decisions possible with the tighter box. The next counts unresolved broad boxes whose radius is fixed at one. This column can overlap the preceding column. The last two quantify the incorrect **empty** control.

| Input | Broad | Additional | Fixed at one | Wrong pixels | Peak visibility error |
| --- | ---: | ---: | ---: | ---: | ---: |
| open8 | 917519 | 4626 | 131057 | 0 | 0.000000 |
| shuffle8 | 917519 | 4626 | 131057 | 0 | 0.000000 |
| contact8 | 263 | 37120 | 1048313 | 32 | 0.901855 |
| bands8 | 614656 | 343560 | 433920 | 0 | 0.000000 |
| thin8 | 0 | 0 | 1048576 | 186905 | 0.283447 |
| wide8 | 614656 | 0 | 0 | 0 | 0.000000 |
| steps8 | 459321 | 167536 | 441391 | 54 | 0.981445 |
| rough8 | 0 | 0 | 0 | 20 | 0.854492 |
| seam8 | 372750 | 0 | 40090 | 33306 | 0.322998 |

**open** uses sloping depth with mostly distant comparisons. **contact** biases queries close to the local surface. **bands** uses two depths on 64-texel squares. **wide** increases their separation, saturating the radius on 717,280 queries. **thin** places a one-texel blocker every eight texels on both axes. **steps** adds oblique discontinuities. **rough** uses random depth and **seam** stresses endpoints, equalities and atlas borders.

The CPU checks radius cutoffs with 64-bit inequalities, enumerates the covered blocks and evaluates four integer-weighted comparisons per bilinear sample. It checks every result, including the specific failures predicted for **empty**. Zero mismatches occurred on the seven valid programs over both sizes and all nine scenes. The chosen subpixel grid matched hardware here. Rerun these checks on each target.

## Reproduce

The recorded platform was a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V with SM 6.6 and -O3, MSVC 19.44 with /O2 /arch:AVX2 /fp:precise. Each workgroup has 128 invocations. The D32 atlas is 2048 × 2048, split into four clamped 1024 × 1024 quadrants.

Five process launches each shuffled the methods through two warm-ups and five measured rounds per input. An untimed result per method and size was recorded before the shuffles. Times are medians of the five launch medians. Pooled p95 is the 24th of 25 sorted values. GPU timestamps include loads, arithmetic, branching and output stores. They exclude the input generator, upload, readback and checking. Each timed output matched its own method's starting result byte for byte. A separate check run compared every result with the integer reference. SPIR-V validation and a separate run with Vulkan synchronization validation passed. Register counts come from a separate diagnostic run. Cache hit rates, bandwidth, occupancy and stalls were unavailable.

Use Python 3.10+ to read the archive. A rebuild requires an x64 MSVC developer prompt and VULKAN_SDK.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](contact.slang) · [Inputs and reference](study.cpp) · [Reader](bench.py) · [Errors](results/check.csv) · [Timings](results/timing.csv) · [Statistics](results/stats.csv) · [Image harness](../depth-textures/atlas.hpp) · [Depth inputs](../depth-textures/field.hpp) · [Build and replay](../../trials.py)
