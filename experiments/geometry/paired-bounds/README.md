# Is it worth storing two bounds?

**Yes on a mix where the two bounds succeed on different tiles.** With one build and eight batches, storing both in four words took 700.288 μs versus 1,585.376 μs direct, a 55.83% reduction on a GTX 970. Six words for exactly the same decisions cost 747.968 μs. On curved patches the six-word version actually lost to direct, while the packed one won. One robust plane did better still.

[Original proof](../depth-bounds/) · [Shader](bounds.slang) · [Driver and generator](bounds.cpp) · [Timings](results/timings.csv) · [Decisions](results/check.csv) · [Registers](results/stats.csv)

## The mathematical distinction

Let $D(x,y)$ be integer depth on the 64 taps and let the receiver be $R=a+bx+cy$. Every method counts taps with $D\ge R$. A proven uniform result returns 0 or 64. Otherwise the shader evaluates all taps.

- **Range** stores the min and max depth. Subtract the receiver maximum and minimum respectively. The receiver is affine, so its extrema occur at corners.
- **Plane** chooses integers $u,v$ and a positive scale $k$. Store $u,v$ and the extrema of $kD-ux-vy$. To bound $k(D-R)$, add the extrema of $(u-kb)x+(v-kc)y-ka$. The fit affects the tightness. Safety follows from enclosing every residual.
- **Both** intersects the two intervals after adjusting for scale. For this one threshold the test is exactly the union of successful decisions. If both intervals straddle zero in the sense $L<0\le H$, their intersection still straddles zero. A lower bound of zero passes. An upper bound of zero alone does not establish failure.
- **Packed** keeps both 32-bit residual endpoints, packs the two signed slopes into one word and both unsigned depth extrema into another. This requires the raw differences to fit signed 16 bits and depths to fit unsigned 16 bits. The checked fixtures satisfy the restriction. Use a wider representation elsewhere.

The corner fit uses the two differences along edges through (0,0) at scale 7. The inset fit starts at (1,1) and takes the two differences over five steps at scale 5. The median fit uses the median of the three full-width differences on rows 0, 3, 7 for the horizontal slope and columns 0, 3, 7 for the vertical slope. Scale stays 7. The slopes can be selected independently.

## GPU measurements

Microseconds include one summary build and barrier where needed, then eight batches of 131,072 queries each. The direct control expands two rows per loop and uses one accumulator as in the [layout search](../../hardware/layout-search/). A fully unrolled four-accumulator direct shader also ran and lost in every eight-batch case.

| Input | Direct | Range | Corner | Both | Packed | Inset | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat with spike | 1588.384 | **336.160** | 1915.616 | 480.896 | 425.600 | 439.360 | 458.208 |
| Slope | 1587.200 | 1826.336 | 424.928 | 481.984 | **424.736** | 439.008 | 457.728 |
| Mixture in blocks | 1587.552 | 1175.328 | 1264.448 | 669.088 | **614.176** | 627.168 | 646.496 |
| Same mixture shuffled | 1585.376 | 1181.280 | 1270.080 | 747.968 | **700.288** | 718.688 | 731.232 |
| Bad origin on slope | 1587.136 | 1823.904 | 1914.816 | 1967.744 | 1913.280 | **437.856** | 456.736 |
| Bad edges on slope | 1587.040 | 1823.392 | **424.704** | 480.416 | 425.568 | 1926.240 | 1944.960 |
| Curved patches | 1585.920 | 1777.664 | 1565.152 | 1599.072 | 1545.248 | 1680.896 | **1490.560** |
| Rough | **1586.304** | 1823.168 | 1912.288 | 1966.464 | 1911.552 | 1925.120 | 1943.296 |

Small gaps like 0.192 μs on slopes are best treated as a tie. The per-row minimum is a retrospective comparison. No runtime selector is included.

**Why the mixture helps.** Each bound alone resolved 458,752 of 1,048,576 queries, on disjoint sets. Together they solved all 917,504 uniform queries. Permuting whole tiles left these counts unchanged but increased the number of 32-query groups needing fallback from 4,096 to 32,248 out of 32,768. Packed time rose from 614.176 to 700.288 μs. On the shuffled case the five packed launch medians ranged from 699.392 to 704.832 μs with pooled p95 of 712.512 versus 1,588.704 direct.

**Why a different fit can beat extra metadata.** A perturbed origin on an otherwise sloping tile defeated *both* conventional tests on every query, although all answers were uniform. The inset and median fits recovered every one. Perturbing other edge positions reversed the result. On curved patches 688,281 answers were uniform. Corner proved 246,627, intersecting with range proved 261,010, and the single median fit proved 322,909. The median method cut total time by 6.01% with p95 of 1,497.280 μs versus 1,590.048 direct. It still lost on rough depth.

**The build matters.** No method beat direct on a single batch. Even the flat spike case cost 214.432 μs with range versus 204.384 direct. With summaries ready, eight shuffled batches cost 466.336 μs for packed versus 504.512 for six words. The ready measurement builds in a separate submission immediately beforehand.

## Storage and test conditions

| Summary | Words per tile | Stored | Logical summary reads over eight batches |
| --- | ---: | ---: | ---: |
| Range | 2 | 1 MiB | 8 MiB |
| Single plane or packed | 4 | 2 MiB | 16 MiB |
| Both, full width | 6 | 3 MiB | 24 MiB |

These byte counts assume all fields are read once per query. They describe the used payload in persistent buffers. The harness reserves a larger common backing buffer. No cache hit, traffic, occupancy or stall counters were available. Builds process a 32 MiB tiled input with additional anchor reads for the slopes. All methods read 12 MiB of receiver planes and write 4 MiB of output across eight batches. The corner, combined, packed and median query shaders each reported 30 registers. The corresponding build counts were 28, 31, 31 and 29. Direct reported 29, fully unrolled direct 72.

- Generator seed 60491. Ramp residuals are signed offsets around nine with small integer noise, the receiver varies by up to two, and the base slope has components of magnitude 6 through 11. The flat case sets both slopes to zero. The bad origin adds 18 in the residual's direction at (0,0). The bad edge control perturbs (7,3), (7,7) and (6,1) instead. The two mixtures place flat spikes and ordinary slopes in equal halves, with every eighth group of 32 replaced by nonuniform rough data. Shuffling uses seed 19349 and moves the entire tile and its receivers together. Curved patches add quadratic height changes, a local step and changing receiver slopes. Rough data includes two forced opposite comparisons.
- GTX 970, driver 582.78, MSVC 14.44 `/O2 /arch:AVX2`, Vulkan SDK 1.4.370.0 and Slang 2026.23.1 `-O3 -profile sm_6_6`. Workgroups have 128 threads. Five shuffled launches each use two warm-ups and nine measured rounds. Results are the median of five launch medians. Pooled p95 uses nearest rank over 45 observations. GPU timestamps cover all required builds, synchronization and filtering. Input generation, initial upload, validation and readback are separate. The test assumes static, disjoint 8×8 tiles and varying receivers.
- A separate synchronization validation run passed. The CPU checked all 142,606,336 final outputs, 50,331,648 diagnostic entries and the stored fields for each tile and method. The packed and full intersections had to reproduce the exact per-query union of both single proofs. The reader checks coverage, timing keys and equal counts under permutation. All 20 SPIR-V modules passed validation.

## Reproduce

Run `python bench.py --detail` to inspect the 8,640 sequence times. Use an x64 MSVC developer prompt with `VULKAN_SDK` set and run `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the shared [depth layout](../../hardware/shadow-updates/stream.hpp) and [Vulkan device wrapper](../../hardware/shadow-reuse/device.hpp).

**Next test.** Try a fit that tolerates bad samples in more than one location. Test the cost of selecting a fit during construction on fresh, randomly placed outliers.
