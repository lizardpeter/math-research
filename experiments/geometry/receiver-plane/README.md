# A plane aligned to the receiver

**The first query can supply a better slope than the stored depth.** With five randomly placed spikes per tile, a plane aligned to the first receiver proved every answer and cut GPU time from 1,586.304 to 396.896 μs over eight batches. That includes the build. A sudden change in slope reversed the result. The same construction missed every opportunity to skip work and took 18.90% longer than direct.

[Previous comparison](../paired-bounds/) · [Construction shader](fit.slang) · [Shared query shader](../paired-bounds/bounds.slang) · [Reference and fixtures](fit.cpp) · [Timings](results/timings.csv) · [Checks](results/check.csv) · [Registers](results/stats.csv)

## An exact property at equal slopes

Let $D$ be arbitrary integer depths. The first query compares them with $a_0+b_0x+c_0y$. Store the exact minimum and maximum of

$$
E(x,y)=7D(x,y)-7b_0x-7c_0y
$$

along with the scaled slopes $7b_0,7c_0$. This uses the first receiver only. If a future receiver changes its intercept to $a$ and keeps the same slopes, the test is simply $E\ge 7a$. The summary proves **every uniform answer**. If the interval straddles the threshold, actual samples attain both extrema, so both outcomes occur. No other conservative test restricted to returning all or none can accept more such queries.

If either slope changes, add the extrema of $7(b_0-b)x+7(c_0-c)y$ before testing. These extrema may occur at different positions from the extrema of $E$. The interval remains conservative, but no longer has to be tight. Unresolved queries count all 64 taps. This argument requires access to the initial receiver slopes when constructing the summary. It gives no forecast for an unknown receiver distribution.

## Other fits under the same query code

The controls are direct enumeration and the earlier corner plane, packed intersection and three-difference median. Every uncompressed plane uses the **same compiled query pipeline** and four 32-bit words. Only the construction shader changes.

- **Choose** computes both corner and median residual ranges in the same pass. Retain the smaller span, breaking ties toward the median. A narrow residual need not match the receiver.
- **Five** takes the median of full-width differences along rows 0, 1, 3, 5 and 7, and analogously for columns. Three well-behaved differences bound each median even when two observations are arbitrarily wrong.
- **Least squares** fits slopes using all 64 depths. On this grid the centered x and y coordinates are orthogonal and each has squared norm 336. The scaled horizontal slope is $\sum (2x-7)D/96$, rounded to nearest integer with half ties away from zero. Repeat for y. The shader scans the tile again for exact residual extrema. A floating-point fit is unnecessary.
- **Anchor** uses the first receiver's slopes as above. No fit across depth taps is needed. Every method with a summary still reads the complete tile to bound residuals.

## GPU time with one build and eight batches

Microseconds per sequence, including the build, barrier, all queries and fallback. The fastest column in each row is a retrospective comparison. No switching rule has been timed here.

| Surface | Direct | Corner | Packed | Median | Choose | Five | Least squares | Anchor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Bad origin | 1585.440 | 1913.920 | 1914.784 | 457.728 | 458.112 | 525.408 | 577.856 | **397.664** |
| Bad edges | 1586.368 | 426.144 | 426.848 | 1946.368 | 520.352 | 525.856 | 578.016 | **398.016** |
| One random spike | 1586.720 | 575.840 | 578.112 | 457.472 | 459.328 | 525.696 | 578.272 | **397.504** |
| Five random spikes | 1586.304 | 820.992 | 820.480 | 616.736 | 602.080 | 550.944 | 745.920 | **396.896** |
| 3×3 cluster | 1586.592 | 645.664 | 645.984 | 456.960 | 488.288 | 524.480 | 1759.648 | **397.248** |
| Receiver drift | 1584.960 | 1054.176 | 1055.584 | 949.152 | **924.480** | 985.408 | 1213.920 | 1232.608 |
| Receiver jump | 1585.408 | 960.480 | 961.472 | 789.472 | 773.760 | **732.832** | 919.520 | 1885.088 |
| Curved patches | 1584.480 | 1566.368 | 1545.824 | 1491.520 | 1490.272 | 1548.736 | 1359.296 | **1201.760** |
| Rough | **1585.088** | 1911.776 | 1912.576 | 1943.776 | 1942.752 | 2012.576 | 2065.600 | 1885.088 |

**Where fewer proofs won.** On curved patches least squares proved 504,566 results versus 488,041 for the anchor, yet the anchor saved 24.15% over direct compared with 14.21% for least squares. Both had fallback in every 32-query group. The times include the extra work of fitting all taps. The anchor launch medians ranged from 1,201.472 to 1,202.272 μs with pooled p95 of 1,204.736 versus 1,586.976 direct.

**The drift and jump controls matter.** With small random slope changes the anchor solved 466,699 of 843,385 uniform cases. Choosing by residual width solved 744,321 and won on time. On the jump only the first batch had the initial slope. It had no uniform results. All 917,504 later queries were uniform but the anchor missed all of them. Five differences recovered 910,129. The stored answer always remained exact.

**No single use won.** On five spikes, the first batch cost 230.592 μs including construction versus 202.432 μs direct. With eight uses, the anchor's five launch medians ranged from 396.416 to 397.792 μs. Its p95 was 400.096 versus 1,590.144 direct.

## Conditions and reproduction

The [shared generator](../paired-bounds/tiles.hpp) repeats the two adversarial cases from the previous study. The remaining cases use seed 315071. Add one or five distinct outliers, or a contiguous 3×3 block, with magnitudes 12–36 in the direction of the existing residual. These spikes preserve a unanimous answer at the original slope. Locations use seed 155903. Drift adds independent −1, 0 or 1 changes to the receiver's two slope components per batch with seed 121321. Jump offsets the first slope by (+5, −4) only. The drift and jump tests share depths with the five-spike case. Curved patches and rough depths have their own nonuniform samples.

GTX 970, driver 582.78, MSVC 14.44 `/O2 /arch:AVX2`, Vulkan SDK 1.4.370.0, Slang 2026.23.1 `-O3 -profile sm_6_6`. Each batch has 131,072 queries and 128 threads per workgroup. The 32 MiB depth is immutable. Summaries occupy 2 MiB. Input upload and verification are separate. Five shuffled launches use two warm-ups and nine timed rounds each. Report the median of five launch medians and nearest-rank p95 of 45 timings. Anchor, five and least squares builds reported 29, 32 and 31 registers respectively. The single-plane query reported 30. Hardware cache, traffic, occupancy and stall counters were unavailable.

Use `python bench.py --detail` to inspect 6,480 timings. Use an x64 MSVC prompt with `VULKAN_SDK` set for `python bench.py --check-only` or `python bench.py --run --save fresh`. The 12 modules passed SPIR-V validation. A separate synchronization validation run passed. The host independently reproduced every stored summary field, checked 84,934,656 final outputs and audited 66,060,288 early decisions. In particular it required exact agreement between uniformity and the anchor's classification whenever slopes matched.

**Next test.** Fuse a direct first result into the build, then test when a second receiver makes that extra storage worthwhile. Try an alternative anchor after a slope jump. Charge for detecting the jump, rebuilding and synchronizing.
