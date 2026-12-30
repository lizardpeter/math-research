# Can four bits preserve all 64 depth comparisons?

**Yes, if the tile is close enough to an integer plane.** Compare signed heights above that plane and keep wide tiles on an exact fallback. On a GTX 970 with half the queries unresolved and scattered, four-bit residuals took **53.376 μs** against 73.184 μs for a proof with 16-bit depths and 107.552 μs for the fastest direct filter. That saved 27.07% and 50.37% respectively in the query pass. A new seed gave 27.83% and 50.85%. Each comparison won all five launches.

The four-bit version used **56 registers** against 24 for the 16-bit proof. It also pays for backup storage. With just one in eight unresolved tiles overflowing, the same approach lost 1.57% by median and trailed the 16-bit proof in all five launches. Packing and summary construction are outside these timings.

## Why run the experiment twice?

The short warmup produced a warning. Across five launches of the same Half surface, default 16-bit proof medians ranged from **75.008 to 312.608 μs**. The matching direct medians moved between 108.064 and 466.592 μs. The effect crossed methods and could make the Wide surface appear especially expensive. It would be unsafe to attribute that to the depths.

Adding 1,024 direct passes before the randomized rounds shrank the Half proof range to **72.960–73.696 μs** and the Wide proof range to 73.120–73.792 μs. The short protocol already favored the four-bit version over the 16-bit proof on Half in five launches but favored it in two on Edges. The longer protocol favored it in none on Edges. The cause of the different timing ranges was not instrumented. Both records are retained. All results below use the longer warmup.

| Surface | Direct 32 | Direct 16 | Proof 32 | Proof 16 | Residual 8 | Residual 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thin | 200.832 | 107.520 | 62.976 | 52.032 | 48.608 | 48.032 |
| Half | 200.928 | 107.552 | 119.712 | 73.184 | 56.352 | 53.376 |
| Groups | 200.576 | 107.584 | 121.024 | 74.368 | 52.064 | 44.320 |
| All | 201.024 | 107.392 | 213.184 | 119.104 | 75.072 | 58.720 |
| Repeat | 201.088 | 107.552 | 120.000 | 73.248 | 56.480 | 52.864 |
| Small | 84.160 | 48.192 | 52.896 | 44.928 | 42.080 | 40.512 |
| Edges | 201.504 | 107.776 | 119.776 | 73.504 | 72.512 | 74.656 |
| Bytes | 200.960 | 107.328 | 119.712 | 73.376 | 56.320 | 75.168 |
| Wide | 200.928 | 107.392 | 119.776 | 73.344 | 76.928 | 74.944 |

Each cell gives μs per batch. Direct 16 beat the other two direct paths on all nine surfaces. On Half the 4-bit p95 was 53.888 μs against 74.048 μs at 16 bits. On All the 16-bit proof cost 10.91% more than direct at the same width. The 4-bit path still saved 45.32% against direct despite proving zero uniform queries. The summary has another use as the coordinate system in which to encode the data.

On Bytes the 8-bit path saved 23.24% against the 16-bit proof. Both narrower paths lost when every unresolved query used the backup on Wide. A useful follow-up is to have the producer emit compact runs only for unresolved tiles and place overflow tiles in their own contiguous stream. Measure indexing and construction before treating this as a net saving.

## Change one factor on Half

| Change from the default 16-bit proof | Median μs | Effect |
| --- | ---: | --- |
| No change | 73.184 | Two rows per run, 32 tiles per block |
| Move descriptor start by 16 bytes | 96.288 | 31.57% slower, five launches |
| Move descriptor start by 32 bytes | 73.472 | Within 0.4% |
| Pad each strip by 16 bytes | 85.376 | 16.66% slower, five launches |
| Pad each strip by 32 bytes | 73.824 | Within 0.9% |
| Change block size to 1, 8 or 128 | 78.816 / 73.024 / 73.344 | One tile per block lost 7.70% |
| Read one row per run | 105.472 | 44.12% slower |
| Reverse or visit even runs first | 74.336 / 73.344 | Neither improved the median |

Moving the start by 16 bytes splits every 32-byte run across two aligned 32-byte sectors. Padding a strip by 16 bytes does this on alternate strips. On Groups the original and shifted medians were identical at 74.368 μs. The same exception count can therefore have very different sensitivity to alignment. Adjacent active lanes can share the sectors at their boundaries.

## Exactness

Each tile holds 64 depths in [0, 65,535]. One query counts positions where depth is **greater than or equal to** a receiver plane. The producer fits integer slopes `a,b` by dividing two corner differences by seven with truncation. Let `L` and `H` be the minimum and maximum of `depth − ax − by`. The residual `e = depth − (L + ax + by)` lies in `[0, H−L]`. A receiver `c + dx + fy` passes precisely when

```text
e >= (c − L) + (d − a)x + (f − b)y.
```

The integer comparison uses signed 32-bit arithmetic throughout the tested domain. Take the extrema of the right hand side over the four corners. Return 64 for a maximum at most zero, 0 for a minimum strictly greater than `H−L`, otherwise evaluate all 64 comparisons. These extrema need two signed slope tests per axis. The proof works for any integer fitted slopes within the arithmetic range. All proof variants use this same summary.

If `H−L` fits in four or eight bits, the corresponding kernel compares those exact unsigned residuals directly. **No ceiling, quantization or tolerance is involved.** Otherwise that tile uses its raw 16-bit values in a separate array. The narrow slot is never read on overflow. The producer checks all encoded values and their reconstruction and includes ranges 15, 16, 255, 256 and tiles containing both 0 and 65,535. An independent 64-bit CPU loop checks every output after every dispatch used for timing, including warmup rounds. A separate check run poisons the output.

## Storage and execution

- Every case runs 131,072 queries with 128 threads per group. The largest surface has 131,072 tiles. Raw depths occupy 32 MiB in 32-bit words and 16 MiB in half words. The 8-bit and 4-bit primary arrays are 8 and 4 MiB. **Both narrow methods retain a full 16 MiB backup.** This isolates query cost with a simple exact fallback. Neither achieves lower total allocation than the 16-bit proof. All proof variants add a 2 MiB summary. Queries and results are 1.5 MiB and 0.5 MiB. The harness holds multiple layouts at once.
- Default 16-bit packing stores two consecutive rows of one tile in a 32-byte run. Group 32 tiles together and place their first runs side by side, then their second runs, and so on. `linear` uses blocks of one. `row` shortens each run to one 16-byte row. `pad16` and `pad32` add bytes after each strip of 32 runs. `shift16` and `shift32` change the descriptor base only. The build requires byte-identical SPIR-V for the shift controls. All slots rotate by one between launches. `reverse` visits the four two-row runs in descending order. `evenOdd` visits 0, 2, 1, 3.
- The 32-bit proof stores eight depths per run, using the same 32-tile grouping. The 8-bit variant stores 32 consecutive residuals in a run, the 4-bit variant stores all 64. This comparison changes the amount of decoding and loop expansion as well as the footprint. The three direct controls use the 32-bit, 16-bit two-row and 16-bit one-row cases without the summary.
- Regular surfaces use a residual span of 10. Thin, Half and All require exact evaluation on 1/8, 1/2 and all queries. Groups places the same logical Half input into whole subgroups. Repeat uses another seed. Small reuses 2,048 tiles 64 times at changing receiver positions and slopes. Edges, Bytes and Wide use half unresolved and the same seed, with deliberately different residual spans. Unresolved is a property of the proof. It need not imply a mixed answer.
- In Edges, 8,192 of 65,536 unresolved queries require 16-bit backup with the 4-bit scheme. Those exceptions share a subgroup with ordinary residual reads in 3,536 of 4,096 groups. For the 8-bit scheme 4,096 queries overflow. In Bytes all unresolved tiles exceed four bits, none exceed eight. In Wide both schemes use backup for **all** unresolved queries. The [subgroup diagnostic](sustained/check.csv) executes separately and checks 32-lane vote counts against the CPU, including which lanes require the wide path.
- The [driver statistics](sustained/stats.csv) report 24 registers for the default 16-bit method, 27 for 8-bit and 56 for 4-bit. Register count alone would have rejected some good cases. Cache hits, DRAM traffic, achieved occupancy, local spill traffic and clock frequencies were unavailable. Alignment effects are consistent with the [earlier sector model](../layout-search/), which cannot identify the hardware cause.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save new-short
python bench.py --run --sustained --save new-long
```

Use Python 3.10+ for replay. To rebuild, use an x64 MSVC developer prompt with `VULKAN_SDK`. Recorded with Windows, GTX 970 driver 582.78, MSVC 19.44 `/O2 /arch:AVX2`, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. All 18 modules passed SPIR-V validation. A separate run exercised synchronization validation. The shared host now accepts up to 16 descriptor sets so all 12 layouts can remain resident.

Each protocol uses five shuffled launches, nine surfaces, 17 measured methods, two randomized warmup rounds and seven timed rounds per surface. The longer protocol adds 1,024 direct 32-bit filters in batches of 32 with synchronization **after uploading each surface** and before the randomized rounds. No system settings change. Across the two protocols the archive holds 10,710 intervals. Report the median of five per-launch medians and pooled p95 at rank 34 of 35. A launch win compares matched medians. Timers bracket the compute dispatch. Generating layouts, building the summaries, uploading, pipeline creation and reading back results are separate. These measurements cannot establish that a producer should pay to pack the residuals.

**Follow-up.** [Charging for packing](../residual-sequences/) tests the complete GPU sequence and a direct control that shares each depth load among several ready receivers.

[Generator and encoder](fixture.hpp) · [CPU checks and dispatch](pack.cpp) · [Shader](filter.slang) · [Variant plan](build.py) · [Replay](bench.py) · [Short regular](results/regular.csv) · [Short overflow](results/overflow.csv) · [Long regular](sustained/regular.csv) · [Long overflow](sustained/overflow.csv)
