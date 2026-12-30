# Let idle GPU lanes share the remaining taps

**A single unresolved query in each 32-lane subgroup took 40.096 μs when the subgroup shared the taps, down from 58.784 μs with the previous tuned shader.** That is a 31.79% reduction with exactly the same depth layout and answers. The best choice changed with the distribution of work. A global queue usually cost more than it saved.

These are GTX 970 query times for 131,072 8×8 filters. Depth and plane summaries are already in place. This study measures the work after that setup. See [measured build costs](../shadow-reuse/) and [the original layout search](../layout-search/).

## What changes inside a subgroup

The proof reads a summary for each query. Resolved lanes can write 0 or 64. Each remaining query needs the exact number of passing taps. A ballot gives each subgroup the bit mask of unfinished queries.

- **Branch.** Each unresolved lane evaluates all 64 taps itself. The same loop without a proof is the direct control.
- **Local 32.** If exactly one query remains, broadcast its index and receiver. The 32 lanes take two neighboring taps each and reduce their counts with a subgroup sum. Only lane zero stores the result. Otherwise use ordinary branching.
- **Local 8.** For one through four unfinished queries, assign each to eight lanes. Select their source lanes in order of the set bits. Each lane evaluates one row. Three shuffle additions reduce the counts within each set of eight. Only the first lane of each active set writes. More than four unfinished queries use ordinary branching.
- **Global queue.** Each active subgroup reserves consecutive slots with one atomic add and updates the indirect dispatch size with an atomic maximum. A prefix count places each query ID in its own slot. A second kernel takes one, eight or 32 lanes per queued ID. The timer includes resetting counters, building the list, barriers, indirect launch, gathering receiver inputs again and scattering counts to original slots. The indirect grid uses two rows to fit the largest dispatch. Empty groups and a partial last workgroup are valid.

All paths use eight consecutive depths per tile row and four-word loads. The depth working set is 32 MiB or 512 KiB. The queue holds up to 131,072 four-byte IDs plus a 128-byte header. CPU data generation, initial uploads, summary construction and validation are outside the GPU interval. The code targets 32-lane subgroups with consecutive local lane numbering. The check run explicitly verifies the mapping and every lane's membership and active count. A different subgroup width or mapping needs a different implementation.

## Initial experiment

Medians in μs with 128 threads per workgroup. Each row has the same number of queries. The fraction refers to the number needing the exact fallback.

| Distribution | Branch | Local 8 | Local 32 | Queue 1 | Queue 8 | Queue 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero | 27.104 | 26.656 | 26.624 | 31.872 | 31.872 | 31.872 |
| 37 total | 30.144 | 27.456 | 27.328 | 37.408 | 35.168 | 34.784 |
| Exactly 1/32 | 63.264 | 41.056 | 38.880 | 62.816 | 66.368 | 63.136 |
| Random 1/32 | 51.488 | 39.200 | 42.880 | 54.592 | 58.080 | 57.984 |
| Exactly 4/32 | 66.496 | 52.448 | 67.104 | 84.352 | 72.512 | 94.144 |
| Random 4/32 | 66.272 | 55.360 | 64.960 | 87.296 | 80.416 | 99.968 |
| Full groups, 4/32 overall | 52.640 | 52.512 | 52.576 | 61.536 | 63.584 | 88.704 |
| Random half | 121.120 | 121.376 | 121.696 | 158.304 | 151.744 | 258.400 |
| Full groups, half overall | 122.272 | 122.400 | 122.624 | 141.472 | 144.064 | 246.784 |
| All | 214.432 | 214.368 | 214.144 | 244.576 | 251.392 | 458.400 |
| Small, random 4/32 | 58.400 | 42.400 | 57.344 | 48.512 | 53.120 | 80.896 |
| Small, random half | 65.088 | 65.152 | 65.184 | 101.568 | 96.320 | 211.136 |

**The same number of unfinished queries can offer very different opportunities.** Exactly four per subgroup made all 4,096 groups eligible for local sharing. Random placement produced 246 singletons and 2,336 groups of two through four. With whole groups, 512 groups were fully active and 3,584 empty. None could profit from redistribution. The small sparse case is a genuine queue win over ordinary branching, though local sharing was faster still.

**Workgroup size.** For local 32 on the single-query case, 64, 128 and 256 threads took 41.760, 38.880 and 38.400 μs. For local 8 on random 4/32 the same sizes took 56.352, 55.360 and 59.104 μs. Across the twelve equally weighted fixtures, the best fixed choice was local 8 at 128 threads, 71.699 μs. The best global queue averaged 91.584 μs with eight lanes and 256 threads.

## New seeds and the stronger baseline

The follow-up recompiles the actual [search winner](../layout-search/search.slang) with `WIDTH=8 LOAD=4 ROWS=2 ACC=1 GROUP=128 PROOF=1`. This matters because the original early-return control often beat the ordinary branch above. A hybrid shares one unresolved query across the entire subgroup, uses groups of eight when two through four remain, and otherwise branches. The input seeds increase by 10,003. Compare numbers within this second experiment.

| Distribution | Search winner | Local 8 | Local 32 | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| Exactly 1/32 | 58.784 | 41.504 | 40.096 | 40.992 |
| Random 1/32 | 46.720 | 38.144 | 42.880 | 37.792 |
| Exactly 4/32 | 62.144 | 53.248 | 66.976 | 52.736 |
| Random 4/32 | 61.760 | 56.448 | 64.928 | 56.352 |
| Full groups, 4/32 overall | 51.200 | 52.832 | 52.512 | 52.608 |
| Random half | 120.864 | 121.856 | 121.696 | 121.696 |
| All | 214.208 | 214.464 | 214.432 | 214.336 |
| Small, random 4/32 | 53.056 | 42.272 | 57.536 | 42.112 |
| **Mean across all twelve** | **75.760** | **71.899** | **75.155** | **71.611** |

The hybrid saved 5.48% across these equally weighted inputs. On random 1/32, its launch medians ranged from 37.312 to 38.368 μs and p95 was 39.616 versus 47.456 for the search winner. On exactly 1/32, local 32 won all five launches, with p95 of 41.440 versus 59.520. Full groups and denser work generally lost a little. When every query needed fallback the direct control took 208.768 μs and won. A workload concentrated in those regimes would favor a different decision.

## Reproduction and limits

[Shaders](lanes.slang) · [Driver and reference](lanes.cpp) · [Primary observations](results/timings.csv) · [Subgroup census](results/check.csv) · [Registers](results/stats.csv) · [New seeds](stress/timings.csv) · [New census](stress/check.csv) · [New registers](stress/stats.csv)

Run `python bench.py --detail` and `python transfer.py --detail`. To rebuild either, add `--check-only` or `--run --save fresh` in an x64 MSVC prompt with `VULKAN_SDK` set. Use a different fresh directory for each. Keep the neighboring hardware studies in place.

- GTX 970, driver 582.78, MSVC 14.44 `/O2 /arch:AVX2`, Vulkan SDK 1.4.370.0, Slang 2026.23.1 `-O3 -profile sm_6_6`. The two experiments used 33 and seven validated modules. Separate synchronization validation runs passed. Five shuffled launches each use two warm-ups then nine measured rounds. The median of five launch medians and pooled nearest-rank p95 summarize 45 observations. The two runs contain 11,340 and 3,240 timings.
- The CPU counts all 64 comparisons with a 64-bit reference. Two checked rounds compare 66,060,288 primary outputs and 18,874,368 additional outputs. Every queue must have exactly the expected indirect dimensions, set of query IDs and count, without duplicates. The query distribution, tile count and seed are recorded per scene. Small cases repeat 2,048 tiles with changing receivers.
- At 128 threads, the original search shader reported 30 registers. Branch, local 8, local 32 and hybrid each reported 32. Queue producers used 21, with consumers at 31, 26 and 19 for one, eight and 32 lanes. Fewer registers alone did not predict faster execution. No hardware cache, memory traffic, latency or occupancy counters were available.

**Next test.** Repeat on overlapping texture footprints and a different subgroup architecture. Verify lane mapping again and include building the summaries before making any recommendation about a full shadow pass.
