# Which neighbors need to stay together?

**Moving whole groups of 32 queries, without changing a single group member, made a shadow filter 4.44 times as expensive.** Each group still touched exactly the same logical depth blocks. Neighboring groups now had much less in common. For compact groups the same change cost just 9.50%.

The fastest remedy for a fully scrambled input was a **four-byte index per query**. It took 150.624 μs including placement, a barrier, filtering and writing each result to its original location. Filtering in the supplied order took 1,384.864 μs. The [previous wide proof](../depth-textures/) took 228.352 μs. On an already ordered input, the extra indexing pass cost 17.77% more than direct.

[Permutation generator and timers](order.cpp) · [Placement shader](repack.slang) · [Shared filter](../depth-textures/filter.slang) · [Measurements](results/timings.csv) · [Block counts](results/check.csv) · [Reader](bench.py)

## Change the order at two different scales

Every trial uses the first 131,072 queries of the previous D32 experiment, 16 comparison gathers per 7×7 filter. Every row of the following table has exactly 16,368 unresolved queries under the wide proof. Each direct path runs the entire filter regardless of the proof. Times in μs include the necessary dispatches and result stores on a GTX 970.

| Order on the open field | Blocks per 32 | Blocks per 256 | Busy groups | Direct | Wide proof | Move records | Build index |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scanline | 19.6 | 129.0 | 1,024 | **86.2** | 172.9 | 112.6 | 101.6 |
| Random inside each 32 | 19.6 | 129.0 | 1,024 | **88.3** | 174.4 | 112.8 | 101.4 |
| Shuffle intact scanline groups | 19.6 | 156.7 | 1,024 | **94.4** | 174.5 | 110.8 | 99.4 |
| Stride 8 | 110.8 | 129.0 | 4,096 | 241.3 | 182.9 | 115.7 | **105.0** |
| Shuffle intact stride 8 groups | 110.8 | 881.5 | 4,096 | 709.2 | 206.8 | 129.9 | **103.7** |
| Stride 32 | 110.8 | 252.0 | 2,048 | 297.3 | 172.4 | 120.5 | **114.0** |
| Shuffle intact stride 32 groups | 110.8 | 882.3 | 2,048 | 1,320.3 | 203.5 | 142.7 | **114.2** |
| Stride 4,096 | 110.8 | 252.0 | 2,048 | 254.1 | 196.2 | **123.1** | 124.3 |
| Random inside each 128 | 56.1 | 129.0 | 4,060 | 178.4 | 180.8 | 116.6 | **106.0** |
| Random inside each 4,096 | 108.3 | 737.7 | 4,037 | 267.9 | 182.0 | 120.2 | **116.9** |
| Random inside each 16,384 | 110.1 | 846.6 | 4,046 | 430.1 | 182.1 | 121.6 | **119.1** |
| Global permutation | 110.7 | 881.0 | 4,037 | 1,384.9 | 228.4 | 158.5 | **150.6** |

For stride $w$, take windows of $32w$ positions. Group $g$ in a window reads positions $g + jw$ for lanes $j$ from 0 through 31. This transposes the window while keeping the next group one query away. The intact shuffle permutes all 4,096 groups after that transpose. The third family permutes individual queries inside power-of-two windows. The shuffle seed stays fixed across launches and changes for the repeat field.

- **Within a group.** Scanline and stride 8 touched the same mean of 129 distinct blocks per 256 queries. They differed from 19.6 to 110.8 per 32. Direct went from 86.240 to 241.312 μs.
- **Between groups.** The two stride 32 orders had identical totals of 453,644 distinct block visits counted separately per 32. Counted per 256, that changed from 129,032 to 451,740. Direct went from 297.280 to 1,320.320 μs. The repeat went from 296.608 to 1,332.448. The sign held in five launches on all three fields.
- **Two counts still leave something out.** Strides 32 and 4,096 have similar block counts and the same number of busy groups. Direct still differed by 43.2 μs. Neither count measures cache hits. These are distinct 8×8 logical blocks intersecting the complete footprints, including potentially zero-weight endpoints. Busy means at least one unresolved query before any reordering. Actual texture tiling, transfer sizes, stalls and residency were unavailable.

## Can we afford to put them back in image order?

Each test has exactly one query per cell of a known grid. Its cell number is `1024 * (y >> 4) + (x >> 1)`. This permits direct placement without sorting, atomics or a prefix sum. The input generator verifies that every cell occurs once. **This formula is unsafe for arbitrary rays, duplicate cells or holes.** A more general renderer would need a guarantee from the producer or a different binning method.

- `record` scatters a 16-byte query to the destination and packs the caller's index into spare bits of the phase word. Scratch is 2 MiB. Filtering reads contiguous records and scatters answers back.
- `index` scatters only the source index. Scratch is 512 KiB. The filter follows the index to the original record and uses that same index to return the answer. This adds an input dependency and can scatter query loads. The 16 gathers per query now access the image in scanline order.
- `wide` builds both min/max levels before filtering. `recordWide` and `indexWide` also pay for the placement pass and restoring output order. Neither combined method won a case. At one batch the proof setup often costs more than the remaining opportunity to save work.

| Global permutation | Direct | Wide proof | Record | Record + proof | Index | Index + proof | Index vs direct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Open | 1,384.864 | 228.352 | 158.496 | 375.424 | **150.624** | 261.824 | 89.12% saved |
| Repeat | 1,368.192 | 229.024 | 158.528 | 363.968 | **151.232** | 261.248 | 88.95% saved |
| Contact | 1,371.584 | 1,556.928 | 159.680 | 417.984 | **151.296** | 318.688 | 88.97% saved |

Index beat direct, wide and record on all five launches in these three cases. On open its pooled p95 was 160.640 μs against 1,514.208 direct and 247.232 for wide. Contact left 130,939 of 131,072 filters unresolved. No early exits are needed for indexing to help. At stride 4,096 record beat index on all five launches on each field by 0.95–1.57%. Per field, index took 23 of 27 lowest medians, direct three, record one. These counts weight the constructed orderings equally.

## Reproduce and check

`python bench.py --detail` reads the archive. Use a Windows x64 MSVC developer prompt with `VULKAN_SDK` set and run `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the sibling studies. The reference enumerates every bilinear comparison independently. It checks 63,700,992 outputs in the caller's original order. The placement checks read back every index and packed record and verify the original records were preserved. All ten modules passed SPIR-V validation. Synchronization validation ran separately. All 49 earlier depth study modules rebuilt byte-for-byte identically after adding the optional index and record paths.

Five launches used two warm-up and seven measured rounds with randomized case and method orders. The 17,010 GPU intervals include construction, barriers, all shader work and output restoration. Input permutation describes a supplied workload and is generated outside timing. Upload, persistent allocation and readback are also excluded. Report median of launch medians and nearest-rank p95 across 35 rounds. The [driver statistics](results/stats.csv) report 53 registers for direct, 47 for record and 56 for index, plus 14 in either placement pass. These paths change both memory traffic and generated instructions. Build and driver match the [atlas study](../depth-textures/).

**Next test.** Allow duplicate and empty cells. Compare coarse counting bins with the cost of sorting and preserving the caller's order. Start from irregular coordinates and keep a direct baseline.
