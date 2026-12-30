# How many queries pay for a shadow summary?

The [previous forecast](../shadow-packets/LAYOUT.md#when-might-a-rebuild-pay-for-itself) predicted that one summary build would first pay off at **two batches on the GTX 970 and three on the i7-6700K**. Both predictions held for the scattered fixture with inputs already in each kernel's preferred layout. One batch is 131,072 independent 8×8 footprint queries. A batch is not a game frame.

When the GPU had to convert a one-word layout to groups of four, **doing the conversion and building the bounds in one dispatch** moved the first tested win from eight batches to four. The margin at four was only 12.10 μs. When all footprints needed full filtering, direct evaluation won at every tested sequence length.

[Query sequence](sequence.cpp) · [GPU conversion and fused build](prepare.slang) · [Vulkan setup](device.hpp) · [Shared CPU kernels](../shadow-packets/packets.hpp) · [Shared query shaders](../shadow-packets/packets.slang) · [Runner](bench.py) · [CPU trials](results/cpu.csv) · [GPU trials](results/gpu.csv)

## Whole sequences, including one build

Times are microseconds for the **entire sequence** on the 32 MiB scattered slope fixture. Each cell is the median of five launch medians. Each launch contributed nine rounds per condition. Every comparison uses the same ordered receiver inputs.

| Batches | GPU direct, packed | GPU build once, packed | CPU direct AVX2 | CPU build once, ready input | CPU build once, convert receivers |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200.90 | 296.13 | 1456.4 | 2372.3 | 2595.1 |
| 2 | 397.63 | 370.40 | 2936.6 | 3036.1 | 3428.8 |
| 3 | 597.54 | 446.56 | 4338.6 | 3595.8 | 4222.7 |
| 4 | 794.43 | 526.56 | 5876.5 | 4193.8 | 5053.5 |
| 8 | 1588.86 | 838.72 | 11753.1 | 6559.7 | 8205.0 |
| 16 | 3175.42 | 1467.46 | 23599.8 | 11380.1 | 14549.7 |

At two GPU batches the forecast left 27.008 μs. The difference of measured medians was **27.232 μs**. At three CPU batches it predicted 730.3 μs and the difference was **742.8 μs**. This tests the cost model on closely related inputs using the same hardware. It does not validate the thresholds on other scenes or devices.

The GPU launch medians at two batches ranged from 368.67 to 371.17 μs for reuse. Its pooled p95 was 376.35 μs versus 402.72 μs for direct. At three batches the CPU reuse launch medians ranged from 3542.6 to 3628.8 μs. Its pooled p95 was 4053.1 μs versus 5380.9 μs for direct. Both won in all five launches at those batch counts. CPU receiver conversion reduced the three-batch median saving to 115.9 μs.

## Starting from the same interleaved GPU depth buffer

| Batches | Direct in place | Build in place | Convert then direct | Convert then build | Convert and build together |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 205.28 | 430.56 | 658.02 | 755.71 | 556.61 |
| 2 | 402.43 | 642.40 | 855.42 | 827.42 | 631.84 |
| 3 | 599.10 | 853.63 | 1052.35 | 907.68 | 704.90 |
| 4 | 798.85 | 1064.70 | 1251.26 | 986.27 | **786.75** |
| 8 | 1595.94 | 1907.39 | 2043.81 | 1295.68 | **1097.06** |
| 16 | 3193.82 | 3593.47 | 3631.10 | 1924.22 | **1716.96** |

The conversion changes which 32-bit depths are neighbors. The fused shader calculates min/max residuals in the loop that writes the converted depths. That removes a separate pass over the newly packed buffer. It still has to write 32 MiB of converted data. At four batches its launch medians ranged from 785.12 to 787.39 μs, with pooled p95 of 795.01 μs versus 804.51 μs for direct in place. At eight batches it saved **31.3%** over direct in place. This run skipped five through seven batches. The [stage and memory follow-up](../shadow-stages/) measured them and found the first win for the separate path at six.

**A counterexample to always packing.** With grouped difficult tiles at eight batches, keeping scalar words and building in place took 597.34 μs. Converting and building together took 861.66 μs. With rough depth at 16 batches, even prepacked data with one build took 3580.42 μs against 3175.42 μs direct. Coherence and fallback frequency belong in any policy for choosing the representation.

## Controls and checks

- The [previous study](../shadow-packets/) defines the proof and memory layouts. Depth stays fixed for one sequence. Batch zero matches its large fixture. Later receiver intercepts use offsets from −2 to +2 around the generated base with MT19937 seed 24017. The slopes stay fixed. Scattered and grouped cases retain 87.5% coverage. The rough case has no early exits.
- CPU `row` and `packet` are direct AVX2 controls. `reuse` builds a plane summary from contiguous depth rows once and uses prearranged receiver packets. `packedFromRows` includes conversion of row receiver records for every batch. `rowProof` uses the same row inputs directly with a scalar test and vectorized fallback.
- GPU `wide` and `reuse` begin with packed depth. From interleaved words `full` evaluates directly, `nativeProof` builds once in place, `convertDirect` pays the conversion cost once for the direct path, `convertProof` converts then builds and `fusedProof` combines those two steps. Both devices also measure `ready` with a preexisting summary and `rebuild` with a full build every batch.
- Each sequence has a single clock interval. GPU timestamps enclose all dispatches and required barriers. The base workgroup selects disjoint receiver and output buffers for each batch. CPU wall time includes the kernel loop. Persistent allocation, input generation, initial upload, verification and presentation are excluded. No runtime sort is performed.
- The input depth array is 32 MiB. The plane summary is 2 MiB. Conversion paths retain another 32 MiB for packed depths. Receivers and outputs use 1.5 MiB and 0.5 MiB per batch. The harness holds extra variants and staging allocations so they can be compared without allocating inside a trial.
- A separate correctness run compares every query of 16 batches for seven CPU and nine GPU methods against independent 64-bit comparisons. It also checks four successive changes to single depths on separate scattered tiles, at the three fitted corners and one interior sample. Each changes a formerly uniform tile's count by exactly one. The packed GPU buffer is checked word by word. All checks passed. Rebuilding after each edit tests invalidation correctness with full updates. Incremental change detection remains open.

## Reproduce

Use `python bench.py --detail` to inspect the CSVs with the Python standard library. The report includes paired launch wins and nearest-rank pooled p95 over 45 trials per cell. For new tests use the same Windows x64 MSVC developer prompt and SDK setup as the [packet benchmark](../shadow-packets/#reproduce). Set `VULKAN_SDK` or supply `--sdk`. Keep the adjacent `shadow-packets` folder for the shared source.

```sh
python bench.py --check-only
python bench.py --run --save my-run
python bench.py --read my-run --detail
```

The recorded run used a single CPU thread on an i7-6700K and a GTX 970 with driver 582.78, MSVC 14.44 with `/O2 /arch:AVX2`, Vulkan SDK 1.4.370.0 and Slang 2026.23.1 with `-O3 -profile sm_6_6`. Eight SPIR-V modules passed validation. A separate Vulkan synchronization check found no reported errors. Five pairs of launches alternated which device went first. Each scene used two warm-up rounds, then nine measured rounds with method and length shuffled using seed 9629. The 12,960 measured sequences cover three scenes, six lengths and sixteen device-specific methods.

## Next question

How often can the depth change before reuse loses? Charge for discovering changed regions and updating both the converted data and the proof. Compare scattered edits with moving contiguous regions. Retain direct filtering when updates are frequent or the proof rarely succeeds.
