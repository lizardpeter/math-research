# When does skipping shadow comparisons save time?

**The same 87.5% success rate can make a filter faster or slower.** With a 32 MiB depth array and a ready-to-use depth summary, the same GPU shader took 53 μs when difficult tiles were grouped and 222 μs when they were scattered. Packing four taps together and changing the shader's loads and accumulation brought the scattered case down to 78 μs. Rebuilding the summary on every pass pushed it up to 297 μs, above the best direct control at 201 μs.

The [layout walkthrough](LAYOUT.md) illustrates the two memory orders, the active lanes and the difference between the 2.84× and 2.57× comparisons. It also estimates how many batches might pay for the build.

This test isolates the 8×8 shadow comparison from the [depth bounds study](../../geometry/depth-bounds/). It measures a fixed box of 64 point comparisons per query. All outputs must exactly match the integer reference. It does not implement a complete soft-shadow algorithm, filtered texture hardware or an application frame.

[CPU and Vulkan harness](packets.cpp) · [Slang shaders](packets.slang) · [Build and analysis](bench.py) · [CPU times](results/cpu.csv) · [GPU times](results/gpu.csv) · [Lane census](results/audit.csv) · [Shader statistics](results/stats.csv) · [Assembly audit](results/assembly.csv)

## Measurements

Times are **microseconds for 131,072 queries**. Each cell is the median of five launch medians, with 15 measured rounds per launch. Each implementation has a native input layout provided in advance. The control is the fastest tested direct method for that device and case. The packet method uses the same plane proof and interleaved depth words on both devices. The revised methods are `hybrid` on CPU and `widePlane` on GPU. The last column charges the revised method for constructing its own summaries once per batch.

| Device and depth footprint | Hard tiles | Best direct | Packet proof | Revised, ready | Revised, rebuild |
| --- | --- | ---: | ---: | ---: | ---: |
| CPU, 512 KiB | Grouped | 720.00 | 170.50 | 186.20 | 214.30 |
| CPU, 512 KiB | Scattered | 709.60 | 758.60 | 269.10 | 284.70 |
| CPU, 32 MiB | Grouped | 1474.60 | 382.00 | 346.00 | 2156.40 |
| CPU, 32 MiB | Scattered | 1461.40 | 1807.60 | **617.30** | 2419.30 |
| GPU, 512 KiB | Grouped | 103.23 | 27.71 | 27.20 | 35.52 |
| GPU, 512 KiB | Scattered | 102.88 | 110.24 | 57.31 | 65.34 |
| GPU, 32 MiB | Grouped | 201.18 | 53.15 | 52.00 | 269.76 |
| GPU, 32 MiB | Scattered | 200.83 | 222.08 | **78.08** | 296.58 |

These are the sloped receivers. In the large scattered case, ready summaries helped in all 75 paired rounds on each device. The CPU launch medians for the revised method ranged from 603.0 to 624.2 μs. The GPU range was 77.89 to 78.11 μs. The respective pooled 95th percentiles were 896.70 and 80.93 μs, compared with 1707.50 and 204.29 μs for direct. The pooled percentile uses nearest rank and describes these trials only.

**Where it fails.** Rough tiles force every query to fall back. On the large array the revised CPU method took 1509.4 μs against 1476.2 μs for direct. The revised GPU method took 212.9 μs against 200.9 μs. On flat, grouped tiles a simple min/max test can be enough. The small GPU case took 25.57 μs with min/max against 27.33 μs for the revised plane method.

## What was held constant

Each query counts the samples where an integer depth $S$ is at least the receiver plane $R(x,y)=r+ux+vy$, for $x,y$ from 0 through 7. At equality the sample is lit. The plane summary stores four signed 32-bit words. Two are the endpoint differences $d_x=S(7,0)-S(0,0)$ and $d_y=S(0,7)-S(0,0)$. The other two are the minimum and maximum of $7S-d_x x-d_y y$ over **all 64** taps. Adding the extrema of $(d_x-7u)x+(d_y-7v)y-7r$ gives conservative bounds on $7(S-R)$. A nonnegative lower bound proves 64 hits. A negative upper bound proves zero. Uncertain results get the full filter. The min/max control uses two words and no slope. All generated intermediate values fit signed 32 bits.

The generator uses MT19937 seed 72031. In each block of 256 flat or parallel sloped tiles, 224 are uniformly lit or shadowed and 32 straddle the receiver. Three corner perturbations are zero to make the fitted slope exact. This is a controlled test of execution and layout, with deliberately favorable geometry for the proof. Real surfaces will have different coverage. The rough control forces every tile to straddle the threshold.

- **Grouped** places all 32 difficult tiles together. **Scattered** transposes the same block so every eight tiles include one difficult tile. Both orders contain the same logical inputs. Consecutive threads still access consecutive tile indices.
- With grouped inputs 14,336 of 16,384 eight-query CPU packets can skip the filter, and 114,688 GPU lanes belong to entirely resolved subgroups. With scattered inputs both counts drop to zero. A separate GPU dispatch uses a subgroup ballot to observe fallback membership. Its instructions are absent from the timed shaders.
- The small case revisits 2,048 tiles 64 times, with slight receiver offsets. The large case uses 131,072 distinct tiles once each. This changes both locality and the number of queries served per summary. A second query to the same tile can still require distinct comparisons.

## CPU and GPU strategies

**CPU.** The `scalar` and `row` controls keep each tile contiguous. The latter compares eight columns per AVX2 vector. `rowPlane` checks a scalar proof first. The `direct`, `rangeTest` and `plane` packet kernels process eight receivers per vector on interleaved depths. If any receiver is unresolved, `plane` evaluates all eight and blends the results. The `hybrid` path also proves eight receivers at once, then walks only the unresolved bits. For each one it reuses all eight lanes across contiguous columns of that single tile. This trades extra control flow for more useful work per vector. The compiled scalar loop had no YMM references or packed compare instructions. The AVX2 loops contained packed comparisons. The assembly CSV contains static counts only.

**GPU.** Workgroups contain 128 threads. This device reported 32 lanes per subgroup. The `direct` and `plane` kernels unroll the eight columns but loop over rows. `full` and `fullPlane` unroll both axes. `rangeTest` uses plain min/max. `wide` and `widePlane` place four consecutive taps per tile in an `int4` before advancing to the next tile. There is one thread per query. This changes the loads and the arithmetic schedule, without changing the samples evaluated. The `fresh` variants include building the relevant bounds and, on the GPU, a compute barrier before the query dispatch.

The Vulkan driver reported 28 registers for `direct` and 40 for `full`, with binary sizes of 1,536 and 7,680 bytes. On the large scattered ramp case they took 210.85 and 206.02 μs. Minimizing the register count alone would miss that small win. `wide` used 24 registers and `widePlane` used 26. These are pipeline statistics from a separate capture run. The driver also returned 68,719,476,736 for “Local Memory Size” on every kernel. That field is preserved as reported and excluded from interpretation. It cannot establish spill behavior here.

## Memory costs and interpretation

A direct batch requests 32 MiB of depth payload, 1.5 MiB of receiver data and 0.5 MiB of output. Reused plane summaries add 2 MiB of logical reads per batch. With 87.5% uniform tiles, useful fallback depth payload is 4 MiB. The original AVX2 packet implementation still reads the full 32 MiB when scattered. The hybrid path reads only the 4 MiB of unresolved tile data. The plane summary storage is 32 KiB for the small array or 2 MiB for the large array. A full rebuild must process the entire input depth array.

A simple **address model** helps explain the GPU layout experiment. Assume aligned 32-byte memory sectors and four active lanes spaced eight lanes apart in a subgroup. Fetching one 4-byte tap per active lane touches four sectors per instruction, repeated 64 times. Fetching four adjacent taps per active lane touches four sectors per instruction, repeated 16 times. That gives 256 versus 64 sector requests per subgroup before caching or merging. The model assumes the loads stay grouped as written. Actual transaction counts require hardware counters.

The harness measures wall time on one CPU thread and GPU timestamp intervals. It does not directly measure cache hit rates, DRAM bandwidth, load latency, stalls, occupancy or spill traffic. The sizes and payloads above describe logical data. The GPU uses storage buffers. Converting or sorting an existing image into these layouts, uploading it from the CPU or rebuilding mostly unchanged tiles could change the outcome. No such conversion or sorting is included in the times.

## Reproduce

Run `python bench.py` in this directory to check the recorded CSVs and print all results, launch ranges and pooled percentiles. The columns in `cpu.csv` and `gpu.csv` after `round` are microseconds. Each row is one shuffled comparison round. The files use the Python standard library.

For new results use a Windows x64 MSVC developer prompt, an AVX2 CPU, a discrete Vulkan 1.2 GPU supporting compute timestamps and subgroup ballots, and a Vulkan SDK with Slang. Set `VULKAN_SDK` to the SDK root or use `--sdk`.

```sh
python bench.py --run --launches 5 --rounds 15 --save my-run
python bench.py --read my-run
```

The recorded machine used an Intel Core i7-6700K, GeForce GTX 970, driver 582.78, MSVC 14.44 with `/O2 /arch:AVX2 /FAs`, Vulkan SDK 1.4.370.0 and Slang 2026.23.1 with `-O3 -profile sm_6_6`. The runner checks each SPIR-V module and uses a temporary build directory. The first discrete GPU is selected. The optional `VK_KHR_pipeline_executable_properties` capture runs outside timing. A separate validation run used the Khronos layer with synchronization checks.

Each device had five separate timing launches. The first pair ran CPU then GPU and later pairs alternated the order. Per fixture the CPU warmed up for three rounds and the GPU for eight. Both shuffled method order with fixed seeds (2589 and 7449). This gives **15,000 measured trials**. GPU commands ran serially with a queue wait outside each timestamp interval. The CPU used a steady clock. No affinity, clock or power overrides were applied. Input generation, target-specific initial layout, upload, pipeline creation, checks and readback were outside the timed region.

All ten methods on each device were compared with a scalar reference at every query in every fixture. Output buffers were poisoned before the checks. Summary construction was independently checked using 64-bit residuals. There were no mismatches. The driver capture, subgroup census and assembly counts reproduced in a second build on this machine.

## Next test

The [follow-up study](../shadow-reuse/) timed several query batches per build and charged for producing the layout. Next, use a real depth texture with overlapping, variable-radius footprints. Account for all bilinear taps, depth bias and borders. Measure the fraction of tiles that need updates. For rapidly changing shadows the direct kernel is a strong baseline.
