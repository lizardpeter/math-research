# Aim the interpolation along the gentler curve

**Two endpoints in the right direction recovered a GPU win where four corners lost.** On ripples that change direction halfway through the sequence, unrolled direct shading took 269.800 μs. The original four-corner shader took 363.896 μs. Choosing an axis locally and tightening the height-dependent bound took 220.436 μs, including the choice. The peak phase fell from 283.744 to 231.424 μs. The experiment uses eight colored panels and the full-rate moving highlight from the [curved surface study](../curved-reuse/).

**Both changes mattered.** Tightening the four-corner test alone still cost 300.780 μs. Choosing an axis but keeping the original bound cost 358.028 μs. Together the two changes let every interior pixel interpolate. The tighter bound eliminated fallback in all modeled interior groups on that sequence.

## Results

Times are in microseconds for one 1024×512 shading dispatch on a GTX 970. The last two columns compare local selection against unrolled direct shading. The paired statistic divides within the same phase, launch and round before taking the median.

| Surface | Direct | Four corners | Tighter corners | Rows | Columns | Local | Local loose | Mean saving | Paired median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Smooth | 275.864 | **165.596** | 167.316 | 209.060 | 208.032 | 225.388 | 224.780 | 18.30% | 18.29% |
| Ripples | 283.296 | 383.616 | 316.784 | 362.224 | **213.832** | 227.636 | 370.420 | 19.65% | 18.42% |
| Axis change | 269.800 | 363.896 | 300.780 | 275.064 | 272.860 | **220.436** | 358.028 | 18.30% | 18.25% |
| Moving patches | 290.408 | 392.508 | 359.428 | 328.956 | 323.520 | **271.880** | 386.276 | 6.38% | 2.69% |
| Crossed waves | **286.348** | 384.468 | 389.372 | 366.372 | 364.236 | 381.340 | 381.568 | −33.17% | −33.16% |
| Steps | **274.088** | 358.268 | 360.372 | 345.868 | 294.620 | 314.184 | 313.432 | −14.63% | −14.63% |
| Spikes | 283.132 | **214.348** | 216.348 | 278.116 | 257.296 | 299.384 | 298.776 | −5.74% | −4.87% |
| Wipe | 277.876 | 272.584 | 274.580 | 289.664 | **259.156** | 279.236 | 279.396 | −0.49% | −1.41% |
| Rotating wave | 286.264 | 346.064 | 319.020 | 293.396 | 291.856 | **241.896** | 300.120 | 15.50% | 18.16% |
| Moving rings | 271.624 | 334.508 | 314.784 | 321.020 | 250.396 | **229.948** | 291.164 | 15.34% | 15.36% |

[Trials for the first five surfaces](results/first.csv) · [Trials for the last five](results/second.csv) · [Phase detail and checks](bench.py)

**Variation was material.** With the axis change, the five launch means ranged from 275.072 to 296.884 μs direct and 224.640 to 242.644 μs local. Taking medians within phases before averaging can give a smaller number than any individual launch mean. The two procedures aggregate timing variation differently. Use comparisons within a study. Paired savings on this case spanned 17.96–18.56% from the 10th to the 90th percentile. The pooled p95 fell from 326.624 to 267.168 μs.

**Two new shapes.** The rotating wave and moving rings were added after the exploratory run, with the seven shaders unchanged. The local method beat direct in five of five launches on each. Rings had a local peak of 240.416 μs against 283.392 μs direct. The rotating wave still had individual losing rounds. Its paired 10th percentile was −4.82%. These are synthetic motions on the same device.

**Where it breaks.** For crossed waves 99.998% of the modeled interior groups had fallback in at least one lane. Local shading took 381.340 μs and its peak rose to 435.936 μs against the 326.272 μs direct peak. On the smooth case four corners saved more work. For a known stable direction, fixed columns beat paying for local selection on the original ripples.

**Correctness.** All 293,601,280 pixels across the 560 validation outputs matched the CPU's geometric decision and passed the [same error limits](../curved-reuse/#accuracy). Each locally selected value was additionally checked against its fixed-direction counterpart with a per-channel tolerance of one millionth. The maximum diffuse error against double precision was 0.000013410. Peak total RGB error was 0.000017723. The highlight magnitudes agreed with unrolled direct shading throughout.

## Reorient the samples

In every 4×4 tile, evaluate the incident RGB field either at the two endpoints of every row, or at the endpoints of every column. The eight endpoints can serve at most eight other pixels. At most half of the lighting evaluations can be skipped. Four-corner interpolation can skip twelve, but depends on small height residuals along **both** axes.

The [local shader](direction.slang) loads 128 surface records in row-major order into workgroup memory. Within each tile estimate curvature in each direction by summing the absolute centered second differences of stored height at (1,1) and (2,2). Select rows if the horizontal estimate is smaller, columns otherwise. This is a performance heuristic. Each candidate pixel still needs to pass the following geometric test. The only information used for a decision is the current tile.

**Two independent changes.** The experiment also varies the derivative constants in the [previous bound](../curved-reuse/#why-curvature-changes-the-test). For the eight panels, use each emitter's actual height to bound the first and second derivatives. When the pixel and all its chosen endpoints have height at most $3/4$, the largest required $L$ and $Q$ over the RGB channels are approximately 0.123983 and 0.0630411. Use $L=1/8$ and $Q=5L/8$ there. Else use the original $L=1/4$ and $Q=5L/8$. The [reader](bench.py) verifies the inequalities and integer thresholds with exact fractions.

For an interior pixel at index $i=1$ or 2 between two endpoints, let $u,v$ be the endpoint heights minus its own height, in units of $1/65536$. The test is

$$
524288 |(3-i)u+iv| + 5[(3-i)u^2+iv^2+6\cdot65536]
\le \left\lfloor 24\cdot65536^2\cdot0.00003/L\right\rfloor .
$$

The horizontal or vertical second moment is $i(3-i)/65536=2/65536$. Weight numerators now sum to three. The shader caps absolute differences at 2048 before squaring and caps the absolute numerator at 48 before scaling. Any value outside those caps takes the direct path. The two right-hand sides are 24739011 and 12369505. The same coefficient choice applied to the four-corner shader uses 74217034 and 37108517. The geometric error budget stays fixed.

**Controls.** The direct control is the faster unrolled eight-light version. The original and tightened four-corner shaders test only the effect of the bound. Fixed rows and fixed columns both use the tighter test. Local and loose both pay to choose a direction. Only local uses the tighter test. All methods use identical full-rate materials and highlights. Refer to the [surface generator](../curved-reuse/surface.hpp) and [test harness](lines.cpp) for the exact inputs and checks.

## Reproduce

Use `python bench.py --detail` for the measurements, group counts, paired launch ranges and phase breakdown. For a new run follow the [build instructions](../curved-reuse/#reproduce) from this directory. Keep the adjacent curved-surface study and shared Vulkan headers. `python bench.py --check-only` checks the hardware implementation. `python bench.py --run --save fresh` runs the full study.

The GTX 970 used driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 `-O3 -profile sm_6_6` and MSVC 14.44 `/O2 /arch:AVX2 /openmp`. Each invocation reads a resident 4 MiB surface and writes an 8 MiB image. It includes selection, scratch memory, barriers and fallback. CPU generation, upload, readback and pipeline creation are outside the timed pass. All seven shaders passed SPIR-V validation and a separate synchronization validation run. Five launches shuffle fixture and method order, each with two warm-ups and nine recorded rounds per fixture. Each phase value is the median of launch medians. The table averages eight equally weighted phase values and separately gives the largest. Pooled p95 uses nearest rank over 360 samples per row and method.

The [compiler statistics](results/stats.csv) show 47 registers for fixed rows and columns and 48 for every other method. The four-corner implementations use 1,280 bytes of shared memory, fixed lines 2,560 and local variants 3,584. Each group has 128 threads. For lines, the first two groups of 32 workers shade endpoints. The others each process one of the two interior positions. The [checks](results/check.csv) count fallback in those latter groups of 32 adjacent thread indices. This count models branch participation on the tested device. Cache, active-lane, occupancy, stall and bandwidth counters were unavailable.

**Next test.** Estimate the fraction of groups requiring fallback with a few probes from the current surface. Time a selector that pays for those probes, synchronization and different pipelines. Preserve the error gate inside every approximate method even if the selector mispredicts the faster path.
