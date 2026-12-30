# One or two differential lighting samples per tile

**Optimize direct evaluation first.** On a smooth wave the initial direct shader took 307.520 µs. Specializing the quadrature grid and reusing row and column terms reduced that to 86.976 µs at full pixel rate. The best adaptive version then took 75.488 µs, an additional **13.21% saving**. On steps it cost 41.67% more than the specialized direct shader, even with every pixel eligible for reuse.

This is a 512 × 256 compute test with eight square panels. Each panel has its own binary visibility at each pixel. The shader evaluates that mask, RGB light color, material gain, normal and a separate sharp highlight at full resolution. Only the incident diffuse field is shared. The input supplies masks directly. There is no charge for generating a shadow map, projecting a light list or producing the input geometry.

## Optimized comparison

GPU µs. **Grid** evaluates every visible panel at every pixel with a specialized quadrature rule. **Moment** uses one center and a spatial derivative for each light in a tile. **Twin** chooses one or two heights and rejects a whole tile when its worst pixel needs direct evaluation. Both optimized adaptive methods use the grid shader for fallback. Wins count launches in which the twin median beat grid. Positive percentages mean less time.

| Input | Grid | Moment | Twin | Twin saved | Pixels reused | Grid p95 | Twin p95 | Wins |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 86.912 | 79.552 | 75.840 | 12.74% | 100.00% | 87.456 | 76.384 | 5/5 |
| wave | 86.976 | 79.520 | 75.488 | 13.21% | 100.00% | 87.520 | 76.480 | 5/5 |
| steps | 87.008 | 111.424 | 123.264 | -41.67% | 100.00% | 87.584 | 123.488 | 0/5 |
| spikes | 86.848 | 94.624 | 79.424 | 8.55% | 100.00% | 87.328 | 80.160 | 5/5 |
| noise | 86.880 | 124.224 | 96.960 | -11.60% | 0.00% | 87.200 | 97.472 | 0/5 |
| moving | 86.464 | 79.392 | 75.808 | 12.32% | 100.00% | 87.008 | 76.608 | 5/5 |
| four | 67.008 | 76.384 | 73.472 | -9.65% | 100.00% | 76.960 | 87.712 | 0/5 |
| near | 86.976 | 111.232 | 97.440 | -12.03% | 0.00% | 87.520 | 98.112 | 0/5 |
| broken | 86.816 | 129.248 | 96.896 | -11.61% | 0.00% | 87.744 | 97.536 | 0/5 |
| patch | 87.136 | 125.568 | 131.136 | -50.50% | 75.00% | 87.488 | 131.776 | 0/5 |
| offset | 64.288 | 79.424 | 75.840 | -17.97% | 100.00% | 64.800 | 76.416 | 0/5 |

- **Flat** and **wave** reuse a single height. **Steps** presents two distinct depth bands in each tile. **Spikes** puts a high point in every fourth tile. A second height makes these discontinuities tractable but costs extra field evaluations.
- **Noise** randomizes height. **Broken** presents three separated levels. Both trigger whole-tile fallback. **Patch** interleaves easy, stepped and noisy tiles. At 75% reuse it still cost 50.50% extra. A test for correctness does not predict a performance win.
- **Moving** samples a shifted arrangement of emitters and a changing visibility pattern across pixels. It is an individual snapshot. **Four** reduces the sample count from sixteen to four. **Near** lowers the light plane. **Offset** shifts the emitters and enables only two lights in each 8 × 8 patch. The direct shader can skip those hidden lights, while the tile shader sets up fields for all eight.

## Which optimization mattered?

Full-rate controls, in µs. **Direct** skips hidden lights and loops over a table of sample offsets in groups of four. **Regular** processes hidden lights too. **Table** unrolls the full sixteen-slot table with a tap-count test. **Literal** specializes the offsets in the shader. **Grid** also factors row and column terms and hoists the common height. Each computes the same quadrature.

| Input | direct | regular | table | literal | grid |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat | 306.688 | 311.040 | 312.096 | 152.960 | 86.912 |
| wave | 307.520 | 310.752 | 312.064 | 153.216 | 86.976 |
| steps | 307.040 | 311.200 | 312.384 | 153.248 | 87.008 |
| spikes | 307.328 | 311.328 | 312.192 | 152.960 | 86.848 |
| noise | 307.424 | 311.296 | 312.352 | 153.312 | 86.880 |
| moving | 286.048 | 311.296 | 291.776 | 152.512 | 86.464 |
| four | 121.760 | 123.744 | 129.792 | 99.904 | 67.008 |
| near | 307.456 | 310.944 | 312.064 | 153.088 | 86.976 |
| broken | 307.776 | 311.296 | 311.872 | 153.120 | 86.816 |
| patch | 307.424 | 310.848 | 312.256 | 153.056 | 87.136 |
| offset | 147.776 | 311.168 | 163.200 | 103.904 | 64.288 |

On the wave, unrolling the table failed to help. Encoding the regular grid directly saved about half the original cost. Row and column reuse saved a further 43% relative to literal. The grid shader reported 40 registers versus 32 for direct, 25 for literal, 64 for moment and 48 for twin. These are diagnostic counts for the tested pipelines.

Earlier reconstruction controls in the same run, in µs. **Single** differentiates at the center and falls back by pixel. **Pair** evaluates both extreme heights. **Gate** abandons the pair for an entire tile if any receiver fails. **Split** chooses between one and two heights before falling back to grid, but uses the original derivative loop. **Hold** tries a constant field with its own stricter bound. **Blind** is deliberately invalid.

| Input | single | pair | gate | split | hold | blind |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 97.312 | 99.072 | 101.632 | 104.064 | 321.536 | 96.672 |
| wave | 97.024 | 126.880 | 124.992 | 104.128 | 321.760 | 96.576 |
| steps | 326.880 | 145.920 | 144.736 | 143.680 | 321.632 | 96.832 |
| spikes | 178.656 | 121.888 | 120.768 | 101.696 | 321.664 | 96.480 |
| noise | 338.400 | 356.096 | 304.096 | 100.384 | 321.888 | 97.024 |
| moving | 97.216 | 127.040 | 124.896 | 104.128 | 301.280 | 97.024 |
| four | 83.488 | 110.304 | 113.152 | 85.056 | 127.712 | 83.712 |
| near | 327.008 | 338.624 | 304.128 | 100.640 | 321.568 | 326.176 |
| broken | 347.648 | 372.224 | 304.160 | 100.384 | 321.728 | 96.704 |
| patch | 343.488 | 293.600 | 292.960 | 165.120 | 321.920 | 96.704 |
| offset | 96.896 | 126.976 | 124.224 | 104.480 | 172.544 | 96.736 |

On the wave, 307.520 → 97.024 µs for the first center-based method looked compelling against direct. The optimized grid already took 86.976 µs. Giving both paths a specialized evaluator changed the decision again. In contrast, the original two-height result on steps did beat the table loop, but still lost to the specialized grid. Compare both sides with the same workload before choosing a method.

## Spatial model

The [first study](../../rendering/panel-irradiance/) bounds derivatives of the vector irradiance field. Earlier [curved-surface tests](../../rendering/curved-reuse/) used corners. Here the GPU evaluates the full three-dimensional Jacobian analytically and applies it to each actual surface displacement.

For a lamp sample at q and surface point p, set d = q−p, s = d·d and z = d_z. The differential contribution and derivative with respect to d are

$$
F(d)=zd/s^2, \qquad D F(d)=\frac{zI+d e_z^T}{s^2}-\frac{4z dd^T}{s^3}.
$$

At anchor a we sum F(q−a) and DF(q−a) over the panel. Reconstruct with the displacement a−p. The moment implementation accumulates the constant and linear moments of 1/s² and the constant, linear and quadratic moments of 1/s³. All panel samples share z. That allows the shader to form the derivative columns once at the end. Projecting the resulting vector onto the pixel's own unit normal, applying binary visibility and scaling by RGB and material gain preserves the per-channel bound. The CPU checks that each square lies entirely above the local shading horizon. A real crossing would require clipping or a separate path.

With ρ = |a−p| and a positive minimum vertical separation g between the light plane and both endpoints, the second directional derivative norm is at most 6/g⁴ per unit area. Total area is 2 and each channel gain lies in [0,1]. The resulting Taylor remainder is at most 6ρ²/g⁴ per channel. The hold control instead needs 4ρ/g³. The acceptance threshold is 9.8 × 10⁻⁶ before an empirical FP32 margin. This is an error bound for reconstruction of the discrete quadrature. It does not bound discretization of the continuous integral.

A group of 128 invocations covers a strip of eight 4 × 4 tiles. It reads actual positions into shared memory and finds the minimum and maximum height in each tile. The anchors use the center in x and y. For a single anchor use the midpoint in height. For a pair each receiver uses the closer extreme height. The split policy first tests the entire height range and the farthest lateral displacement, whose square is 4.5/256² in these fixtures. With a different spatial layout that term must change. A failed per-pixel test marks a tile for direct evaluation in the gated methods. Each active worker computes one panel's field at one anchor, followed by a shared-memory barrier. Each receiver then applies its own eight visibility bits. The timing includes classification, derivative evaluation, synchronization, reconstruction and all fallback work.

## Verification

The CPU recomputes full per-pixel quadrature in double precision and independently checks every reuse decision. The sign bit of the stored highlight reports whether the pixel used reconstruction. Its magnitude stores the full-rate intensity. All methods agreed with their CPU decisions. Across the twelve valid methods and eleven inputs, the worst absolute diffuse error was below 3.33 × 10⁻⁶ versus the 10⁻⁵ budget. The largest highlight error against double precision was below 6.16 × 10⁻⁶ versus 2 × 10⁻⁵ allowed. The highlight magnitudes matched direct FP32 exactly. The invalid control ignored height in the decision and exceeded the diffuse budget on all 131,072 step pixels.

**Next test.** Use the optimized direct grid for sparse visibility and difficult geometry. Test a low-cost choice between it and the moment reconstruction on coherent workloads. Charge for obtaining that decision from actual inputs and include the cost of visibility, HDR error and motion. The regular-grid timings are specific to the quadrature layout and cannot be transferred to an analytical panel integral.

## Reproduce

The recorded platform was a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V with SM 6.6 and -O3, MSVC 19.44 with /O2 /arch:AVX2 /fp:precise. Each workgroup has 128 invocations. Each dispatch reads two float4 records per pixel and 32 common records and writes one float4 per pixel. The setup and material buffers stay resident.

Five process launches each shuffled the methods through two warm-ups and five measured rounds per input. Twelve baseline dispatches in a separate submission preceded each measured dispatch. Times are medians of the five launch medians. Pooled p95 is the 24th of 25 sorted values. GPU timestamps include loads, arithmetic, branching and output stores. They exclude the input generator, upload, readback and checking. Each timed output matched its own method's starting result byte for byte. A separate check run compared every result with double precision. SPIR-V validation and a separate run with Vulkan synchronization validation passed. Register counts come from a separate diagnostic run. Cache hit rates, bandwidth, occupancy and stalls were unavailable.

Use Python 3.10+ to read the archive. A rebuild requires an x64 MSVC developer prompt and VULKAN_SDK.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](tiles.slang) · [Inputs and reference](study.cpp) · [Reader](bench.py) · [Errors](results/check.csv) · [Timings](results/timing.csv) · [Statistics](results/stats.csv) · [Shared dispatch](../shader-probe.hpp) · [Build and replay](../../trials.py)
