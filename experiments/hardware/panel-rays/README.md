# Bounding a rectangle's solid angle along a ray

**A single distance test can cover eight samples.** Projecting a segment onto one direction saved 20.59% for distant rays, 16.16% at medium distance and 20.14% on slants. For samples near the thresholds it cost 75.31% extra. Making that decision once for the subgroup reduced the loss to 7.24%. The comparison uses the faster of two analytical controls.

Each invocation returns eight separate FP32 solid angles of an unobstructed rectangle at points along a straight segment. Visibility, transmittance and scattering are outside this test. A bound valid throughout the segment also works at nonuniformly spaced positions inside it.

## GPU timings

Microseconds per 131,072 segments, or 1,048,576 solid angles. The reference `phase` adds four corner angles by multiplying complex numbers, then takes one argument. Calling atan2 four times took 148.128 µs on the far input, versus 71.008 µs for `phase`.

| Input | phase | sample | box2 | box4 | both | wave | project | together |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| far | 71.008 | 58.560 | 56.608 | 58.816 | 56.608 | 56.640 | 56.384 | 56.992 |
| middle | 70.880 | 61.472 | 73.536 | 58.848 | 59.424 | 59.840 | 59.424 | 59.904 |
| near | 71.072 | 76.640 | 73.600 | 73.568 | 74.304 | 75.968 | 74.560 | 76.064 |
| cross | 70.944 | 74.304 | 73.568 | 73.440 | 74.272 | 75.872 | 74.624 | 75.968 |
| mixed | 71.008 | 84.192 | 93.216 | 103.008 | 93.920 | 75.840 | 94.176 | 76.000 |
| sorted | 71.040 | 64.224 | 62.496 | 63.968 | 63.296 | 63.296 | 63.392 | 63.360 |
| limits | 70.752 | 103.360 | 93.440 | 103.040 | 123.776 | 75.584 | 124.032 | 75.872 |
| slant | 70.880 | 58.432 | 73.440 | 73.440 | 74.176 | 75.776 | 56.608 | 57.152 |

- **sample** chooses degree two, degree four or the reference at each midpoint.
- **box2** and **box4** choose the named expansion or the reference once per segment using a bounding box. **both** takes degree two when possible, then tries degree four. **wave** first takes the minimum squared distance bound in the subgroup, then chooses one common path.
- **project** uses a directional bound with the same two degrees. **together** takes the subgroup minimum of that bound.
- **ends** intentionally trusts just the nearer endpoint. It took 56.672 µs on crossing rays but exceeded 10⁻⁵ steradians on **354,744 values** with a worst error of 4.511 sr. Its timings are archived as a failed control.

### How order changed the result

The mixed set interleaves one near ray and three distant rays. The sorted set permutes the same records into four contiguous ranges. In both cases 98,304 of 131,072 rays qualify for the quadratic expansion. The two-degree box method went from **32.27% more time to 10.90% less**. The reference changed by only 0.032 µs. On the limits set, making a single choice per subgroup reduced the box method's excess cost from 74.94% to 6.83%. Register counts were 21 for these variants. This is consistent with the cost of executing several paths in a subgroup. We did not measure branch efficiency.

Sorting time is excluded. Prefer regions already known to be coherent. In the slant case both lateral coordinate intervals contain zero, so the box misses the separation. The projection recovers it. On the near input, prefer the analytical shader.

Pooled p95 in µs, and launches where the projection's median beat the reference.

| Input | phase | both | wave | project | Project wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| far | 71.392 | 64.960 | 57.344 | 65.888 | 5/5 |
| middle | 71.072 | 67.008 | 66.560 | 60.928 | 5/5 |
| near | 78.368 | 81.600 | 76.224 | 83.168 | 0/5 |
| cross | 78.240 | 74.624 | 82.880 | 74.880 | 0/5 |
| mixed | 78.240 | 102.720 | 84.384 | 94.496 | 0/5 |
| sorted | 78.528 | 64.128 | 70.720 | 70.464 | 5/5 |
| limits | 71.264 | 124.352 | 75.904 | 131.680 | 0/5 |
| slant | 71.520 | 81.376 | 76.064 | 64.320 | 5/5 |

## Derivation

The rectangle lies in the xy plane at the origin, with half-widths a = 3/4 and b = 1/2. Its area A is 3/2 and its squared corner radius R² is 13/16. For p = (x,y,z), z ≥ 1/2, write d = |p|, n = p/d and let r be uniform over the rectangle.

$$
\Omega(p) = A z\,\mathbb E\, |p-r|^{-3}.
$$

Integrating in rectangular coordinates gives the alternating sum of atan2(XY, z√(X²+Y²+z²)) at X = x ± a, Y = y ± b. Symmetry and monotonicity of the integrand along either coordinate put the maximum at x = y = 0 for fixed height. At the lowest height that maximum is below π. This fixes the argument branch of the complex product.

### Cancel odd powers

Define u = |r|/d and c = n·r/|r| for nonzero r. Expand (1−2cu+u²)^(−3/2) in u. The first even coefficients are 1, (15c²−3)/2 and (315c⁴−210c²+15)/8. The rectangle pairs r with −r, so all odd terms integrate to zero. Set w = n·r.

$$
\Omega_2 = \frac{Az}{d^3}\left(1 + \frac{15\mathbb E w^2-3\mathbb E |r|^2}{2d^2}\right)
$$

$$
\Omega_4 = \Omega_2 + \frac{15Az}{8d^7}\mathbb E\left[21w^4-14w^2 |r|^2+|r|^4\right].
$$

The independent coordinates have second moments a²/3 and b²/3, fourth moments a⁴/5 and b⁴/5, and mixed fourth moment a²b²/9. Substitution leaves arithmetic and inverse distance.

### Bound the tail

Write c = cos θ. The generating function factors into (1−u exp(iθ))^(−3/2) and its conjugate. The two binomial series have positive coefficient magnitudes. Their convolution at θ = 0 therefore bounds each coefficient in absolute value by the corresponding coefficient of (1−u)^(−3), namely Bⱼ = (j+1)(j+2)/2.

For d ≥ kR and first omitted even degree m, the ratio Bⱼ₊₂/Bⱼ decreases with j. Since z ≤ d, the geometric tail bounds the entire omitted contribution in real arithmetic.

$$
|\Delta\Omega| \le \frac{A}{R^2}\frac{B_m k^{-m-2}}{1-B_{m+2}/(B_m k^2)}.
$$

| Approximation | Minimum d | First omitted degree | Bound in sr |
| --- | ---: | ---: | ---: |
| Quadratic | 13R | 4 | 5.802 × 10⁻⁶ |
| Quartic | 8R | 6 | 3.161 × 10⁻⁶ |

The **box bound** uses the closest point to zero in the coordinate intervals of the two endpoints. Its norm cannot exceed any distance on the segment. For the **directional bound**, take a nonzero vector v and endpoints p and q. Every point on the segment has norm at least max(0,min(v·p,v·q))/|v|. Aim v at the closest point using a clamped projection. The lower-bound argument works even when that direction is imperfect. The shader subtracts 0.01 from the projected squared bound and adds 0.001 to the squared thresholds for individual samples. These rounding margins are empirical for the chosen scale. The real-arithmetic calculation gives no general FP32 proof.

## Checks and reproduction

The [generator and CPU reference](study.cpp) use coordinates in steps of 1/128. The cases include crossing rays, slants, narrow ranges around both thresholds and a rearranged copy of the mixed input. Every GPU value in the check run was compared to a double-precision four-corner integral with an absolute budget of 10⁻⁵ sr. All nine valid methods passed all eight sets. The largest error among them was below 4.0 × 10⁻⁷ sr. The reader checks the failed endpoint control, the bounds and the complete trial grid.

Recorded on a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 with SM 6.6 and `-O3`, MSVC 19.44 with `/O2 /arch:AVX2 /fp:precise`. Each workgroup has 128 invocations. Inputs and outputs each occupy 4 MiB. Timestamp intervals include path selection, reads and writes. Upload, readback and CPU validation are separate. Twelve reference dispatches in a prior submission condition the GPU before each timed dispatch. Each of five processes performs two shuffled warm-up rounds and five shuffled measurements. Tables give medians of launch medians and the 24th ordered time of 25. Every timed output was compared byte for byte to its method's initial result. Pipeline statistics came from a separate run. SPIR-V validation and a separate Vulkan synchronization validation run passed. Cache traffic, clocks during each interval and occupancy were unavailable.

Read with Python 3.10 or newer. A rebuild uses an x64 MSVC developer prompt, VULKAN_SDK and a device supporting compute subgroup arithmetic.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](aperture.slang) · [Reader](bench.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [Pipeline statistics](results/stats.csv) · [Common harness](../../trials.py)

**Next test.** Charge for producing coherent inputs and converting rays into local panel coordinates. Compare against the single-argument reference inside a scattering loop with changing visibility. Measure accumulated image error and slow frames.
