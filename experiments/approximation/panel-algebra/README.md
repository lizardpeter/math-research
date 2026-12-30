# A faster full-rate shader for rectangular lights

**Rewriting the geometry saved 40.63% with the original cubic. Changing to a fitted quadratic took the total saving to 44.63%.** Across six held-out cases on a GTX 970, the unrolled direct control took 217.595 μs. The selected expression took 120.475 μs. Both evaluate all eight lights at every pixel. The largest observed difference against the GPU control was $1.193\times10^{-7}$ in linear RGB, rounded upward. Highlight magnitudes matched exactly.

This result changes the baseline for [adaptive shading](../../rendering/curved-reuse/). An expensive direct shader can make a method that skips evaluations look more attractive. The [next experiment](../../rendering/repriced-shading/) gives both paths the improved arithmetic and measures them together.

## Search results

The first four scenes were smooth phases 0 and 4, ripples 1 and steps 3. Freeze the fastest mean shader meeting all three limits on these scenes. Require absolute errors of at most $2\times10^{-7}$ in diffuse and $2\times10^{-5}$ in complete RGB against the double-precision CPU reference, with identical GPU highlight magnitudes. No held-out scene times enter the choice.

Of 50 compiled formulas and controls, 38 met the training limits. The selected `directA2121` also passed on six held-out scenes and was the best acceptable shader in hindsight. This is a finite search over a structured family of expressions. It cannot establish a global optimum or bound all FP32 inputs.

| Implementation | Train μs | Held-out μs | Saving vs unrolled | Registers | Driver binary bytes | Largest diffuse error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original loop | 248.368 | 248.213 | −14.07% | 38 | 2240 | 7.80e−8 |
| Original unrolled | 217.664 | 217.595 | 0% | 48 | 9344 | 8.23e−8 |
| A0001, unnormalized edges | 146.872 | 146.875 | 32.50% | 48 | 6272 | 7.48e−8 |
| A2001, inverse product | 138.424 | 138.357 | 36.42% | 40 | 5952 | 8.03e−8 |
| A2101, opposite edges together | 129.160 | 129.184 | 40.63% | 40 | 5568 | 7.49e−8 |
| A2111, cubic reassociated | 136.528 | 136.501 | 37.27% | 40 | 5632 | 7.68e−8 |
| **A2121, quadratic** | **120.528** | **120.475** | **44.63%** | **40** | **5248** | **7.77e−8** |
| A2120, quadratic in a loop | 153.744 | 153.669 | 29.38% | 30 | 1728 | 7.77e−8 |
| A2131, linear, rejected | 111.952 | 111.963 | 48.55% | 40 | 4864 | 5.21e−6 |

**Registers alone selected the wrong shader.** A2120 needed only 30 registers, yet the otherwise equivalent unrolled A2121 was faster with 40. A0001 and the original unrolled control both used 48 registers, but differed by 32.50% in time. The shorter dependency chain in the reassociated cubic also lost to Horner order. The linear fit was fastest but exceeded the diffuse limit by over 26 times.

**The held-out win survived launch variation.** On every held-out fixture the selected shader won all five paired launch comparisons. Across launches, the six-scene means ranged from 120.405 to 136.571 μs for the selected shader and from 217.488 to 246.805 μs for the unrolled control. The selected method's highest held-out scene median was 120.576 μs, with a pooled p95 of 147.776 μs on that scene. Use same-run comparisons because absolute GPU clocks and system load were uncontrolled.

| Held-out scene and phase | Unrolled control μs | A2121 μs | A2121 p95 μs |
| --- | ---: | ---: | ---: |
| Moving patches 7 | 217.536 | 120.448 | 147.904 |
| Rotating wave 2 | 217.568 | 120.448 | 132.640 |
| Rings 3 | 217.600 | 120.384 | 129.696 |
| Crossed waves 7 | 217.600 | 120.448 | 129.696 |
| Spikes 5 | 217.600 | 120.544 | 132.800 |
| Wipe 6 | 217.664 | 120.576 | 147.776 |

[22,500 timings](results/times.csv) · [Per-scene errors](results/quality.csv) · [Compiler statistics](results/stats.csv) · [Normalized SPIR-V hashes and site counts](results/compile.csv) · [Validation harness](test.cpp)

The normalized intermediate representations were all distinct. Static operations in them can represent vector work and loops. The binary sizes and register counts above come from the Vulkan pipeline executable statistics interface. The two figures describe different stages of compilation.

## Algebra of one edge

Let the vector to the rectangle center be $(x,y,h)$. Its four corners relative to the receiver are $(x\pm0.5,y\pm0.2,h)$ in cyclic order starting with the two negative signs. The [earlier shader](../../rendering/curved-reuse/curved.slang) normalizes each vector, computes the cross and dot of adjacent unit directions, evaluates a scalar function of the dot, then sums four edge vectors. All methods here evaluate every light at every pixel.

For adjacent original vectors $a,b$ define $I=1/(\|a\|\|b\|)$ and $z=1-(a\cdot b)I$. With the [edge function](../polygon-edge/) $f$, put $q=I f(1-z)$. The contribution before the final factor of $\pi$ is $(a\times b)q$. We can form this without explicitly normalizing four vectors.

Set $T=x^2+y^2+h^2+0.29$. Define four-element vectors

$$
M=T+(-0.4y,x,0.4y,-x),\qquad
D=(x,0.4y,x,0.4y).
$$

The two squared lengths of edge $i$ are $M_i\pm D_i$ in some order. Consequently the four adjacent dot products are $M-(0.5,0.08,0.5,0.08)$ and $I_i=1/\sqrt{M_i^2-D_i^2}$. All distances are positive on the tested domain. Nearly equal large squared terms could cause cancellation on other domains.

A second simplification combines opposite edges before projecting onto the normal. With $u=0.4(q_3-q_1)$ and $v=q_0-q_2$, the sum of cross products times weights is

$$
(hu,\ hv,\ 0.2\sum_i q_i-xu-yv).
$$

Its dot with $n$ is $u(hn_x-xn_z)+v(hn_y-yn_z)+0.2n_z\sum_iq_i$. This avoids separately constructing the four cross products. [Independent numerical checks](fit.py) compare the identities against normalized rays with the analytic scalar in double precision. Across 100,000 random positions, the largest field component discrepancy before multiplication by $\pi$ was below $7\times10^{-17}$.

## What was searched

The [builder](build.py) enumerates 48 variants plus two original controls. The four digits after `directA` index the following independent choices in order. The generated [Slang kernel](algebra.slang) uses [shared edge weights](weights.slang) and includes all material and highlight work.

| Digit | 0 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- |
| Form | Adjacent unnormalized dots and per-corner inverse lengths | Reuse $T$ for dots and inverse lengths | Compute the inverse length product directly from $M^2-D^2$ | |
| Projection | Add the individual edge vectors, then project | Combine opposite edges inside the projection | | |
| Fit | Previous cubic in Horner order | Same cubic, two linear expressions combined with $z^2$ | New quadratic | New linear fit |
| Expansion | Loop over eight lights | Unroll all eight | | |

The first two fits use the earlier cubic coefficients. Reassociating terms changes FP32 rounding even where the real polynomial stays the same. The other fits deliberately change that function. The [coefficient generator](fit.py) uses discrete Remez exchange on 65,537 points of $0\le z\le0.081$, followed by FP32 rounding. It regenerates and checks [the constants](fit.slang). On a second grid of 524,289 points, the sampled peak scalar errors using double evaluation of FP32 coefficients were $1.84\times10^{-5}$ for linear, $1.68\times10^{-7}$ for quadratic and $1.12\times10^{-8}$ for cubic, rounded upward. These scalar errors are separate from the complete GPU output checks.

The unoccluded [surface fixture](../../rendering/curved-reuse/) has minimum vertical separation 2.5 and longest edge one, so $z\le 1/(2\cdot2.5^2)=0.08$ in exact arithmetic. This preclassification is an assumption of the timed workload. The six diagnostic kernels check the range of the three inverse-length forms with and without unrolling. Their extra outputs can change code generation. The stronger end-to-end test reads the ordinary timed shader outputs on a separate validation pass. Clipping, different source dimensions, out-of-domain positions or transformed emitters need new analysis.

## Reproduce

Run `python fit.py` to verify the numerical identities and coefficients and `python bench.py --detail` for the full table. With Python 3.12, NumPy 2.3.5, a Windows x64 MSVC prompt and `VULKAN_SDK` set, run `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the adjacent rendering and hardware studies for their shared harness.

The measured system used a GTX 970, driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 `-profile sm_6_6 -O3` and MSVC 19.44 `/O2 /arch:AVX2 /openmp`. Validation and timing use the same modules, with a separate process for compiler statistics. SPIR-V validation ran on every module. A synchronization validation run also passed. Register count, compiled size and static intermediate instruction sites are reported separately. No native instruction trace, cache-hit, memory-stall or occupancy counters were available.

The shader reads a resident 4 MiB surface and writes an 8 MiB image in 16×8 workgroups. Each batch is one dispatch for 524,288 pixels. The clock excludes common generation, upload, pipeline creation and readback. Five launches independently shuffle scene order and method order. Within each scene two warm-up rounds precede nine timed rounds. Each scene time is the median of its five launch medians. Each set gives equal weight to its scene times. Pooled p95 is the nearest rank of 45 samples per shader and scene. Wall times for the build, diagnostic and measurement steps are [recorded separately](results/cost.csv).

The sampled GPU range of $z$ in the diagnostic builds was 0.0021375 to 0.0718194. All 262,144,000 validation pixel outputs were checked, including the rejected approximations. The measured build and inspection step took 19.67 s, validation plus statistics 9.86 s and the timing launches with data packing 9.61 s. Those costs belong to offline search. The speedups describe one isolated synthetic lighting pass, with no application frame-rate claim.
