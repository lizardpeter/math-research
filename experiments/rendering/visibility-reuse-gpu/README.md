# When can pixels share lighting under moving shadows?

At 2560×1440 on a GeForce GTX 970, choosing a lighting method on the GPU reduced a changing eight-light sequence from **2.602 ms to 2.323 ms** per frame of this compute workload. It beat every fixed method in each of five launches. It also increased the slowest phase from **3.058 ms to 3.255 ms**, measured by the largest of the 24 per-phase medians. A renderer with a tight frame deadline should consider both.

This experiment extends the [unoccluded panel study](../panel-grid-gpu/). The timer includes moving receiver data, binary shadow generation, selection, barriers and lighting. The older study uses different geometry, a different baseline and a smaller timed workload. These numbers cannot be chained into an application speedup.

[Shader](visibility.slang) · [Vulkan harness and reference](motion.cpp) · [Runner](bench.py) · [Raw GPU times](results/timings.csv) · [Accuracy and route counts](results/quality.csv)

## What worked

GPU milliseconds, lower is better. Each value is the median of five launch means. Each mean gives all 24 phases equal weight. The last column compares the whole-frame policy with fused direct shading using the unrounded values.

| Scene | Fused direct | Repair | Cached | Whole frame | 90 regions | Whole frame change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One light | 0.525 | 0.634 | 0.687 | 0.539 | 0.591 | +2.6% |
| Two lights | 0.865 | 0.849 | 0.968 | 0.862 | 0.975 | −0.4% |
| Four lights | 1.535 | 1.225 | 1.406 | 1.316 | 1.441 | −14.2% |
| Eight, broad shadows | 2.855 | 2.055 | 2.224 | 2.077 | 2.187 | −27.2% |
| Eight, fine grille | 2.849 | 2.478 | 2.226 | 2.243 | 2.302 | −21.3% |
| Eight, narrow depth steps | 3.051 | 3.491 | 3.665 | 3.182 | 3.245 | +4.3% |
| Eight, narrow slits | 1.622 | 1.834 | 1.595 | 1.724 | 1.807 | +6.3% |
| Cycle through four conditions | 2.602 | 2.454 | 2.430 | 2.323 | 2.379 | −10.7% |
| Moving depth boundary | 2.932 | 2.744 | 2.930 | 2.855 | 2.745 | −2.6% |

**The number of changed lights matters.** With broad shadows, only 6.3% of pixels had a different mask from their tile representative. Correcting just those lights worked well. Behind the grille that share grew to 43.6%. Caching each panel separately won there. The simple strategy of rejecting all reuse on a mask change took 3.047 ms behind the grille, slower than fused direct shading.

**A switch has to earn its cost.** On the cycle, launch means ranged from 2.279 to 2.330 ms for the whole-frame policy, 2.421 to 2.443 ms for the fastest fixed method across the sequence (cached), and 2.580 to 2.604 ms for fused direct. The policy saved 4.4% relative to staying cached. On narrow depth steps it chose the direct shader on all 24 frames and still paid for the decision. The low-visibility rule also missed a small win for caching behind narrow slits.

**Finer scheduling had a price.** With a moving boundary, the regional policy beat the whole-frame policy and essentially tied fixed repair. In most uniform scenes it cost more. These tests provide little reason to run the regional classifier everywhere.

## What the shaders compute

An orthographic receiver has 320 pixels per metre. Each pixel belongs to one of nine parallel depth planes, from 0 to 1.5 m in increments of 0.1875 m. A disc, slab and diagonal strip move across the background. The layers fixture changes depth every few pixels. The wipe fixture replaces 110 more columns with the layers pattern each phase. The cycle spends six phases each on broad shadows, grille, layers and slits. It repeats subsets of those fixtures and tests switching, so it provides no independent evidence of generalization.

The scene contains one, two, four or eight unit-radiance rectangular lights. Each measures 1 m × 0.4 m and moves parallel to the receiver at a height of 4 m. A patterned occluder moves at 2.5 m. Visibility is a **single binary test through the light center**. It gates the entire panel. A physical area light can be partially occluded and cast a penumbra. This test does not model that effect.

The output is one linear diffuse irradiance value per pixel. Pseudorandom normal slopes lie within ±0.15 on both axes. All panel corners stay above every local horizon, since the minimum vertical gap of 2.5 m exceeds the greatest possible slope contribution. The distance between unit directions to the endpoints of a panel edge is at most $1/2.5$, so their dot product is at least 0.92. Every shader can use the same [restricted cubic edge function](../../approximation/polygon-edge/). There is no history, denoising, specular lobe, texture filtering, display transform or frame reconstruction.

### Share a smooth field and correct a discontinuous mask

Let $E_i(p)$ be the unoccluded diffuse vector for panel $i$ and receiver position $p$. Let $m_i(p)$ be the actual visibility bit at that pixel, and $b_i$ the bit at offset (3,3) in an 8×8 tile. For the representative depth, bilinearly interpolate the four corner values of $F_b = \sum_i b_i E_i$. The repair method uses

$$
\widehat L(p) = n(p)\cdot\left[I F_b(p) +
\sum_{i:\,m_i(p)\ne b_i} (m_i(p)-b_i) E_i(p)\right].
$$

Only the bits set in the XOR of the two masks need a new panel evaluation. The sign adds a newly visible light or removes one now in shadow. Fully dark pixels return zero. A different depth takes the direct path. A virtual corner uses the representative plane even if another surface covers that location in the image.

In exact arithmetic the error before projection is simply $I F_b-F_b$, even when a shadow cuts through the tile. The [directional second derivative bound](../panel-irradiance/) gives $6A/d^4$ for each panel of area $A$ and minimum separation $d$. For spacing $h$ the one-dimensional linear interpolation remainder is at most $h^2/8$ times that bound. Applying it on both axes, using positive interpolation weights, gives the following worst case for eight panels.

$$
2\frac{(7/320)^2}{8}\frac{6\cdot 8\cdot 0.4}{2.5^4}
= 5.88 \times 10^{-5}.
$$

The seven intervals span the eight pixel centers. A final dot with a unit normal cannot increase the norm bound. The same estimate applies when separately interpolating only the visible panels. This bound covers ideal interpolation on the stated planes. The polynomial, roundoff, cancellation and later image operations require separate checks.

### A second optimization with exact integer output

The blocker position in one axis is a floor of a rational expression. Write $p$ for the pixel index, $L$ for the integer emitter coordinate, $j$ for the depth index, $d=64-3j$ and $z=2(p-L)+1$. The emitter gap in grid units is $20d$. Intersecting the center ray with the blocker plane gives

$$
q=L+\left\lfloor 12z/d \right\rfloor.
$$

Store $k_j$ equal to the nearest integer to $12\cdot2^{20}/d$. Compute the offset with a signed arithmetic right shift of $zk_j+8192$ by 20 bits. With $|z|\le5119$ the perturbation before flooring lies between $(8192-5119/2)/2^{20}$ and $(8192+5119/2)/2^{20}$. It is positive and smaller than $1/64$. An exact value either lands on an integer or lies at least $1/d\ge1/64$ below the next one. The floor is unchanged. All intermediates fit signed 32 bits.

The Python check enumerates **92,151 pairs** including even offsets unreachable by the center ray. The GPU check compares the complete packed inputs and direct outputs with the division path. With eight broad-shadow lights the same two-pass workload went from 3.587 ms to 3.026 ms. Fusing generation with direct shading reduced it further to 2.855 ms. The main comparison already gives the direct control both improvements. A different light layout or coordinate range requires a new bound.

## Methods in the logs

| Label | Work included |
| --- | --- |
| `division` | Generate the packed input with integer division, then evaluate every visible panel at each pixel. |
| `direct` | Same two passes using the fixed-point projection. Iterate set bits only. This is the full-image accuracy reference. |
| `scan` | Same projection, then scan all lights with a visibility branch. |
| `fused` | Generate and directly shade in one dispatch, avoiding an intermediate input buffer. Fastest direct control in all nine scenes. |
| `reject` | Compute four corner sums per tile, then shade the pixel directly on any mask or depth mismatch. |
| `repair` | Same corner sums with signed visibility corrections. Fall back on depth mismatch. |
| `perLight` | Generate inputs, then cache four vectors per light for the two lowest lit layer IDs in each 8×8 group. Additional layers use direct shading. |
| `cached` | Fuse generation with the per-light cache. Each pixel keeps its actual mask. |
| `auto` | Sample 256 pixel/representative pairs on the GPU before generating the full input. Issue indirect dispatches for fused direct, repair or cached shading. |
| `regional` | Apply the policy to 90 regions of 256×160 pixels, with 16 pairs per region. Compact region IDs into three lists for indirect dispatch. |

The policy chooses fused direct with one light, a sampled average below 1.125 visible lights or depth disagreement above 18.75%. Otherwise it chooses cached shading with at least six lights and mask disagreement of at least 31.25%. The rest use repair. These are engineering heuristics informed by preliminary runs. The selector has no access to fixture names, future images or timing data. Its guesses affect cost. Each selected algorithm still handles unexpected masks and layers.

## Checks and reproduction

From this folder, run `python bench.py` with Python 3.12 and its standard library. It checks the projection, validates both CSVs and reports per-launch ranges, paired savings, numbers of wins and the cycle timings by phase. The CSV uses zero-based phases. To run fresh tests, use a Windows x64 MSVC developer prompt, the Vulkan SDK with Slang and a discrete Vulkan 1.2 GPU supporting compute timestamps.

```sh
python bench.py --run --launches 5 --save my-run
python bench.py --read my-run
```

Set `VULKAN_SDK` to the SDK root or supply `--sdk`. The runner builds in a temporary directory, selects the first discrete device and refuses to overwrite a results directory. Keep device, driver and tool versions alongside new measurements.

- The recorded run used Windows x64, a GTX 970 with driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 (`sm_6_6`, `-O3`, SPIR-V) and MSVC 14.44 (`/O2`, C++17). All 17 modules passed `spirv-val` for Vulkan 1.2. A separate smoke run used the Khronos validation layer.
- Each of five timing launches warmed up for eight rounds and measured 24 rounds. Each round shuffled scene and method order using the same seeded C++ generator (19225). GPU timestamps bracket the full compute work with 1 ns timestamp period. The queue is drained between trials. Compilation, CPU submission, readback, presentation and unrelated rendering passes are outside the interval. The 10,800 timings share a device and deterministic inputs.
- A separate accuracy launch checked all 3,686,400 pixels on each of 216 scene/phase combinations for all ten methods. It poisoned the output before dispatch, checked finite nonnegative values, exact zero for fully dark pixels, matching packed inputs for all separate generators, and exact agreement with the selected path for every routed pixel. It checked each region was scheduled once. The CPU independently reconstructed depth, integer visibility and double-precision angular integrals at 798,678 locations using the packed normal slopes.
- The maximum absolute difference from direct was **5.141 × 10⁻⁶**. The maximum against the sampled double-precision reference was **4.854 × 10⁻⁶**. Both limits were 10⁻⁴. The largest consecutive change in signed error at a fixed screen pixel was **5.305 × 10⁻⁶**, below 2 × 10⁻⁴. That check does not establish perceptual equivalence or track surfaces through motion.

## Next decision

Test a policy that reuses light counts and depth ranges already computed by a renderer. Bypass classification when little reuse is possible. Compare it against a strong direct path under continuous depth, partial visibility and independently moving occluders. Record whole-frame GPU time and its slow tail on a held-out camera path before recommending integration.
