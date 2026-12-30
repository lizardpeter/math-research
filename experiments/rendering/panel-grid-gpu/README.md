# When does shading on a grid pay off?

**Eight distant panel lights took 2.05 ms with direct shading and 0.45 ms with a 4×4 grid and a specialized cubic. One light favored direct shading.** These are GPU measurements of a synthetic diffuse-lighting workload. The test omits geometry processing, visibility, specular response, textures other than a packed normal field, and presentation.

## GPU results

The table shows milliseconds at 2560×1440 on a GeForce GTX 970, with a lower number indicating less time. Each entry is the median of five independent launch medians. Grid columns use compile-time strides. The recorded results also include run-time strides.

| Panels | Distance | Direct rational | Direct cubic | 4×4 rational | 4×4 cubic | 2×2 rational |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2.5 m | 0.3417 | **0.2920** | 0.3524 | 0.3503 | — |
| 8 | 2.5 m | 2.0475 | 1.6501 | 0.4781 | **0.4495** | — |
| 8 | 1.0 m | 2.0705 | — | 1.4481 | — | **0.9606** |

* **One light.** Grid setup and reconstruction outweigh the arithmetic saved. The direct cubic saves about 15% against the direct rational baseline.
* **Eight distant lights.** The 4×4 grid alone yields a 4.28× speedup. Adding the cubic brings it to 4.56×. The direct cubic alone yields 1.24×. The bulk of the benefit comes from sharing spatial work.
* **Eight near lights.** The 4×4 grid rejects 53.94% of cells and recomputes those pixels at full rate. The 2×2 grid accepts every cell and wins by avoiding the fallback. The cubic was excluded here because its angular range was not established.
* **Specialization.** In the distant eight-light case a 4×4 cubic grid with the stride supplied at run time took 0.4750 ms, versus 0.4495 ms for a compile-time stride. The difference is much smaller than the effect of changing the evaluation rate.

Across launches the distant eight-light direct baseline ranged from 2.0050 to 2.2358 ms and the fixed 4×4 cubic from 0.4436 to 0.4828 ms. GPU clocks were not locked. The 4.56× figure is a ratio of medians, without a confidence interval.

## What the shaders compute

An orthographic camera faces an 8 m × 4.5 m wall. One or eight unoccluded 1 m × 0.4 m rectangles emit unit radiance. Distance and screen footprint are fixed per fixture. The wall has independently varying normals at each pixel, with tangent slopes bounded by 0.04 per axis. The scene geometry keeps every emitter above every sample's local horizon. The tests compute a single scalar irradiance channel.

[The direct shader](wall.slang) evaluates the four spherical edges of each rectangle for every pixel. It uses either the conventional LTC rational factor or the [restricted cubic](../../approximation/polygon-edge/). At 2.5 m the longest edge is at most 1 m, so the geometric lower bound on its direction dot product is 0.92. The upper bound stays strictly below 1 for the finite, nondegenerate geometry in this test.

The grid path uses two dispatches with a memory barrier. The first sums the incident vectors from **all lights** at each shared lattice vertex and computes a conservative spatial error estimate for the adjacent cell. The second bilinearly interpolates four vectors, or recomputes the sum at the pixel if the estimate exceeds 0.0001. Both paths dot the result with the original per-pixel normal. A 4×4 grid has 641 × 361 vertices for this resolution.

### Why the spatial bound works

The [panel irradiance derivation](../panel-irradiance/) gives a first-order remainder bound of $3 A \rho^2/d^4$ at unit radiance. Expand the vector field at the pixel toward each corner. Bilinear weights are nonnegative, add to one and reproduce the pixel position, so all first-order terms cancel. On a square of half-width $r$, the weighted mean squared distance to the corners is at most $2r^2$. A conservative cell bound is therefore

$$
B=\sum_i \frac{6 A_i r^2}{d_i^4}.
$$

Here $d_i$ is the shortest distance between the whole cell and emitter $i$. Comparing this sum with one budget prevents accumulating a separate full allowance for each light. This proof concerns spatial interpolation in real arithmetic. It excludes finite precision and approximation of the edge factor. The grid uses shared samples rather than explicitly differentiating the field.

## Validation and timing

[The host program](wall.cpp) checks all 3,686,400 pixels of each output against the full-rate rational GPU result. It also checks 3,698 evenly spaced pixel indices against an independent CPU calculation using double precision and the analytic angle. The maximum absolute deviation from the GPU control was 8.69e−6 across the tested variants. The largest sampled error against the analytic CPU calculation was 8.41e−6. These are empirical errors in linear irradiance, without a perceptual or motion guarantee.

Each launch uses 12 warm-up rounds and 51 measured rounds per fixture with shuffled method order. Vulkan timestamps bracket the dispatches, including cell classification, the inter-dispatch barrier, reconstruction and fallback. CPU submission, waiting, buffer upload, validation readbacks, shader compilation and pipeline creation lie outside the timed interval. Submissions are serialized. Per-launch p10, p50 and p90 are in [results](results/). A separate run loaded the Khronos validation layer and produced no validation errors.

The runs used Windows x64, NVIDIA driver 582.78, MSVC 14.44 with C++17 and `/O2`, Vulkan SDK 1.4.370.0, and Slang 2026.23.1 at `-O3`. The compiler used profile `sm_6_6` and generated SPIR-V for the Vulkan 1.2 application.

## Reproduce

Run `python bench.py` from this directory to summarize the saved logs with the Python standard library.

For new measurements use a Windows x64 MSVC developer prompt, Python 3.12, a discrete GPU supporting Vulkan 1.2 with compute timestamps, and the Vulkan SDK including Slang. Set `VULKAN_SDK` to its root or supply `--sdk`. Run

```sh
python bench.py --run --launches 5
```

The runner uses a temporary build directory, validates each SPIR-V module, then prints the raw trials and summary. Existing logs are left intact. It selects the first discrete GPU. Separate results by device, driver and compiler.

## What would change this conclusion?

A tiled wall is favorable to spatial reuse. Real geometry introduces depth breaks, nonuniform pixel footprints, occlusion, surfaces with different light lists, and lights that can cross the horizon. Independent light colors increase storage. Grouping and per-tile scheduling also cost time. A surface already reading baked illumination may have little eligible work.

The next test should vary receiver depth, light motion, occluders, and the number of eligible lights at a fixed camera path. Compare against the fastest direct shader. Include the cost of deciding when to use each path, total frame time and the worst errors over moving edges.
