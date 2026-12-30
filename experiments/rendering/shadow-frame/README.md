# A faster shadow filter made a slower frame

**Keep direct filtering for this producer.** On five held-out camera paths the selected proof took **1,307.148 μs** per GPU frame against **1,255.489 μs** for the selected direct filter, a 4.11% loss. Even the best of five proof paths chosen separately in hindsight for each camera lost to that camera's strongest direct method. The whole-frame comparison includes a large buffer-to-D32 transfer shared by every method.

One example explains the reversal. During the turn, 76.74% of queries were proved uniform. The expanded proof reduced screen work from 183.93 to 127.70 μs. Generating bounds while creating the depth map increased production from 102.94 to 165.12 μs, before a further 8.04 μs for expansion. A second issue was even larger. **Making the image available for sampling took about 1 ms by itself.** The next test should eliminate this transfer, including for the direct control, before evaluating another filter.

In 64 moving frames and 12 methods, the GPU matched all **805,306,368** packed pixel checks and the same number of visibility and route checks. The CPU saw 28,616,646 pixels with partial visibility and 793,615 exact receiver-to-center depth ties. Using only the central tile to decide visibility would have given 3,372,945 wrong answers.

## Freeze two choices before timing new paths

Use three paths for selection. Court has drifting rectangles and disks. Near places moving gates close to the receiver. Grating uses slanted bars. Choose the lowest arithmetic mean across those three paths in each family. Freeze the choices, then run the five held-out paths in separate launches. Each path has eight changing camera and light-map phases.

| GPU μs per frame | Native PCF | Selected direct | Best direct for path | Separate bounds + expansion | Fused bounds | Fused + expansion |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| Court | 1,566.484 | 1,251.888 | tile 1,251.888 | 1,415.084 | 1,285.240 | 1,270.360 |
| Near | 1,572.032 | 1,245.488 | tile 1,245.488 | 1,463.436 | 1,328.596 | 1,320.580 |
| Grating | 1,561.168 | 1,245.952 | block 1,245.872 | 1,479.240 | 1,319.900 | 1,319.532 |
| Turn | 1,570.316 | 1,257.816 | tile 1,257.816 | 1,407.892 | 1,287.284 | 1,271.020 |
| Zoom | 1,568.256 | 1,252.488 | tile 1,252.488 | 1,397.716 | 1,279.344 | 1,265.236 |
| Mesh | 1,578.284 | 1,254.956 | coded 1,253.696 | 1,487.008 | 1,326.180 | 1,330.356 |
| Lift | 1,562.764 | 1,261.300 | block 1,247.212 | 1,466.684 | 1,327.924 | 1,333.732 |
| Drums | 1,566.492 | 1,250.884 | tile 1,250.884 | 1,466.716 | 1,343.888 | 1,335.396 |

The trained direct method was `tile`. It saved 19.99% against native PCF on the five held-out paths. The trained proof was `expanded`. Against the per-path direct choices in hindsight, averaging 1,252.419 μs, that proof cost 4.37% more. The transfer makes this result specific to this implementation. It includes the copy, image layout transitions and synchronization, so it cannot be interpreted as a physical bandwidth measurement.

| Held-out path | Slowest phase μs, direct / proof | Full frame p95 μs, direct / proof | Proof wins in five launches |
| --- | ---: | ---: | ---: |
| Turn | 1,259.136 / 1,273.696 | 1,353.952 / 1,383.744 | 0 |
| Zoom | 1,257.056 / 1,270.752 | 1,365.536 / 1,360.736 | 2 |
| Mesh | 1,255.104 / 1,330.848 | 1,352.640 / 1,425.216 | 0 |
| Lift | 1,252.288 / 1,341.152 | 1,371.104 / 1,417.280 | 0 |
| Drums | 1,250.208 / 1,339.552 | 1,352.480 / 1,432.704 | 0 |

The second table uses the two frozen choices. Mesh has a bar spacing of eight texels. Every pixel is partially lit and no query is eliminated. Lift changes gate height through the transition from lit to blocked. The proof's median phase time increased from about 1,294 to 1,341.152 μs while changing camera scale and gate height together. Drums uses a moving grid of circular casters. Turn changes camera skew and Zoom moves closer to the larger shapes.

## What one frame includes

1. **Create the light map.** One GPU thread evaluates two neighboring light rays against moving analytic casters and a planar receiver. All 2,048×2,048 depths are regenerated each frame. This is an orthographic procedural scene. The casters affect the light rays and stay outside the primary view.
2. **Make the depth available.** Store depth pairs in a buffer, synchronize, transition the D32 image, issue a buffer-to-image copy and transition back for sampling. This cost applies to every method. A renderer writing a depth attachment directly would have a different cost.
3. **Prepare any proof.** A separate pass gathers min and max over each 8×8 tile. The fused alternative writes the same range while producing depth, using one 32-lane subgroup per tile. Both can optionally precompute the union of a 2×2 group of tiles for every possible starting tile.
4. **Project, filter and shade.** Each of 1,024×1,024 pixels maps to light coordinates using a moving affine camera at 1/16-texel precision. The light-space floor is `G(x,y) = 24576 + 3x + 2y` in units of 1/65,536. Subtract a bias of 64 units from the floor evaluated at the projected subpixel position, rounded down. Compute a 7×7 box of bilinear comparison samples. Shade a procedural checker material with ambient and direct light, writing RGBA8 including visibility in alpha. All paths use the same rounding and current geometry.

These are **whole GPU frames for this standalone scene**. The timer runs from before generating depth to the final color write. No depth map, receiver array or proof is supplied in advance. Pipeline creation, allocation, host recording, queue submission, verification, readback and presentation are excluded. The result says nothing about submission-heavy scenes, perspective cameras, raster costs for arbitrary meshes or any particular game.

## Comparing the paths

The camera maps the image corners inside the light map with room for the entire filter. An affine function attains its coordinate extrema at corners, so the interior shaders can safely omit edge checks. The seven direct controls cover 49 native comparison samples, 16 generic comparison gathers, 25 paired samples, coded corner comparisons, and three interior gather variants. The latter vary linear versus tiled screen order and linear versus blocked depth production. See the [method plan](build.py) and [prior filter algebra](../../hardware/depth-textures/).

An 8×8 texel footprint can touch four 8×8 tiles. Join the range of **every** touched tile or read a precomputed conservative superset. The four-read version may count the same tile more than once. A receiver reference at or below the minimum gives full illumination. Strictly above the maximum gives full shadow. Otherwise run the interior gather shader. All five proof paths use this same fallback.

| Variant | Producer | Consumer | Screen order |
| --- | --- | --- | --- |
| `post` | Linear with a separate tile pass | Four reads | 16×8 |
| `wide` | Same, plus expansion | One read | 16×8 |
| `fused` | Blocked with simultaneous tile reduction | Four reads | 16×8 |
| `expanded` | Same, plus expansion | One read | 16×8 |
| `line` | Same as expanded | One read | 128×1 |

## Checks and reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Use Python 3.10+ to read the records. To rebuild use an x64 MSVC developer prompt and `VULKAN_SDK`. Device and software for this archive are the GeForce GTX 970 driver 582.78, Windows, MSVC 19.44 `/O2 /arch:AVX2`, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. The fused reduction requires 32-wide subgroups with arithmetic. The check run validates the resulting ranges. The shared host now permits a four-byte frame constant. All 29 modules passed SPIR-V validation. A separate run checked Vulkan synchronization.

- [Scene and material](scene.slang) · [GPU implementations](frame.slang) · [Command sequence](frame.cpp) · [CPU image reference](reference.hpp) · [Checks](results/check.csv). The CPU computes the light map, both sets of bounds, the expected decision and all 49 bilinear samples per pixel with integer arithmetic. The GPU readback compares every depth and range for each producer, every unrounded visibility numerator and decision, and every final packed color. The numerator has denominator 12,544. Checks poison outputs before dispatch and include the separately instrumented pipeline.
- [Training](results/train.csv) · [Frozen choices](results/selection.csv) · [Held-out timings](results/held.csv) · [Stages](results/stages.csv) · [Driver statistics](results/stats.csv). Five launches per split, 160 conditioning frames per path, two warmup rounds and five measured rounds in randomized method order. The eight phases for a method run in sequence. This yields 19,200 whole-frame timestamps and another 3,840 frames with stage timestamps. No GPU clock, occupancy, DRAM, cache or stall counters were collected.
- Sum the eight full-frame times and divide by eight in each round. Report the median of five launch medians. A launch win compares matched medians. P95 uses rank 190 of the 200 full frames in that cell. The slowest phase is the maximum of eight phase medians, each computed over launch medians. Stage measurements use separate command buffers with intermediate timestamps and report the median of five eight-frame means per stage. They need not sum to the separately measured full frame. A stage with no dispatch can still include timestamp overhead.

**Follow-up.** [Drawing into a depth attachment and testing exact visibility words](CODES.md) removes the dominant transfer and measures what survives against the faster baseline.
