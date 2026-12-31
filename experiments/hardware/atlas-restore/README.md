# 79 · Restoring only the last shadow footprint

**Start with one rectangle per face.** On four 1024² faces with one walking caster each, restoring the previous footprint took 27.35 µs including the current depth drawings. Full copies took 222.40 µs. Splitting widely separated footprints helped on large faces. On 96 small faces, copying just 7% of the texels in many regions was 70% slower than full copies.

These are synthetic Vulkan pass times on a GTX 970. They do not predict frame rate. The problem here is *erasing* old depth before rasterization. Updating the [sampled hierarchy in study 78](../continuous-shadows/) has different requirements.

## Why the current footprint can be omitted

Let S be the static depth on one face, D the working image after the last completed update, and R any superset of the samples the dynamic pass could have written in that update. For a stable face, D equals S outside R. Copy S over R and the entire face equals S again. Drawing **every current caster** with the same depth state therefore produces the same result as a full restore. This also works for overlap and departures. With no previous dynamic writes the copy can be skipped altogether.

- Keep the footprint with the resident image, allocation, projection, owner and static-cache generation. Invalidate on any change or missing history. On an invalid face do a full restore from a valid source before drawing. Publish history only for work that actually ran. Track each in-flight image separately.
- An idle face still needs its last footprint erased once. History for the next restore contains the casters just drawn. If a draw's bounds cannot be trusted, store full-face coverage.
- A downstream min/max hierarchy can change in **both** the erased and newly drawn regions. Dirty those regions and dependent parents even though only the old region needs a depth copy. Include any filter border writes. This test does not rebuild a hierarchy.
- The invariant fails if any dynamic changes outside the recorded support are retained. A pipeline that redraws only changed casters must handle overlap separately.

For a 90° square light and a sphere of radius r with center coordinate a (x or y) and forward depth z, put q = (z − r)(z + r). The two tangent slopes are

```text
(a z ± r sqrt(a² + q)) / q
```

Map them to texels with n(1+slope)/2, round outwards in double precision, add a two-texel guard and clip to the face. Near-plane intersections, nonfinite inputs and invalid radii use the full face. The geometric support argument assumes conservative input spheres. The guard is empirical. Skinned meshes, displacement, cube seams, arbitrary projections, depth bias and real cache lifetime still need integration tests.

## First series

Median GPU µs per update. All candidates redraw the same current octahedra. The full control copies affected faces, skipping clean idle faces. Both is the bounding rectangle of old and current coverage. Previous uses just the old bounding rectangle. Split merges intersecting old rectangles until the remaining set is disjoint. Aligned expands each to a 16-texel grid before merging.

| Case | Full | Both | Previous | Split | Aligned |
|---|---:|---:|---:|---:|---:|
| Walking | 222.40 | 35.38 | 27.35 | 26.72 | 28.60 |
| Fast jump | 227.52 | 131.99 | 48.34 | 48.63 | 50.10 |
| Separated pair | 221.34 | 160.30 | 153.01 | 27.22 | 28.88 |
| Nine separated | 230.40 | 196.80 | 192.30 | 80.88 | 84.82 |
| Departure | 136.00 | 31.46 | 24.92 | 24.80 | 25.40 |
| Near plane | 199.12 | 199.60 | 198.69 | 199.15 | 199.16 |
| 96 × 64² | 141.74 | 116.16 | 113.04 | 240.78 | 209.43 |

The tiny split raised average regions from 96 to 271.875 per update. CPU command recording grew from 48.4 to 90.0 µs. All regions are submitted in at most one copy call per update. Region count and texel count both matter. Neither cache misses nor physical DRAM bytes were measured.

[All 14 cases](results/summary.csv) · [Depth checks](results/check.csv) · [Raw timings](results/timing.csv)

## Fresh scenes and separate submissions

After the first series, fix a heuristic before timing new trajectories, caster counts and tile sizes. Per face, choose split if summed area plus 24,576 texels per extra region is less than the single rectangle area. Skip constructing the split list when the entire tile is smaller than the penalty. This is a device-specific trial value. Refit for other drivers or copy mechanisms.

| Case | Full µs | Previous µs | Split µs | Rule µs | GPU saved | CPU planning, full → rule µs |
|---|---:|---:|---:|---:|---:|---:|
| h64 | 145.82 | 113.34 | 197.28 | 113.46 | 22.19% | 1.73 → 9.24 |
| h128 | 149.62 | 97.45 | 136.10 | 97.46 | 34.86% | 1.33 → 6.12 |
| h256 | 137.43 | 73.36 | 82.83 | 72.48 | 47.26% | 0.70 → 3.85 |
| h512 | 169.70 | 59.67 | 42.68 | 42.38 | 75.03% | 0.23 → 1.37 |
| h1024 | 225.55 | 69.49 | 29.06 | 29.06 | 87.11% | 0.08 → 0.47 |
| packed | 237.64 | 71.02 | 69.03 | 69.13 | 70.91% | 0.08 → 0.89 |
| sparse | 225.38 | 103.27 | 37.61 | 37.68 | 83.28% | 0.08 → 1.09 |
| scatter | 222.76 | 101.72 | 79.89 | 79.82 | 64.17% | 0.31 → 3.97 |
| offaxis | 223.98 | 72.10 | 62.72 | 62.17 | 72.24% | 0.31 → 1.89 |
| handoff | 222.85 | 122.32 | 93.42 | 93.24 | 58.16% | 0.32 → 1.98 |
| clipped | 182.26 | 130.38 | 140.90 | 130.16 | 28.58% | 0.94 → 6.72 |
| crowded | 192.42 | 148.35 | 223.92 | 148.45 | 22.85% | 0.92 → 14.33 |

The rule beat full copies in all five launch medians in each of 12 cases. It did not always beat a single rectangle. On crowded 256² faces it bought no meaningful GPU benefit over Previous and increased planning by 4.76 µs. For small or numerous tiles, try the simpler planner first. This size sweep also varies population and coverage, so it cannot establish a universal tile-size cutoff.

[All 12 cases](holdout/summary.csv) · [Depth checks](holdout/check.csv) · [Raw timings](holdout/timing.csv)

## Measurement and failure detectors

- GTX 970, driver 582.78, 1 ns timestamp period. i7-6700K, x64 MSVC 19.44 /O2 /arch:AVX2 /fp:precise. Vulkan SDK 1.4.363.0, Slang 2026.17, SPIR-V validation. CPU plans use scalar double projection. This study does not claim SIMD throughput.
- Static nonuniform 4096² D32 atlas, separate working images, depth load/store and less test, 24 vertices per octahedron. Camera near 1 and far 32. A full initialization and frame zero precede each measurement. Timestamps include layout transitions, copies and dynamic depth rendering. Static generation, skinning, CPU submission, subsequent lighting and sampling are excluded. The first series batches eight updates in one command buffer. The second submits and waits per update. Compare against the control within each series.
- Five processes, shuffled cases and methods, two warm rounds and nine measured rounds. Each observation averages eight updates. GPU and CPU columns are medians of five launch medians. p95 is rank 43 of 45 eight-update averages. CPU planning repeats the preallocated planner 32 times. Recording excludes submission. CPU and GPU costs can overlap. Area is logical copy coverage relative to the control, using the medians of the launch totals.
- Separate validation KHRONOS runs with synchronization checking compare every D32 bit pattern after each update. Check seeds 0 and 100 differ from timing seeds 1–5 and 101–105. All valid candidates matched across 12,348,030,976 candidate/texel pairs (92 candidate cases × 8 × 4096²). This is finite coverage. The intentionally broken current-only copy left 3,633,500 wrong samples on jumps and 1,075,541 on departures. Skipping invalidation left 6,164,609 on reassignment. Both errors also triggered on the new handoff case. Counts sum across eight updates.

## Reproduce

Run here with Python 3.11+ from a full checkout. CSV replay needs only the standard library. Live runs need an x64 Visual Studio developer shell, Vulkan SDK with validation layers, slangc and spirv-val, and a suitable graphics/compute device. The harness shares [device helpers](../shadow-reuse/device.hpp) and [build helpers](../../trials.py).

```text
python -B bench.py
python -B bench.py --holdout
python -B bench.py --check-only
python -B bench.py --holdout --check-only
python -B bench.py --run --save fresh
python -B bench.py --holdout --run --save fresh-holdout
```

Next, test a real animated sequence including allocator churn, history after skipped updates, seams and a consuming lighting pass. Time a scissored depth draw separately and repeat on a second GPU. Keep a debug full-copy reference until the image and bound checks pass.
