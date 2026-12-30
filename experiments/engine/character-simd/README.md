# Skinning eight characters at a time

**AVX2 with input packing took 419.6 µs against 999.9 µs** for 512 characters with 128 vertices each. Both seeds favored SIMD in five of five launches. Including packing, tree p95 fell from 1188.1 to 456.4 µs. On dense meshes keeping the input permanently packed was 4.67% slower by median than packing each batch just before using it. Only two of five launches favored the resident input. Its p95 was better, so there is no clear winner between those two.

Each entry is µs to evaluate all poses and produce character-major vertex positions on one CPU thread.

| Case | one | pack | resident |
| --- | ---: | ---: | ---: |
| tail | 36.9 | 18.4 | 14.5 |
| bones | 422.7 | 204.1 | 80.8 |
| tree | 999.9 | 419.6 | 300.0 |
| repeat | 1000.6 | 413.0 | 304.0 |
| chain | 997.6 | 415.5 | 299.0 |
| dense | 5354.0 | 2214.6 | 2318.0 |
| crowd | 4145.2 | 1702.5 | 1274.9 |

Each character has 63 local 3×4 affine transforms with axis rotations and translations. One composes them in parent order per character. Pack gathers eight characters into 256-bit vectors, composes one bone across those characters and scatters the skinned positions. Resident starts with the same vector layout ready. Each vertex blends two bone-local points with complementary weights. Input generation, the initial resident layout, output poisoning and validation stay outside the interval.

Tail uses 19 characters, including three scalar remainders. Bones uses just eight vertices per character to emphasize the hierarchy. Tree and Repeat differ in seed. Chain has 62 parent links instead of a binary hierarchy. Dense uses 1,024 vertices each. Crowd uses 2,048 characters. The default is 512 characters with 128 vertices. All characters share topology and vertex influences. The result does not price different skeletons, visibility selection or GPU upload.

A separate double-precision path walks each vertex influence through its ancestors directly. Every returned coordinate must agree within 0.0001 scene units. The largest observed absolute error was below 0.0000012. Check with heterogeneous skeletons and visibility-driven compaction before committing to resident packets.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [CPU timing loop](../cpu.hpp)
