# Can the GPU write next frame’s depth order cheaply enough?

**Yes for a persistent pattern with repeated queries.** A producer following the previous frame cut 4,588.704 to 3,643.104 µs against a fixed four-word layout when scattered queries repeated eight times per frame. All five launches improved. With one batch it lost 0.17%. Alternating the pattern each frame made the eight-batch method cost **12.61% more**, with p95 up from 4,293.184 to 4,781.056 µs.

The prior [permutation study](../lane-permutation/) assumed ready buffers. Here one GPU interval covers six frames, each with 131,072 new 8×8 tiles, fresh writes to a 32 MiB map, 0.5 MiB of per-tile bounds and routing, barriers, all queries, answers and any feedback. Input descriptors and receivers are already on the device. Compilation, host uploads and test readback are excluded.

| Placement, eight batches per frame | Fixed four | Rotated four | History | Current | Fixed eight | Direct four |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scattered | 4588.704 | 3435.712 | 3643.104 | 3462.656 | 3519.424 | 10904.704 |
| Adjacent | 3303.008 | 4285.792 | 3319.456 | 3345.952 | 3509.152 | 10900.032 |
| One reversal | 3949.280 | 3857.600 | 3736.928 | 3401.408 | 3509.536 | 10909.504 |
| Alternating | 3939.872 | 3857.376 | 4436.832 | 3402.496 | 3503.840 | 10907.584 |
| Mixed groups | 3707.584 | 3783.712 | 3385.088 | 3339.904 | 3507.776 | 10908.096 |
| Random | 4357.344 | 4443.680 | 4319.328 | 4308.704 | 3521.472 | 10900.800 |
| New seed | 4363.520 | 4434.240 | 4327.584 | 4297.376 | 3513.536 | 10902.592 |
| All unresolved | 10902.944 | 11017.216 | 10912.896 | 10948.992 | 11084.800 | 10905.728 |

Each cell is µs for six frames. When receivers are available at production, the current vote saved 23.31% over history on alternating masks. It beat fixed eight by 4.79% on mixed groups and lost by 22.36% on random, repeated at 22.31% on a new seed. On Scattered the simple eight-word control beat history even at eight batches. The best fixed control matters.

**If no consumer requires the map, avoid making it here.** Recomputing the procedural noise cost 2,337.728 µs on Scattered at eight batches and was the fastest method on all 24 cases. It relies on an unusually cheap analytic generator. It cannot replace a general shadow rasterization.

## Which lanes belong together?

[GPU code](order.slang) uses 128 threads per workgroup and groups of 32. One tap is `base + 3x + 2y + noise` where the seeded integer noise is in 0 through 7. Receiver slopes match. A relative threshold at most zero passes every tap. Above seven none pass. Otherwise compare exactly. The 1, 4 or 8 batches use offsets cycling through 0 to 3. The difficult lanes remain difficult within each frame. Except on the all-unresolved control, four lanes per group require the full test.

A 32-byte aligned region holds two four-word requests. With identity order, lanes differing by toggling bit zero share a region. After rotating the five-bit slot right by three, toggling bit three identifies a pair. Two ballot intersections and population counts tell which arrangement contains more active pairs. A tie uses identity. This counts potential sharing, without measuring physical transactions.

History starts in identity order and stores the last batch's vote in a separate 96 KiB history buffer, one word per group per frame. Its choice differs from current on 4,096 of 24,576 groups for Scattered, 8,192 on one jump and all 24,576 on alternation. Current computes the vote in the producer. Neither can change a comparison result. The six materialized query pipelines reported 24 registers each.

The check run reads every stored depth, bound and layout flag after each frame of the longest sequence, checks history against independent CPU pairing, and verifies all answer counts against signed 64-bit enumeration. Every timed dispatch sequence is read back after the timestamps. The archive has 4,200 sequence intervals. Next test the method on measured workloads where a separate consumer requires the depth map and receiver masks can change within a frame.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run --save fresh
```

Python 3.10+ replays the archive. Use an x64 MSVC developer prompt with `VULKAN_SDK` to rebuild. Recorded on Windows with MSVC 19.44, `/O2 /arch:AVX2 /fp:precise` and an i7-6700K, GTX 970 driver 582.78, Slang 2026.23.1 and Vulkan SDK 1.4.370.0. Five launches, two warmup rounds and five shuffled measurements per launch. The reported center is the median of launch medians. Pooled p95 is rank 24 of 25. Per-kernel cache hits, DRAM traffic and stalls were unavailable. Register counts come from a separate build statistics run. The shaders passed SPIR-V validation and a separate run used synchronization validation.

[Source](study.cpp) · [Reader](bench.py) · [Shared driver](../../trials.py) · [Checks](results/check.csv) · [Timings](results/timing.csv) · [Registers](results/stats.csv)
