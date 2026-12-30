# Can memory layout alone turn a losing shader into a winner?

**Yes, on this scattered input.** Changing the slots that hold depths took the **same compiled proof pipeline** from **219.984 to 107.840 µs** per batch on the GTX 970. That cut time by **50.98%**. The fastest direct control in this run took 199.856 µs. The proof went from 10.07% slower than direct to 46.04% faster, winning all six launches after the change.

With four adjacent lanes active instead, the same change took **108.000 to 219.408 µs**. That more than doubled the time. Two randomly shuffled inputs barely moved. The earlier four-word proof was faster still on scattered data at 75.248 µs. This is a controlled test of the cause, with prepared data. It leaves out conversion, summary generation and deciding which layout to use.

## What changed

The [original comparison](../shadow-packets/LAYOUT.md) changed the layout, load width, accumulation and register use together. Here each group of 32 lanes still queries the same 32 tiles. Every tile has 64 depths. Keep the receiver, interval proof, answer, execution lane, loop and number of loads unchanged. Move **only the physical slots of depths within a group**, telling the same shader how to find them with one integer push constant.

The slot number is a five-bit integer. Rotation `r` moves its lowest `r` bits to the high end. The identity uses `r = 0`. In the scalar family a tap of tile `q` occupies the following array position.

```text
lane = q mod 32
slot = floor(lane / 2^r) + (lane mod 2^r) × 2^(5−r)
word = 2048 × floor(q / 32) + 32 × tap + slot
```

All five rotations are bijections. They use the same [Vulkan pipeline](rotate.slang), with 27 reported registers. The host supplies the matching buffer view and rotates the six aligned view locations through every position over six launches. The branch deciding which lanes need depth never reads the rotation.

| Active lanes | Slots before | Slots after a two-bit rotation | Modeled 32-byte sectors per scalar load |
| --- | --- | --- | --- |
| Scattered | 0, 8, 16, 24 | 0, 2, 4, 6 | 4 → 1 |
| Burst | 0, 1, 2, 3 | 0, 8, 16, 24 | 1 → 4 |

Each active lane still reads exactly 64 useful depth values. In Scattered, the four loads for one tap now land in the same aligned 32-byte region. In Burst, they move apart. This accounting assumes scalar loads as written with no reuse across load instructions. The model predicts the direction of the change. It cannot measure actual memory transactions, cache hits, stalls or DRAM bytes.

## One word per lane

All times are µs for a batch of 131,072 queries. Each rotation column uses the same scalar proof shader. Wide direct and wide proof are the previous four-word controls measured alongside it.

| Placement | r0 | r1 | r2 | r3 | r4 | Wide direct | Wide proof |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Scattered | 219.984 | 130.128 | 107.840 | 107.872 | 128.272 | 199.856 | 75.248 |
| Burst | 108.000 | 128.640 | 219.408 | 128.320 | 107.568 | 199.728 | 58.144 |
| Grouped | 51.264 | 51.376 | 51.376 | 51.392 | 51.472 | 199.664 | 50.336 |
| Random | 158.480 | 158.384 | 158.592 | 158.864 | 158.160 | 199.504 | 73.200 |
| Repeat | 158.160 | 158.560 | 158.480 | 158.960 | 159.008 | 199.632 | 73.168 |
| Rough | 220.032 | 220.208 | 219.440 | 220.160 | 219.792 | 199.760 | 211.744 |

On Scattered, pooled p95 fell from 221.216 to 114.912 µs at rotation two. On Burst it rose from 115.136 to 221.536 µs. The range across rotations was under 0.54% of the fastest median on either random input. Removing the proof and activating every lane kept the five scalar direct medians within 0.55% on every placement. The fully unresolved Rough input lost to wide direct for all proof methods.

The first five placements use identical logical data from the [original generator](../shadow-packets/packets.hpp). Each resolves 114,688 queries and leaves 16,384 to filter. The independent census sees four active lanes in each of 4,096 groups for Scattered and Burst, and 512 complete groups with work for Grouped. The two random orderings have 4,042 and 4,039 partial groups. Rough is a separate negative control with all queries unresolved.

## Does slot order still help with a four-word load?

**It does, and the best rotation changes.** With four consecutive words from one tile, a 32-byte region holds only two slots per step. Scattered lanes at rotation two land in 0, 2, 4 and 6. That still touches four regions. Rotation three places them in 0, 1, 2 and 3, so they touch two. Here `slot` indexes a four-word vector, and `tap` is split into its vector index and component.

| Placement | r0 | r1 | r2 | r3 | r4 | Prior wide proof |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scattered | 75.072 | 74.928 | 74.576 | 57.648 | 57.904 | 75.568 |
| Burst | 57.504 | 57.952 | 75.024 | 74.944 | 74.496 | 58.224 |
| Grouped | 50.112 | 50.080 | 50.192 | 50.144 | 50.336 | 50.336 |
| Random | 72.848 | 72.752 | 72.800 | 72.768 | 72.864 | 73.184 |
| Repeat | 72.800 | 72.832 | 72.992 | 72.976 | 72.800 | 73.280 |
| Rough | 211.328 | 211.248 | 211.392 | 211.504 | 212.368 | 211.824 |

This second run uses a separate four-word proof pipeline shared across all five rotations. The 27-register pipeline dropped from 75.072 to **57.648 µs**, saving 23.21% on Scattered. Its p95 fell from 77.504 to 58.624 µs. Against the previous wide proof remeasured in this run the saving was 23.71%. Rotation three took 30.33% longer than rotation zero on Burst. Both directions repeated in all six launches. On Rough the same rotation took 6.05% longer than the 199.440 µs wide direct control.

The selected order depends on which lanes filter together and how many bytes each lane requests. A plausible next test is to predict co-occurring lanes from past observations, then charge for writing the chosen arrangement. The random cases offer little incentive to rearrange, and a sudden change from Scattered to Burst can reverse the gain.

## Reproduction

```text
python bench.py --detail
python bench.py --check-only
python bench.py --check-only --four
python bench.py --run --save new-scalar
python bench.py --run --four --save new-vectors
```

Use Python 3.10+ for the [reader](bench.py). Regenerating requires a Windows x64 MSVC developer prompt and `VULKAN_SDK`. Recorded on a GTX 970 driver 582.78 with Slang 2026.23.1, Vulkan SDK 1.4.370.0 and MSVC 19.44. The [host](rotate.cpp) uses 128 threads per workgroup. All seven modules in each build passed SPIR-V validation. Separate runs used Vulkan synchronization validation.

Each case uses a 32 MiB depth buffer per layout. The harness keeps six views and the original scalar buffer resident, with a shared 2 MiB plane summary and 1.5 MiB receiver and 0.5 MiB result arrays. Every method uses the same logical inputs within a case. The [earlier shaders](../shadow-packets/packets.slang) provide direct, wide direct, plane and wide plane controls. The `p0` through `p4` timings use the rotating proof and `d0` through `d4` use its direct counterpart. Scalar and vector records come from separate runs. Compare against controls from the same run.

Each build records 6 launches × 6 placements × 14 methods × 9 randomized rounds. Each placement gets 1,024 direct conditioning dispatches and two warmup rounds. A launch contributes its median across nine measurements. The reported median averages the middle two launch medians. Pooled p95 uses sorted rank 52 of 54. GPU timestamps enclose the dispatch, excluding layout preparation, uploads, descriptor setup and readback. Every timed answer matches the independent 64-bit enumeration. A separate pass checks poisoned outputs, bijections, proof decisions and subgroup votes.

[Scalar checks](results/check.csv) · [Scalar timings](results/timing.csv) · [Scalar registers](results/stats.csv) · [Vector checks](vectors/check.csv) · [Vector timings](vectors/timing.csv) · [Vector registers](vectors/stats.csv)
