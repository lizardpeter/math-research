# Why the same shadow proof won or lost

**The hard part was feeding the few lanes that still needed data.** On a GeForce GTX 970, putting four samples from the same tile together reduced time by 4.75% when every lane filtered its tile. With only four of 32 lanes still filtering, the corresponding reduction was 64.84%. The second result depends on the way work was distributed.

This is a worked example from the [CPU and GPU shadow study](README.md). The test uses a 32 MiB storage buffer and 131,072 independent 8×8 integer depth queries. Every method returned the same count of lit samples as the scalar reference. These measurements apply to this synthetic filter. A complete renderer also has to produce the data, keep it current and handle variable shadow footprints.

**Controlled follow-up.** [Move the depths with the pipeline held fixed](../lane-permutation/). The same scalar proof went from 219.984 to 107.840 μs on Scattered and from 108.000 to 219.408 μs on Burst. The follow-up also checks the four-word version.

## One group of 32 queries

Each query asks how many of its 64 depth samples pass a comparison against a sloping receiver. A [conservative bound](../../geometry/depth-bounds/) can sometimes answer **all 64** or **none** using four summary words. An uncertain query must run the full filter. The proof itself costs time for every query.

We arranged the same tiles in two orders. In both, the proof answered 114,688 of 131,072 queries, or 87.5%. One symbol below represents one lane in a GPU subgroup. A `#` needs the full filter and a `.` has a proven answer.

```text
Grouped, repeating every eight subgroups

   1   ######## ######## ######## ########
 2–8   ........ ........ ........ ........    each

Scattered, every subgroup

 1–8   #....... #....... #....... #.......    each
```

The [subgroup census](results/audit.csv) counted 3,584 of 4,096 subgroups fully resolved in the grouped case. In the scattered case **zero** subgroups were fully resolved. All 4,096 still had work in the filter. For the original `plane` shader, the same number of successful proofs led to **53.15 μs grouped** and **222.08 μs scattered**. There is no sorting step in these numbers. The generator supplied both orders.

## What changed in memory

In the sketch, `A0` is tile A's first 32-bit depth value. Each row here shows the start of a block containing 32 tiles. The ellipsis stands for the remaining tiles in that block.

```text
One sample from each tile before advancing to the next sample

A0 B0 C0 D0 …   A1 B1 C1 D1 …   A2 B2 C2 D2 …   A3 B3 C3 D3 …

Four consecutive samples from each tile before advancing to the next tile

A0 A1 A2 A3   B0 B1 B2 B3   C0 C1 C2 C3   D0 D1 D2 D3 …
A4 A5 A6 A7   B4 B5 B6 B7   C4 C5 C6 C7   D4 D5 D6 D7 …
```

Within a block, tile position $l$ and sample $s$ index the following 32-bit words, with both indices starting at zero. The sketch assumes consecutive lane IDs map to consecutive tile positions. The census measures how many lanes fall back together.

| Representation | Word offset within the block |
| --- | --- |
| Interleaved words | $32s+l$ |
| Groups of four | $128\lfloor s/4\rfloor+4l+(s\bmod 4)$ |

The first layout puts the same tap from neighboring lanes next to each other. That is useful when most lanes need that tap. In the scattered example, lanes 0, 8, 16 and 24 need the full filter. For the first tap they read word offsets 0, 8, 16 and 24, each 32 bytes from the next. The second layout lets each active lane ask for four consecutive values in one `int4` expression.

### Why this might reduce traffic

Assume aligned 32-byte sectors and that the compiler issues the loads as written. Count the sectors touched by each load step, before any reuse across instructions.

| Four active lanes, eight lanes apart | Interleaved | Groups of four |
| --- | ---: | ---: |
| Useful bytes per active lane per step | 4 | 16 |
| Load steps per unresolved query | 64 | 16 |
| Sectors touched by the four lanes per step | 4 | 4 |
| Sum of sector touches per subgroup | 256 | 64 |
| Useful depth bytes across all four queries | 1,024 | 1,024 |

With all 32 lanes active, the same model predicts $4\times64=256$ touches for interleaved loads and $16\times16=256$ for groups of four. The potential gain depends on which lanes remain active.

**The 75% drop is a model prediction.** Actual requests, cache hits and DRAM bytes depend on the compiled instructions and the memory system. The [shaders](packets.slang) also change accumulation order, instruction scheduling opportunities and the number of live values. The driver reported 29 registers for `plane` and 26 for `widePlane`. This experiment measures those changes together. It cannot assign the improvement to memory layout alone.

## The comparisons that matter

The [GPU timing log](results/gpu.csv) uses `ramp`, `131072` tiles, `scattered`. Times below are median launch medians in microseconds, with five launches and 15 rounds per launch. The [register counts](results/stats.csv) came from a separate pipeline capture.

| GPU path | Interleaved words | Groups of four | Time reduction |
| --- | ---: | ---: | ---: |
| Direct filter | `direct` 210.848 · 28 registers | `wide` 200.832 · 24 registers | 4.75% |
| Same proof, summaries ready | `plane` 222.080 · 29 registers | `widePlane` 78.080 · 26 registers | 64.84% |
| Same proof, rebuild all summaries | `freshPlane` 433.312 | `freshWide` 296.576 | 31.56% |

The direct controls include a fully unrolled version at 206.016 μs. The fastest direct control was `wide`. The original proof took 10.58% longer than that control. Two different comparisons describe the improvement.

- **2.84×** compares the two proof implementations, $222.080/78.080$.
- **2.57×** compares the revised proof with the best direct implementation, $200.832/78.080$.

Rebuilding everything for one batch cost 95.744 μs more than direct. Even that timing assumes the depth data already has the desired layout. Conversion from a texture, uploads and sorting would add costs if required.

## The CPU needed a different fallback

On the i7-6700K, an AVX2 vector can hold eight 32-bit depths. In the original packet path one unresolved query forced all eight lanes through the expensive calculation. The revised `hybrid` path checks eight proofs in parallel, extracts the unresolved bits, then assigns all eight lanes to columns of **one** unresolved tile at a time. That keeps the fallback reads contiguous.

The [CPU log](results/cpu.csv) for the same scattered fixture gives 1,807.6 μs for the original packet proof, 617.3 μs for the hybrid and 1,461.4 μs for the fastest direct AVX2 implementation. That is a **2.37×** speedup over optimized direct filtering with summaries ready. Including a full rebuild raised the hybrid to 2,419.3 μs. The [assembly check](results/assembly.csv) distinguishes the scalar control from the vectorized loops.

## When might a rebuild pay for itself?

Suppose the depth data stays valid for $n$ batches of changing receiver queries. Let $D$ be the best direct time, $P$ the time with summaries ready and $F$ the first batch including a full rebuild. Estimate the incremental build cost as $B=F-P$. If other incremental costs such as packing and synchronization total $C$ over the same interval, reuse wins in this model when

$$
n(D-P)>B+C.
$$

For $P\ge D$, more reuse alone cannot help. Otherwise, start by setting $C=0$ to estimate the most favorable case. A positive margin below is time available for all omitted costs before direct becomes faster.

| Device | Estimated build cost | Saving per ready batch | Margin after 1 batch | After 2 | After 3 | First predicted win |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GTX 970 | 218.496 μs | 122.752 μs | −95.744 μs | +27.008 μs | +149.760 μs | 2 batches |
| i7-6700K | 1,802.0 μs | 844.1 μs | −957.9 μs | −113.8 μs | +730.3 μs | 3 batches |

These are **estimates from separate timing medians**. The experiment did not time a sequence sharing one build. Cache state, changing visibility, partial updates and layout conversion can move the crossover. A batch means 131,072 queries here. A frame may contain a different number of queries.

Run `python bench.py` in this directory to inspect the measured inputs. For this calculation use `wide`, `widePlane` and `freshWide` for the GPU and `row`, `hybrid` and `freshHybrid` for the CPU, in $D,P,F$ order. Use the CSVs for full precision. The [follow-up experiment](../shadow-reuse/) measured complete sequences. Both predicted thresholds held when data was ready. For a GPU starting with interleaved words, fusing conversion with summary construction gave a first tested win at four batches.
