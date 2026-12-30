# What stays visible when a blocker leaves?

**Counting the layers that fail each depth comparison saved 74.47% on a sequence with 15 of 1,536 rectangles changing per frame.** The counts survived changes to the underlying depth. They also survived an overlap 523 layers deep. When every rectangle moved, updating the counts cost 82.78% extra. Rebuilding nearest depth won that case.

The [earlier moving-shadow test](../weighted-motion/) assigned exactly two rectangles to each footprint and never changed the base. Here each frame supplies a global list of 3D rectangles and the current base depth. Projection, assignment to tiles, detecting object changes and storing every visibility mask and weighted sum are timed. The receiver planes stay fixed across each 12-frame sequence.

[Inputs and independent reference](scene.hpp) · [AVX2 kernels](kernels.hpp) · [Timers and negative controls](layers.cpp) · [Reader](bench.py) · [Raw timings](results/timings.csv) · [Counts](results/check.csv)

## Separate the base from the changing layers

For tap $i$ let $r_i$ be its receiver depth, $D_i$ its base depth, and $z_j$ the depth of projected rectangle $j$. Count how many rectangles cover the tap and lie strictly in front of its receiver.

$$
C_i=\sum_j [i\in R_j]\,[z_j<r_i],\qquad
V_i=[D_i\ge r_i]\,[C_i=0].
$$

This is exactly the comparison against the minimum of the base and all covering depths. It needs no sorting. Subtract the old rectangle's contribution and add the new one after any edit. A removal only subtracts. An arrival only adds. For a new base, reuse $C_i$ and redo the first comparison. Changing a receiver can change **every** contribution on its tile and would require invalidation beyond what is measured here.

Two tempting shortcuts break. On the 15-change input, clearing the old rectangle's bits without tracking remaining multiplicity made **9,519** wrong tap decisions. Using the previous base with correct current counts made 2,711. Even changing just one tap in each of 128 tiles per update caused 579 errors with the stale base. A negative control counts differences over the full sequence.

## Results

Median μs per sequence, one i7-6700K thread. The first three methods rebuild from scratch. Depth uses an AVX2 nearest-depth buffer. Lists builds a full tile index in two passes and evaluates a 64-bit mask per rectangle and tile. Fused applies the same masks directly during tile enumeration. No spatial lists are supplied to any method.

| Sequence | Depth | Lists | Fused | Dense | Slice | Cached | Promote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Empty | 481.7 | 491.2 | 348.9 | 290.5 | 295.9 | **226.4** | 306.4 |
| Still | 1,866.9 | 2,111.2 | 1,931.8 | 421.9 | 505.0 | **418.4** | 511.9 |
| 15 change | 1,863.0 | 2,142.7 | 1,938.5 | **475.7** | 554.1 | 505.6 | 530.1 |
| 15, new seed | 1,840.1 | 2,141.0 | 1,908.0 | **454.8** | 541.5 | 469.0 | 526.8 |
| 154 change | 1,878.6 | 2,137.3 | 1,982.5 | 741.8 | 971.3 | 961.7 | **701.8** |
| 154 rotating IDs | 1,886.8 | 2,136.5 | 1,904.1 | **751.3** | 991.1 | 1,007.6 | 1,392.6 |
| 768 change | 1,870.3 | 2,165.3 | 1,939.0 | 1,996.5 | 2,889.2 | 2,983.4 | **1,445.7** |
| All change | **1,840.5** | 2,141.8 | 1,913.5 | 3,364.1 | 5,054.0 | 5,223.4 | 2,242.0 |
| All base tiles change | 1,867.5 | 2,131.8 | 1,931.9 | **438.6** | 519.6 | 544.9 | 520.5 |
| 15 with one full reset | 1,834.0 | 2,104.8 | 1,893.9 | **738.0** | 959.4 | 918.8 | 1,555.7 |
| Pile of overlapping layers | 2,204.0 | 2,188.4 | 2,367.7 | 837.6 | 1,205.0 | 1,191.7 | **781.1** |
| Single-tap edits | 1,871.3 | 2,117.8 | 1,945.6 | **429.5** | 518.5 | 466.4 | 519.7 |

- **Dense** uses 16-bit signed counts for 16 taps at a time. It costs 256 KiB for counts. On the primary sparse case it visited 11,779 object-tile pairs including the initial build, compared with 117,311 for full enumeration. Median time fell from 1,863.0 to 475.7 μs and pooled p95 from 2,414.6 to 516.2. On the new seed it saved 75.28%. Both comparisons held in five launches. When all objects moved, removing and adding touched 213,572 pairs versus 111,318 for a full rebuild.
- **Slice** stores eleven 64-bit planes per tile, enough for all 1,536 objects, using 176 KiB. XOR each plane with the pending tap mask and propagate the carry through old one bits, or borrow through old zeros for removals. Stop when no bits propagate. OR all planes to find occupied taps. This smaller representation lost 16.48% against Dense for 15 changes.
- **Cached** also marks each tile touched by a changed, blocking contribution. For unmarked tiles, compare the complete current and prior base data with vector XOR and a zero test. Copy the previous result only on an exact match. This saved 8.75% over Slice with 15 changes but increased its p95 from 647.6 to 664.1 μs. Changing every base tile cost 4.87% extra over Slice.
- **Promote** removes a rectangle from the persistent sliced counts on its first change and redraws that rectangle into a transient mask on every subsequent frame. With 768 fixed movers it saved 22.70% over Depth in five launches. With 154 fixed movers the median beat Dense by 5.39% in four launches but its p95 rose from 837.3 to 1,062.4 μs. Rotating those identities cost 85.36% extra over Dense. A single frame of widespread change also leaves almost no persistent work to reuse.

On the 154-change input, building explicit tile lists cost 7.81% more than folding coverage into masks during enumeration. That difference includes the change of traversal order and memory access. It is not a standalone measurement of prefix-sum time.

## Workload and verification

- Each frame has 512×256 tap positions in 2,048 tiles. Rectangles use eighth-tap coordinates. Project by $(x+z,y-z)$, sample at $(8x+4,8y+4)$, include left and top ties and exclude right and bottom. A depth tie passes. Each tile has an affine receiver. Weights are the outer product of `1,2,3,4,4,3,2,1`, totaling 400. Five population counts evaluate the weighted sum of the surviving mask.
- Inputs are full snapshots with stable object slots. The default moving cases change 20 base tiles per update. Motion includes depth changes, removal and reappearance. Switch changes all objects and base tiles at frame index six. Pile starts with 520 coincident rectangles. Changing the seed from 97213 to 530917 tests the sparse case on new geometry. No path receives a list of movers.
- The independent scalar reference translates centers back to local rectangle coordinates and counts multiplicity tap by tap. The separate check compares every dense and sliced count, every output mask and every weighted sum. All timed runs repeat the output check after the timer. Counters assume the stated object capacity. The geometry is integer and orthographic. General triangle rasterization, moving receiver fields and full-frame effects are outside this study.
- [Assembly counts](results/assembly.csv) record named procedure bodies in the MSVC listing. The dense frame loop has four `vpmovmskb` sites against two for Slice. The depth stamp contains `vpminsw`. Both paths use AVX2 signed comparisons. These sites are static. No YMM stack operand was found in the listed frame bodies. This does not rule out spills elsewhere. Cache, branch and bandwidth counters were unavailable.
- Use `python bench.py --detail` for the archive. From an x64 MSVC developer prompt use `python bench.py --check-only` or `python bench.py --run fresh`. Build used MSVC 19.44, `/O2 /arch:AVX2 /FAs`. The archive contains 2,100 sequence times in ns, with two warm-up and five measured rounds per launch. Five launches vary case and method order. Use median of launch medians and pooled nearest-rank p95 over 25 samples. Times include expanding receiver planes and initializing required state. Scratch allocation, input generation and validation are outside the timer.

**Next test.** At a sudden change, reset the promoted set or rebuild the counts. Compare the cost of tracking turnover with the time lost when a formerly active object never leaves the transient set.
