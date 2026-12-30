# When does a collision candidate list expire?

**Groups moving together can keep their lists much longer.** Adding three units of shared motion per tick to 640 moving cubes left every collision unchanged. With this drift, a rebuild rule based on the spread of displacements took **700.2 μs** for 128 ticks. The best fixed interval took **1,715.6 μs**. The faster rule never receives the shared drift as a parameter for its motion test. It measures the spread from positions.

The result depends on the motion. With fast independent objects, rebuilding every two ticks took **2,655.7 μs**. Holding the candidate list for 32 ticks took **38,667.5 μs**. Each list had to cover almost any future encounter.

[Generator, kernels and reference](motion.hpp) · [Timing driver](motion.cpp) · [Runner](bench.py) · [All timings](results/times.csv) · [Pair tests, contacts and list sizes](results/counts.csv)

## What was timed

Each method returns every overlapping pair of axis-aligned cubes, including touching faces, at each tick. The table gives total microseconds for a sequence. Best settings are selected **after** measurement in each row. The number in parentheses is the tick interval for the fixed grid or the distance padding for other lists. Those quantities have different units.

| Motion | All pairs AVX2 | Per-pair expiry | Grid each tick | Best fixed interval | Two largest displacements each tick | Same with skipped scans | Relative spread with skipped scans |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sparse | 6398.5 | 2089.2 | 3903.8 | **641.4 (16)** | 818.9 (32) | 685.7 (32) | 676.4 (32) |
| Dense | 8645.5 | 7793.5 | 12498.8 | **6368.8 (8)** | 6490.8 (8) | 6429.8 (8) | 6394.1 (8) |
| Fast | 6390.1 | 10168.3 | 3916.6 | **2655.7 (2)** | 2769.6 (16) | 2697.2 (32) | 2656.5 (16) |
| Teleports | 6439.5 | 14277.2 | 3904.4 | **863.3 (16)** | 1038.9 (32) | 908.1 (32) | 901.5 (32) |
| Stationary | 6340.9 | 624.7 | 3811.2 | 155.3 (32) | 218.7 (8) | **78.0 (8)** | 79.1 (8) |
| Convoy | 6365.4 | 5286.5 | 4664.0 | 1715.6 (4) | 1862.0 (32) | 1753.3 (32) | **700.2 (32)** |

In the convoy the two-largest rule with 32 units of padding rebuilt 26 times. The relative rule rebuilt eight times. Its launch medians ranged from 694.3 to 714.4 μs, below the best fixed interval's 1705.2 to 2052.2 μs. With fast motion, the 0.8 μs gap between the best two totals is much smaller than their launch variation. Treat that as a tie. A stationary scene also permits simply caching its output, a stronger specialized baseline outside this test.

## Why it is safe under the stated conditions

Centers and positions are small integers. Cubes have side 24 and retain their orientation and size. The overlap predicate is $d=\max_a |x_{ia}-x_{ja}| \le 24$. Between ticks each individual coordinate can change by at most $s$. Any exceptional motion forces immediate invalidation before testing that tick.

- **Per pair.** For a positive gap $g=d-24$, the fastest closure is $2s$ per tick. Recheck after $\lceil g/(2s)\rceil$ ticks. Equality can produce a contact. Retest active contacts every tick. With zero speed, separated pairs need only be checked after invalidation. The event queue starts with an exhaustive scan and omits events past the end of the sequence.
- **Grid.** Store pairs with $d\le24+h$ at build time. Cells of side $24+h$ suffice because a qualifying pair must be in the same cell or one of 26 neighbors. For reuse over $k$ ticks including the build, padding $h=2s(k-1)$ covers all future contacts in that interval. Retest the candidates on each intervening tick.
- **Measured movement.** With padding $h$ in {8, 16, 32}, let $u_i$ be object $i$'s displacement since the build. The largest two distinct objects' infinity norms sum to an upper bound on any relative change. The `skin` variants scan every tick and rebuild when the sum exceeds $h$.
- **Relative movement.** Calculate $D=\max_a(\max_i u_{ia}-\min_i u_{ia})$. This is exactly the largest infinity norm of any pair's displacement difference. All common translations cancel. Every excluded pair had a coordinate gap greater than $h$, so it remains excluded while $D\le h$. The `span` variants compute the reduction using AVX2.
- **Skip the scan itself.** Either bound can grow by at most $2s$ per tick. From current bound $D\le h$, the next possible violation is $\lfloor(h-D)/(2s)\rfloor+1$ ticks away for $s>0$. With $s=0$ wait for an invalidation. The `skip` variants apply this to the two-largest rule. Their pair counts, contacts, builds and maximum live list sizes matched `skin` in all 18 comparisons. The same shortcut applies to `span`.

These arguments cover discrete sample times. Continuous collision detection, rotation, size changes and unannounced corrections require additional safeguards. See the [original question and kinetic data structures reference](../../../QUESTIONS.md#when-can-a-spatial-decision-be-reused).

## Throughput can hide a bad tick

The sparse scene illustrates the issue. Below, peak means the median of the five within-launch medians of sequence maxima. Worst is the largest observation across all trials. Wall-clock spikes can include OS interruptions.

| Method | Total μs | Tick p95 μs | Peak μs | Worst μs | Pair tests | Most live pair IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Grid each tick | 3903.8 | 31.0 | 48.5 | 165.6 | 20,552 | 0 |
| Every 8 | 729.7 | 38.9 | 42.6 | 157.5 | 31,671 | 212 |
| Every 16 | 641.4 | 55.2 | 59.6 | 87.4 | 76,541 | 541 |
| Every 32 | 1021.0 | 4.5 | 122.6 | 162.9 | 270,644 | 2,010 |
| Per-pair expiry | 2089.2 | 5.4 | 1631.2 | 2370.9 | 273,404 | 40,670 |

Four rebuilds in 128 ticks fit entirely above p95. Per-pair expiry also concentrates the initial scan into one tick. Teleporting objects every 11 ticks repeated that work and made the event queue slower than brute force. A frame deadline warrants separate rebuild and peak measurements.

## Reproduce and audit

Run `python bench.py` to check all 3,570 records and print the comparisons. In an x64 MSVC developer prompt on an AVX2 machine, run `python bench.py --run fresh-results` to compile, validate and time five new launches. The output directory must be new. Reread it with `python bench.py --read fresh-results`.

- Windows x64, i7-6700K, one thread, MSVC 14.44 `/O2 /arch:AVX2 /std:c++17 /EHsc`. Five launches, two warm-ups, seven timed rounds each, shuffled order with MT19937 seed 881. Each total, p95 and peak in the tables uses the median of the five launch medians. Tick p95 uses rank 122 of 128.
- The generator uses MT19937 seed 60763. Local coordinates reflect in a 768-unit box, or 240 units for dense motion. Velocities change on a staggered 17-tick schedule. Component limits are 1, 8 for fast, 0 for stationary and 4 for the convoy with its extra translation. The convoy grid accommodates a larger world. Compare methods within each scene. The code independently checks each step bound and verifies identical sparse and convoy contacts. Teleports force a new overlapping pair at the destination and reset all proofs.
- A separate exhaustive scalar reference checks all 204,480 pairs at each tick using interval endpoints. Each method's sorted pair list was identical at every tick in the validation round, including multiplicities. Generation, oracle and verification sorts are excluded. Timing covers reset, clearing heads, list construction, anchor copies, candidate retests, event maintenance, counters, clock reads and output generation. Vector capacities persist between rounds. There is no physics solver or renderer.
- Three contiguous coordinate arrays feed unaligned eight-lane vector loads. All-pairs handles the tail with scalar tests. The spread scan has no tail for 640 objects. MSVC assembly contained `vpsubd`, `vpabsd`, `vpmaxsd` and `vmovmskps` for the all-pairs path and vector min/max for the spread. The grid uses linked cell indices and indirect coordinate reads. Reported live IDs cost four bytes each and exclude spare capacity, heads, output and allocator overhead. No measured cache hit rate, DRAM traffic or stall breakdown is available.

**Next test.** A single object moving in the opposite direction can invalidate an entire convoy. Split into spatial groups, bound relative motion within and between groups and stagger rebuilds. Include the cost of migration and test the worst tick against a dynamic tree and a tuned fixed grid.
