# When should a moving box leave the cached pair list?

**Keep the old grid and temporarily add new positions for the exceptions.** With 16 fast movers among 2,048 boxes, this cut 19.78% off the AVX2 scan at the same limit of 96 exceptions. The same change saved only 0.35% in the crowded volume. Pricing the work online was less successful. A fixed limit of one quarter of the population beat the adaptive local policy on every sequence by median time, with two small differences that varied by launch.

[Previous experiment](../motion-outliers/) · [Solvers](solver.hpp) · [Traces and references](scene.hpp) · [Timing loop](adaptive.cpp) · [Reader](bench.py) · [Checks](results/checks.csv) · [Timings](results/timings.csv)

## Results

One CPU thread, **μs for 64 ticks**. Each local variant uses the same grid and exact current contact test. The cap determines when it rebuilds. Grid rebuilds an unpadded index every tick. See `python bench.py --detail` for all ten methods and per-launch totals.

| Path | Grid | AVX2 96 | Local 96 | Local N/4 | Local unlimited | AVX2 adaptive | Local adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal, 640 | 2,116.6 | 864.3 | 717.0 | 818.4 | 3,732.3 | 847.9 | 1,057.6 |
| Steady | 8,112.3 | 2,356.5 | 2,351.5 | 3,352.8 | 22,073.0 | 2,330.8 | 3,915.2 |
| Few | 8,105.5 | 3,115.7 | 2,499.5 | 3,515.1 | 22,121.3 | 3,109.9 | 4,066.0 |
| Many | 8,228.0 | 9,857.8 | 9,707.2 | 5,016.2 | 23,328.6 | 11,063.6 | 6,002.3 |
| Rotate | 8,196.7 | 8,698.6 | 7,530.2 | 4,798.2 | 24,738.1 | 8,826.4 | 6,276.8 |
| Burst | 8,182.2 | 5,619.4 | 4,538.1 | 4,574.7 | 24,846.7 | 5,636.9 | 7,690.7 |
| Dense | 32,916.1 | 18,326.4 | 18,263.0 | 21,881.4 | 86,586.1 | 23,720.8 | 25,025.3 |
| All fast | 8,174.0 | 9,669.5 | 9,650.6 | 9,708.6 | 34,281.7 | 9,740.5 | 9,738.8 |
| Large | 18,096.6 | 21,511.6 | 21,377.0 | 8,941.2 | 50,669.2 | 22,401.5 | 11,053.0 |
| Repeat | 18,164.1 | 21,684.2 | 21,466.5 | 9,062.5 | 50,751.4 | 22,487.1 | 11,235.8 |
| Storm | 18,240.3 | 11,662.5 | 9,880.9 | 10,028.7 | 61,474.8 | 11,676.2 | 10,080.3 |

- **Isolate the search.** On Few both 96 policies did five builds and handled 857 exceptions summed over reused ticks. Local reduced visits from 1,868,603 to 121,255, winning all five launches. Visits include build neighbors, retained candidates and inspected nodes or scan lanes. Eight contiguous scan lanes are much cheaper than eight indirect node visits, so these counts measure work, not time or cache traffic.
- **Isolate the cap.** On Large, allowing 1,024 exceptions instead of 96 cut builds from 32 to five. The largest group handled without rebuilding contained just 257 boxes. Local N/4 saved 50.59% against Grid and 50.11% on the repeat seed, winning all five launches on each. But p95 tick time on Large went from 311.7 to 631.3 μs. The rebuild spikes matter.
- **Price the mistakes.** On Burst, the adaptive local rule took 68.11% longer than N/4. It did seven builds against eleven but handled 17,695 exceptions against 2,439 by median. Rebuilding also prevents future work. A model comparing only the current exception cost with one rebuild misses that benefit. On All, even the best padded policy lost to Grid. Never rebuilding was slower than Grid on every path.

## Why temporary nodes work

All centers and half extents are integers. Use closed axis-aligned boxes, constant half extents, a displacement allowance `h = 12` and cell side `L = maximum diameter + 2h`. Each build stores one node per center and saves pairs whose gaps on **all** axes are at most `2h`. Such centers are within `L` on every axis, so 27 cells suffice.

At a later tick estimate the common translation `c` by rounded mean displacement from the build. Flag any box with a residual exceeding `h` on any axis. Any value of `c` preserves the argument. It only changes the number of exceptions. Over budget, rebuild immediately. Otherwise partition the contacts as follows.

1. Two unflagged boxes can close a gap by at most `2h` after the shared translation cancels. Retest their saved pairs.
2. For each exception query the old grid around its **current center minus c**. Ignore all old exception nodes. A touching unflagged box has its old center at most the sum of the half extents plus `h` away on every axis.
3. After the query, insert a temporary node at that shifted location. Two shifted exceptions keep exactly their current separation. The second sees the first, once. Pop nodes in reverse order to restore the old lists. Clamping both lookup coordinates to the same grid domain cannot increase the distance.

All emitted pairs must pass the current overlap test. The AVX2 alternative scans all N boxes per exception and uses ID order for exception pairs. Both approaches vectorize the mean and residual checks. Fixed caps 32 and 96 force identical rebuild decisions across implementations. The zero cap permits reuse only with no exceptions.

## Adaptive policy

Reset all prices on every sequence. Before seeing a usable exception price, allow 96 for the scan or N/4 for local. Measure each completed padded build and every nonempty exception stage. Use the first observation and then 75% old plus 25% new, ignoring exception groups smaller than four for estimating unit cost. Set the next cap to `floor(0.65 × build time / cost per exception)` clamped to [1,N]. The factor is a heuristic. Timing the policy is included. `priced` counts instrumented exception stages, including tiny groups. The model omits classification, retained pairs and future reuse. It never observes the cost of a rejected group.

A useful next comparison would accumulate the cost of **repeated** exceptions since the last build, and rebuild once that debt exceeds a build price. The burst result motivates this test. It gives no assurance that the new rule would win.

## Reproduce

```text
python bench.py --detail
python bench.py --check-only
python bench.py --run fresh
```

The first command reads the archive with Python 3.10+. The latter two use an x64 MSVC developer shell and AVX2. The run used an i7-6700K on Windows, MSVC 19.44 `/O2 /arch:AVX2 /EHsc /std:c++17`. Coordinates are separate 32-bit arrays with populations divisible by eight. The local solver reuses the head array, adding one link and one saved slot per possible exception. No cache, stall or memory traffic counters were collected.

- Equal uses 640 cubes of half side 12, 16 fast movers and a volume of side 768. Otherwise each half extent is chosen independently from 4 through 20. At 2,048 boxes the side is 1,152 and the steady, few, many and all cases have 0, 16, 192 and 2,048 fast IDs. Dense uses side 512 and 48 fast. Rotate changes the 128 fast IDs every eight ticks. Burst rotates 32 fast IDs with 768 during ticks 16–23 and 40–47.
- Large and Repeat use 4,096 boxes, side 1,408 and 256 fast IDs on seeds 19937 and 63497. Storm uses the second seed with 24 rotating fast IDs and two bursts of the whole population. Every path has common x drift of three per tick, reflected local motion with components redrawn every eight ticks from ±1 or ±9 inclusive, and forced instantaneous face contacts at tick zero and ticks congruent to six modulo 13. No solver receives group membership. Generator and shuffle order use the MSVC standard library.
- An independent endpoint sweep matched 2,562,371,584 scalar pair tests across 704 reference ticks and reported 249,519 contacts. Every run checks exact sorted IDs with multiplicity on every tick after timing. Five processes with shuffle seeds 82392–82396 each run two warmups and five timed rounds per method and path, 2,750 measured sequences. Timings include reset, classification, builds, pair output, instrumentation and adaptive pricing. Input creation, reference, sorting and comparison are separate. Vector capacities persist. Report the median of five per-process medians for each metric independently. Tick p95 is rank 61 of 64. Peak is the median summary of per-sequence maxima.
