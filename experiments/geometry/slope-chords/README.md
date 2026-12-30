# Two directions can certify a third

**Two depth summaries that both fail on a query can answer it together.** A weighted average of their lower bounds sometimes proves that all 64 taps pass. The upper bounds work the same way for a fully blocked tile. Only two interior weights ever need testing. With integer comparisons we can tighten the final inequality again, without division or fetching another depth.

On a constructed case that needs a one-third weight, testing only the midpoint took 1,756.992 μs on a GTX 970. Allowing both interior weights cut this to **589.216 μs**. On a different case the extra integer test cut 1,755.072 to **589.792 μs**. Every comparison starts cold and includes eight batches of 131,072 queries. Independent slopes and noisy depth still favored direct filtering.

[Proof and integer example](PROOF.md) · [Rational cross-check](envelope.py) · [Shader](slopes.slang) · [Inputs and CPU oracle](slopes.cpp) · [Runner](bench.py) · [Timings](results/timings.csv) · [Decision counts](results/check.csv) · [Registers](results/stats.csv)

## When the old proof is worth keeping

The [earlier refresh experiment](../refresh-on-fallback/) found that recomputing a summary during a necessary fallback can make the next query cheap. It can also evict the only useful summary. The new controls separate an isolated excursion, a lasting change and repeated alternation.

| Eight batches, μs | Direct | Keep first | Refresh immediately | Wait for repeat | Two directions | Two compact directions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Steady | 1,588.4 | 382.4 | 380.4 | 380.7 | 398.2 | 341.4 |
| One excursion | 1,588.4 | 568.9 | 788.4 | 572.8 | 617.4 | 546.5 |
| Permanent change | 1,588.6 | 1,686.8 | 582.9 | 776.5 | 684.7 | 581.8 |
| Alternate two uniform directions | 1,589.0 | 1,129.0 | 1,812.4 | 1,144.0 | 651.8 | 565.8 |
| Alternate uniform and mixed | 1,587.6 | 1,128.3 | 1,811.4 | 1,143.3 | 1,213.6 | 1,126.0 |
| Cycle three directions | 1,588.9 | 1,314.5 | 1,812.5 | 1,335.5 | 1,480.2 | 1,355.1 |

- **Waiting helps only some histories.** Requiring the current slope to match the previous batch before replacement saved 27.35% against immediate refresh on the excursion and cost 33.21% extra on the permanent change. Both differences held in five paired launches. The compact single-summary refresh was fastest on the permanent change at 527.680 μs.
- **Two slots solve a specific problem.** The first slot stays pinned. The second starts as a copy and takes the newest distinct unresolved slope. On two alternating uniform slopes, the second slot avoided every fallback after the first two batches. On the earlier alternation half the answers were genuinely mixed and needed the taps anyway. On a three-way cycle the second slot repeatedly replaced a still useful direction. Keeping the original alone was faster there.
- **Layout still matters.** Packing both slopes and endpoints into two words per summary saved 13.19% over the four-word format on the uniform alternation, with identical decision records. The pooled p95 fell from 654.336 to 568.512 μs. With one compact summary, steady took 332.192 μs. Spending the same four words as the original single summary on two compact directions need not be optimal for a stationary view.

## What does combining the bounds buy?

All columns after direct use the same four words per tile for two compact records. Each column adds or changes the mathematical decision only. The search replaces the midpoint by testing the weights where the blended x or y slope matches the receiver. The last variant also uses the integer comparison rule. Each method refreshes its second slot on an unresolved new direction, so a single additional proof can avoid several later misses.

| Eight batches, μs | Direct | Endpoints | Add midpoint | Search weights | Search + integer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Midpoint required | 1,588.7 | 1,755.6 | **585.1** | 589.0 | 589.5 |
| One-third required | 1,588.5 | 1,755.9 | 1,757.0 | **589.2** | 590.0 |
| Fractional floor | 1,588.8 | 1,755.8 | 1,756.6 | 1,755.1 | **589.8** |
| Oblique, noisy | 1,588.3 | 1,754.9 | 1,756.3 | 1,389.4 | 1,389.5 |
| Independent directions | **1,588.9** | 1,748.5 | 1,748.4 | 1,746.0 | 1,746.5 |
| Small drift | 1,587.9 | 1,069.2 | 1,053.1 | 1,050.9 | 1,045.1 |
| Curved patches | 1,588.2 | 1,107.2 | 1,096.7 | 1,096.1 | 1,094.6 |
| Rough | **1,587.0** | 1,694.7 | 1,694.1 | 1,695.0 | 1,694.6 |
| Extreme depths and slopes | 1,588.2 | 1,240.7 | 1,214.2 | 1,194.4 | 1,194.3 |

**How to interpret the strongest results.** The first three rows deliberately isolate different inequalities. On the fractional floor the ordinary search updated the second record 917,504 times. The integer rule updated it just 131,072 times. The three intermediate batches contributed 393,216 newly certified footprints, leaving the stored slope available for another 393,216 hits. The resulting 62.88% saving against direct held in all five launches, with launch medians of 589.344–589.952 μs. It still lost at two batches, 439.616 versus 402.080 μs, and first won at four of the tested counts 1, 2, 4 and 8.

**Failure cases affect the recommendation.** On the noisy oblique variant the integer method saved 12.52% against direct. With independently changing slopes it lost 9.92%. On rough depth all 1,048,576 answers were mixed and it lost 6.78%. On drift the earlier robust `choose` fit took 962.0 μs and on the extreme test it took 924.2 μs, both faster than any two-direction policy. The tiny 0.1 μs difference between the last two columns on extreme inputs favored the integer version in only two launches. Use these as reasons to benchmark alternatives for a known workload. None establishes how often a particular direction pattern occurs in a renderer.

## Inputs and controls

Each plane record stores two integer slopes and the extrema of depth minus their linear contribution. The ordinary record uses four 32-bit words. The compact version stores each biased slope and endpoint in a single 32-bit word. With 131,072 tiles, one compact record per tile uses 1 MiB. Two use 2 MiB or 4 MiB without packing. The depth buffer is 32 MiB in the four-consecutive-sample layout, receivers occupy 1.5 MiB per batch and results another 0.5 MiB per batch.

- `direct` reads 64 taps. `five` and `choose` build [robust planes](../receiver-plane/) independently of receiver history. `fused` builds on the first query and retains its record. `refresh` changes the record on every unresolved new slope. `uniform` requires an all-pass or none-pass result before replacing it. `delay` compares two slope words from the previous resident batch on fallback. `small` is compact immediate refresh.
- `pair`, `chord` and `fan` test endpoints, midpoint or the weight search. `densePair`, `denseChord` and `denseFan` have identical rules with compact records. `rounded` adds the integer inference to the compact search. In a two-slot method the first proof can return before the second lookup. A full fallback reads all taps, computing the count and any new extrema together. There is one initial dispatch and one per later batch, with synchronization before consuming written state. Reported sizes are active data, excluding allocator slack and scratch buffers held by the shared harness.
- The directional stress inputs add two meeting affine arms to a random background plane. Alternating slopes follow opposite arms. A third query can use an intermediate direction or an independently oriented third arm. The fractional test uses the profile in the [worked example](PROOF.md#one-extra-inference-from-integer-depth). Oblique inputs rotate the ridge, add integer perturbations and vary the intermediate slope. Independent inputs choose slope and threshold shifts with no constraint that the answer be uniform. The limit control includes depth 0 and 65,535 and slopes ±64. `steady`, `oldFlip`, `drift`, `patches` and `rough` replay previous fixtures.

## Reproduction and validation

Run `python envelope.py` for the exact arithmetic check and `python bench.py --detail` for the archive. A Windows x64 MSVC developer prompt with `VULKAN_SDK` set supports `python bench.py --check-only` or `python bench.py --run --save fresh`. Keep the neighboring geometry and hardware studies for shared source and the replay control. Recorded on a GTX 970 with driver 582.78, Vulkan SDK 1.4.370.0, Slang 2026.23.1 and MSVC 19.44.

Every uninstrumented output was checked against 64-bit enumeration for every prefix length tested. Separate audit shaders wrote the certificate used, the count and the update decision. The CPU reconstructed every transition and compared the final record bits, including both compact slots. All 120 earlier control rows matched. The audit and timing builds passed SPIR-V validation. A separate synchronization validation run passed. The driver reported 27 registers for the compact endpoints, midpoint and search shaders and 28 for the integer version. Device cache hit, traffic, occupancy and stall counters were unavailable.

The archive has 40,500 timing intervals covering 15 scenes, 15 methods, four prefix lengths, five launches and nine measured rounds after two warm-ups. Order varies by launch and round. Report the median of the five launch medians with nearest-rank pooled p95. Timestamps cover startup, updates, barriers, answers and fallback. Allocation, initial upload of the prepared layout, readback, host checks and presentation are outside the timer.

**Next experiment.** A useful third direction might justify evicting the first when the second is repeatedly displaced. Measure the cost of detecting that situation using only past hits. Validate the policy on natural slope histories before assuming the constructed gains transfer.
