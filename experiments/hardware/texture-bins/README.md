# How to restore locality when queries collide

**The same GPU binning method that helped near a surface lost on an easier set of shadows.** With 131,072 unordered receivers near contact, 32×32 spatial bins reduced the time for a 7×7 filter from 1,293.056 to 387.712 μs. On the same coordinates with mostly uniform answers, an unbinned proof finished in 246.400 μs. Even the fastest combination with coarse binning cost 313.952 μs.

The [previous inverse index](../texture-order/) required exactly one query per known grid cell. Here many receivers share coordinates, other cells have no queries, and every result must return to its own slot. All timings include the work to build the bins.

[Workload and verification](bins.cpp) · [Binning shader](bins.slang) · [Shared depth filter](../depth-textures/filter.slang) · [Runner](bench.py) · [Coarse measurements](results/timings.csv) · [Fine measurements](fine/timings.csv)

## Why contact changed the result

Both supplied-order controls return the same exact weighted integer numerator. Direct issues 16 hardware comparison gathers for the [D32 depth atlas](../depth-textures/). Wide builds two levels of min/max bounds, proves fully visible or fully blocked footprints and runs the same gathers on every unresolved query. The two rows with identical receiver coordinates are shuffled and contact. Only their depth comparisons differ. On contact 130,895 queries went through the expensive path, against 16,365 on shuffled.

First experiment, μs per complete sequence on the GTX 970. Bins are 32, 64 or 128 depth texels wide. The best binned column is the lowest measured median among 18 implementations on that case. The comparison uses the faster of the two unbinned controls. The table is a retrospective comparison, without a runtime selector.

| Input | Direct | Wide | Best binned | Binning method | Change in time |
| --- | ---: | ---: | ---: | --- | ---: |
| Ordered | 198.400 | 187.744 | 236.544 | Twice 128 | +25.99% |
| Shuffled | 1,294.368 | 246.400 | 313.952 | Rank 64 + wide | +27.42% |
| Contact | 1,293.056 | 1,511.808 | 387.712 | Twice 32 | −70.02% |
| New seed | 1,285.696 | 250.528 | 314.880 | Wave 64 + wide | +25.69% |
| Eight patches | 312.480 | 209.920 | 201.312 | Wave 32 | −4.10% |
| Mixed concentration | 585.664 | 223.424 | 284.448 | Wave 32 | +27.31% |
| Single hotspot | 63.968 | 207.104 | 106.752 | Twice 128 | +66.88% |

The signs held across five launches in each row. On contact the pooled p95 fell from 1,446.400 to 392.032 μs. The patches win was smaller but the pooled p95 also fell from 239.040 to 203.872 μs. On ordered the winning median belonged to Wide, but its 245.760 μs p95 exceeded the 240.832 μs p95 of Twice 128.

## What a saved atomic costs

Clear the histogram. Each receiver computes its cell from its integer position. Count the receivers per cell, form exclusive prefix sums, then write one 32-bit caller index per receiver. The depth shader follows the index and writes directly to the original destination. Order within a cell is unconstrained. There are no fixed-capacity bins or dropped queries.

- **Twice** uses one atomic increment per receiver to count. Placement uses a second atomic to reserve a position starting at the exclusive prefix.
- **Rank** saves the old value from the first atomic. Placement adds this local rank to the prefix. This removes the second atomic but adds 512 KiB of rank storage, one write and one read per receiver.
- **Wave** combines lanes sharing the first lane's cell into one atomic reservation. A population count gives its size. A prefix count gives each matching lane its unique offset. Other lanes reserve separately. All lanes save ranks as before.

Mixed concentration puts 65,552 requests in the busiest 32×32 bin. Wave 32 took 284.448 μs against 322.688 for Rank and 381.824 for Twice. Those are savings of 11.85% and 25.50% in five of five launches. At the single hotspot, all requests went to one bin. For contiguous groups of 32 the modeled first-pass reservation count dropped from 131,072 to 4,096. Nevertheless Wave 32 took 121.056 μs versus 117.440 for Twice. The work outside the atomic operations matters. The [census](results/check.csv) models group membership from input order and does not measure executed hardware instructions.

## Smaller bins changed which workloads benefited

The first prefix scan used one workgroup for all 256, 1,024 or 4,096 counts. The second experiment scans groups of 256 counts in parallel, then scans their totals in a single group. Placement adds the offset within the group to the prefix of preceding groups. This scales to 65,536 bins. It requires an additional dispatch and barrier. We reran the direct and wide controls alongside the new implementations.

| Second experiment, μs | Direct | Wide | Twice 8 | Twice 16 | Twice 32 | Best binned including all variants |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Ordered | 198.464 | 187.264 | 253.376 | 236.928 | 274.304 | Wave 16 at 234.112 |
| Shuffled | 1,283.872 | 241.728 | 407.776 | 359.328 | 383.456 | Wave 32 + wide at 325.728 |
| Contact | 1,295.872 | 1,510.656 | 408.864 | **360.448** | 383.776 | Twice 16 at 360.448 |
| Eight patches | 312.640 | 212.352 | 163.584 | 179.552 | 222.880 | Rank 8 at **162.624** |
| Single hotspot | 64.032 | 210.848 | 241.248 | 115.936 | 114.688 | Twice 32 at 114.688 |

For contact, the 16×16 bins saved **72.18%** against the direct control in this run, with p95 falling to 368.672 μs. For patches, Rank 8 saved **23.42%** over the wide proof even though 63,488 of the 65,536 bins were empty. Both won all five launches. The difference between Rank 8 and Wave 8 on patches was only 0.128 μs. The shared effect of fine spatial grouping was much larger. The finest bins lost to 32×32 on contact with the same Twice algorithm. The [fine census](fine/check.csv) shows only two receivers per 8×8 cell there.

The [first scan](results/stats.csv) for 32×32 bins reported 62 registers. Both [second-experiment scan shaders](fine/stats.csv) at this width reported 14. The two 32×32 runs have separate launch schedules. Differences between those runs cannot establish a causal effect of register count.

## Workloads and checks

- The field generator creates one query per jittered 4×8 region then makes every second query in four reuse the previous texel. The slopes, comparison depth and subpixel phase may differ on repeated coordinates. Ordered is the original traversal. Shuffled permutes the same records. Contact changes the comparison depth while keeping the same permutation and coordinate pattern. Repeat changes the seed from 40361 to 109337.
- Patches draws from eight 128×128 areas. Skew mixes the larger field with a 16×16 hotspot. Hot uses only that hotspot. It fills exactly four of the 8×8 bins and a single bin at larger widths. Duplicate counts refer to repeated positions. The output remains one visibility value per receiver.
- A 512 KiB index buffer maps the binned array to the source. Rank and Wave also need 512 KiB for ranks. Two temporary buffers hold the counters and ranks. The optional proof reuses the buffers after placement. The timer includes clearing the histogram, counts, scans, placement, barriers, any proof construction, gathers and writing results back. The query and image inputs start resident. Persistent allocation, generation, staging, audits and readback are outside the timer.
- In each of two verification rounds per implementation the CPU checks every output against independent enumeration of the 49 bilinear comparisons with all four taps. It also checks that the original records were preserved, the index contains every caller exactly once and keys are nondecreasing. The two experiments checked **73,400,320 output values and 66,060,288 indices**. Orders inside bins may vary by execution. Synchronization and SPIR-V validation passed. The 32-lane model does not substitute for cache, bandwidth or atomic contention counters, which were unavailable.
- Run `python bench.py --detail` and `python bench.py --fine --detail` for the archives. From a Windows x64 MSVC developer prompt with `VULKAN_SDK` set, use `python bench.py --check-only` or `python bench.py --run --save fresh`. Add `--fine` for the two-pass version and choose a different output directory. Keep the sibling depth and packet studies. Compiler, SDK and driver match [the depth texture study](../depth-textures/).
- Across the two experiments, 9,800 GPU intervals cover seven inputs, 20 pipelines or combinations per input, five launches and seven shuffled rounds after two warm-ups. Medians are medians of launch medians. The pooled p95 is nearest rank over 35 rounds. Measurements are for a single shadow query pass on generated scenes.

**Next test.** In the combined methods every query goes through binning before its proof. Reverse those stages, bin only unresolved queries and include the cost of generating an indirect dispatch and returning all answers.
