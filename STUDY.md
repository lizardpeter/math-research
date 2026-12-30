# Study template

## Question

State the operation, workload, and measurable outcome. What would make this change worthwhile?

## Reference and candidates

Name the conventional baseline, the best relevant alternative, and the proposed change. Give the formula or algorithm and cite its origin. Identify which part is being tested.

## Conditions

Define valid inputs, data sources or generators, units, seed, precision, tolerances, and fallback. Separate a mathematical proof from a finite test and from an empirical trend.

## Hardware cost

For performance studies, explain which bottleneck the change could remove and which cost could replace it. Use the checks relevant to the workload.

- **CPU.** Compare with an optimized vectorized implementation. Record the instruction set, actual SIMD width, data layout, alignment, tails and thread count. Inspect the compiled loop for scalar work, gathers, dependencies and spills. Try both adjacent and scattered inputs. Separate single-core performance from scaling and synchronization costs.
- **GPU.** Record workgroup and subgroup sizes. Alongside the fraction of cheap pixels, count groups that avoid the expensive branch entirely. Check coalescing, register use, stack or scratch traffic, shared memory, occupancy limits and barriers when observable. Time the production shader with diagnostics disabled.
- **Memory.** Vary the working set and reuse distance. Contrast dependent accesses with independent streams when latency is a candidate bottleneck. Distinguish useful bytes, estimated transactions and measured traffic. Report cache hit rates by level, sustained bandwidth and stall counters when available. Identify the counter source and what its denominator counts.
- **Total cost.** Include setup, packing, sorting, building or updating metadata, transfers, dispatch and fallback where the proposed change incurs them. Compare reuse and rebuild cases. If inputs already have a particular layout, state that assumption. Track memory footprint and the worst case.

Keep measured counters, compiler reports, models and hypotheses separate. Mark unavailable data explicitly. A time difference alone cannot identify a cache hit rate, register spill, occupancy level or memory stall.

## Reproduction

Include the smallest command that runs the comparison, the dependencies, and the expected output. Keep input generation deterministic where possible. Provide controls for degenerate and adversarial inputs.

## Results and limits

Link to the recorded results. For a timing claim, include hardware, compiler and flags, warm-up, repetitions, spread, end-to-end overhead and the quality comparison. Report a losing case and explain what the comparison cannot tell us. Counts of operations, memory accesses and eligible work can motivate a benchmark.

## Next experiment

Identify the cheapest additional test that could overturn the recommendation.
