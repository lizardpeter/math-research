# 75 · Choosing a glossy shader inside a workgroup

**Rearranging 128 receivers reduced time by 60.58% on interleaved materials.** Testing each light independently without rearrangement had cost 7.26% on that input. A subgroup vote alone also lost. The measured win includes constructing the permutation, three barriers, lighting and writing the answer to the original address.

## What the GPU decides

This extends [the angular bound](../gloss-bounds/) for one linear specular channel under eight horizontal square lights. It keeps the original positive quadrature weights, angular inequality, absolute omission budget of 0.0001 per receiver and 0.000099 internal allowance. Choosing a method only decides whether to spend time testing a bound. Every skipped emitter has to pass the bound.

The first three columns are fixed programs. **full** evaluates all eight, **cone** uses an equal share of the allowance per light, and **budget** carries the remainder between lights. The other six use a heuristic. Try the angular test if roughness is below 0.23, the squared panel radius is below 0.02 times the squared vertical gap, and each panel costs at least four taps. All panels share the same height and size here.

- **lane** chooses independently. **vote** requires unanimous subgroup eligibility.
- **order** packs eligibility into four shared 32-bit words with atomic ORs. Counting set bits up to each lane gives its new position. Eligible lanes fill forward and others fill backward. Threads load their assigned inputs and scatter to the original output location.
- **stage** also caches the three four-component records per receiver in shared memory. The two **Vote** suffixes apply the subgroup decision after rearrangement. A single straddling subgroup can lose opportunities but cannot invalidate the error bound.

## Timing

GPU µs for 131,072 receivers. The input generator and global sorting for the illustrative **sorted** input are outside the timer. Every operation of the local grouping methods is inside it.

| Input | full | cone | budget | lane | vote | order | orderVote | stage | stageVote |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ring | 579.936 | 63.776 | 61.536 | 64.736 | 64.544 | 66.560 | 65.568 | 64.768 | 63.328 |
| center | 579.296 | 125.056 | 130.528 | 125.376 | 126.080 | 131.648 | 130.272 | 129.408 | 128.832 |
| random | 579.072 | 618.528 | 605.856 | 610.368 | 597.600 | 292.896 | 289.312 | 292.352 | 289.120 |
| rough | 581.824 | 628.288 | 627.776 | 603.680 | 601.888 | 609.024 | 605.216 | 586.464 | 586.208 |
| stripe | 579.968 | 622.080 | 609.568 | 613.472 | 601.440 | 230.112 | 228.608 | 239.648 | 237.984 |
| sorted | 579.488 | 196.448 | 196.736 | 192.544 | 191.104 | 195.424 | 195.328 | 190.176 | 189.152 |
| point | 68.800 | 81.760 | 80.224 | 73.536 | 71.808 | 74.752 | 74.208 | 72.064 | 70.944 |
| four | 171.168 | 197.696 | 194.816 | 201.600 | 184.192 | 107.232 | 104.672 | 106.176 | 104.192 |
| half | 578.848 | 621.056 | 619.584 | 616.576 | 600.352 | 346.432 | 345.120 | 336.768 | 335.776 |
| wide | 581.440 | 635.904 | 629.568 | 603.872 | 605.120 | 611.488 | 607.296 | 595.008 | 586.944 |
| fresh | 579.200 | 618.816 | 614.912 | 615.392 | 599.520 | 380.416 | 377.664 | 370.688 | 366.304 |
| dark | 578.912 | 63.936 | 61.792 | 602.272 | 607.840 | 614.016 | 611.488 | 592.480 | 591.776 |

The **stripe** input has one rough receiver every four positions. **sorted** is a permutation of those same records. Both let **cone** skip exactly 786,432 of 1,048,576 pairs. On **stripe**, **orderVote** won all five launches against the fastest fixed program, **full**, with p95 of 231.168 versus 584.608 µs. On **sorted**, plain **vote** already took 191.104 µs and **orderVote** cost 195.328 µs. Order determines whether lanes can avoid the expensive path together.

**stageVote** saved 50.07% on a random 25% rough mix, 41.99% with alternating roughness and 36.76% on a different seed with rotated lights, one central light and a random 37% rough mix. All three won 5/5 against **full**. A single tap lost 3.12%. The wide, tilted case lost 0.95%. Staging used 48 reported registers versus 40 for the index permutation. It won some mixes and lost others. Neither timing nor register count measures cache traffic.

**ring** and **center** use smooth receivers under off-axis lights or one central light. **rough** and **dark** use rough receivers with bright or faint lights. **point** and **four** use the striped arrangement with cheaper quadrature. Other rows have 16 samples per emitter.

## Follow-up on faint lights

On **dark** the selector spent 591.776 µs because it treated roughness as a reason to skip the cheap bound. The running bound took 61.792 µs. A second test tried to reject the entire list with one inequality. The first light having power at most 0.001 triggers the test. The proof itself sums every nonnegative power and finds the smallest positive gap.

Let $b$ be roughness to the fourth power, $h$ the minimum gap, $P$ the sum of powers and $C$ the numerator from [the original bound](../gloss-bounds/bounds.slang), including panel area. Each angular denominator factor is at least $b$, so the total is at most $CP/(b^2 h^2)$. The shader compares by multiplication after the group barriers. Failure falls back to **stageVote**. The same bound applies to a subset because each omitted contribution is nonnegative.

Independent timings in µs. **whole** includes reading all eight powers and heights when triggered.

| Input | full | cone | budget | stageVote | whole |
| --- | ---: | ---: | ---: | ---: | ---: |
| ring | 575.456 | 64.032 | 61.184 | 63.360 | 63.264 |
| random | 572.192 | 610.592 | 598.144 | 283.872 | 286.208 |
| stripe | 575.616 | 620.480 | 607.392 | 236.992 | 237.696 |
| fresh | 580.640 | 623.968 | 615.264 | 367.232 | 367.808 |
| dark | 574.624 | 63.360 | 60.800 | 578.624 | 45.472 |
| outlier | 575.872 | 125.856 | 125.344 | 581.056 | 590.048 |
| rise | 579.648 | 63.840 | 61.248 | 582.880 | 45.504 |
| mix | 579.136 | 63.808 | 60.992 | 336.256 | 46.112 |

The all-rough **dark** list has power 0.00002 per light, **rise** uses 0.0009 and **mix** alternates rough and smooth at low power. The whole-list test omitted every pair on all three. On **outlier** the last light had power 8. The test correctly retained all eight in that fallback, taking 590.048 µs. Testing emitters individually took 125.856 µs. A useful next test would route an unsuccessful list test directly to individual bounds.

## Accuracy

A CPU double-precision reference independently sums the energy omitted by each returned bit mask and checks the retained terms. The largest omitted amount across both runs was 0.00003708 rounded up. Zero receivers exceeded the 0.0001 budget. The maximum retained error divided by one plus the retained value was below 0.00000516. The largest absolute error against the complete sum was below 0.00003708. These are sampled linear values. Exposure, additional lobes, texture fetches, longer light lists, dynamic history and visible image error require separate tests.

## Reproduce

The recorded platform was a GeForce GTX 970, driver 582.78, i7-6700K, Windows, Vulkan SDK 1.4.370.0, Slang 2026.23.1 targeting SPIR-V with SM 6.6 and -O3, MSVC 19.44 with /O2 /arch:AVX2 /fp:precise. Each workgroup has 128 invocations. The public kernel is a synthetic quadrature test.

Five process launches each shuffled the methods through two warm-ups and five measured rounds per input. Twelve baseline dispatches in a separate submission preceded each measured dispatch. Times are medians of the five launch medians. Pooled p95 is the 24th of 25 sorted values. GPU timestamps include loads, arithmetic, branching and output stores. They exclude the input generator, upload, readback and checking. Each timed output matched its own method's starting result byte for byte. A separate check run compared every result with double precision. SPIR-V validation and a separate run with Vulkan synchronization validation passed. Register counts come from a separate diagnostic run. Cache hit rates, bandwidth, occupancy and stalls were unavailable.

Use Python 3.10+ to read the archive. A rebuild requires an x64 MSVC developer prompt and VULKAN_SDK.

```text
python -B bench.py --detail
python -B bench.py --check-only
python -B bench.py --run --save rerun
```

[Shader](route.slang) · [Inputs and reference](study.cpp) · [Reader](bench.py) · [Errors](results/check.csv) · [Timings](results/timing.csv) · [Statistics](results/stats.csv) · [Shared dispatch](../shader-probe.hpp) · [Build and replay](../../trials.py)

Use the same commands with [follow.py](follow.py) for the second experiment and choose a new folder for each run. [Follow-up checks](followup/check.csv) · [Timings](followup/timing.csv) · [Statistics](followup/stats.csv)
