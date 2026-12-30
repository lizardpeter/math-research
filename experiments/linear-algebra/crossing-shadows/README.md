# What if the edges cross and motion is unknown?

The [first moving-edge test](../moving-shadow/) supplied the true position of a single shadow edge. Here the encoder sees only binary observations and the locations of any gaps. It must estimate motion and serialize its output within the same byte limit as the other methods.

**The best coordinates depended on which objects moved together.** Two independent crossing shadows were lossless with two runs per frame when fully observed. Nine slats translating together needed only one 16-byte template and 128 one-byte offsets. The same single-template assumption failed when blockers appeared mid-sequence.

[Code and runner](bench.py) · [Primary results and timings](results.csv) · [16 additional observation masks](results.extra.csv)

## Reconstructing missing observations

Each clip is 128 frames of 128 binary positions. The full bit-packed clip takes 2,048 bytes. The primary mask hides 5,427 of the 16,384 values, including four whole frames. The table gives the median percentage of **hidden values** misclassified over 16 additional masks with new random gaps. Lower is better. All compressed methods use a 512-byte slot, including motion, indices, scales and padding. Nearest-time fill is an uncompressed reference.

| Method | Crossing shadows | Translating slats | Arrivals and departures | Random flips |
| --- | ---: | ---: | ---: | ---: |
| Nearest-time fill, 2,048 B | 4.013 | 22.888 | 4.182 | 30.860 |
| Majority per four positions | 4.450 | 22.806 | 8.570 | **23.431** |
| Longest runs | **3.836** | 23.453 | 10.880 | 25.455 |
| Sparse 2D Haar | 6.719 | 22.921 | 9.649 | 23.642 |
| Fixed rank one | 22.556 | 22.550 | 21.272 | 33.062 |
| Shifted rank one | 13.044 | 10.974 | 19.844 | 31.375 |
| Binary codebook | 5.405 | 19.708 | **5.361** | 32.532 |
| Shifted codebook | 5.206 | 19.591 | 6.384 | 33.896 |
| Refit one translated template | 15.495 | **1.542** | 28.777 | 33.498 |

Bold marks the best compressed result per column. The extra masks vary which random observations are hidden. The underlying motion and structured gaps stay fixed. This does not test generalization to different geometry.

**Fitting only observed evidence helped the slats.** On the primary mask the refit made 52 errors, all hidden. Shifted SVD made 553 errors on hidden positions and 99 on observed positions. Across the extra masks, refit errors on hidden positions ranged from 0.899% to 2.600% versus 9.634% to 12.975% with shifted SVD. A low average still hid one primary frame with 34 wrong positions out of 128. A renderer would need to detect loss of confidence or re-evaluate those frames.

**More storage could preserve mistakes.** On the primary slats the shifted codebook's hidden error rose from 17.118% to 21.061% when its slot doubled. It could now reproduce more of the nearest-time guesses. On arrivals the ordinary codebook improved from 5.528% to 4.496% hidden error when enlarged. Correctly reconstructing the encoder's filled input and recovering the true motion are different objectives.

## Complete inputs and failure cases

At 512 bytes, storing the longest two runs recovered both crossing shadows at every frame. Shifted SVD still missed 11.963% of all positions and a fixed SVD missed 22.644%. On the slats, shifted SVD, shifted codebook and the refit were all exact. On arrivals the unshifted codebook missed 2.704% and the refit missed 18.787%. The arrivals contain frames that cannot be produced by translating one template. None of these lossy tests provides a conservative visibility proof.

## How the bytes are spent

Each decoder receives a method, a slot size and the slot's bytes. Dimensions are fixed. No source positions, missing mask or other clip data reach the decoder. Every unused byte is zero padding. Results record both allocated and used bytes.

- **Fill.** Start from the closest observed sample in time at each position, preferring earlier observations on a tie. This is an offline reconstruction using both past and future data. The generator creates bounded crossing intervals, a nonlinearly translating nine-slat pattern, extra blockers that appear and disappear, and an 18% independent flip stress case. The primary gaps use seed 6181, random removal probability 25% plus contiguous holes and frames 62 through 65. Additional gaps use seeds 8327 through 8342.
- **Blocks and runs.** Store one majority bit per group of four or two positions, resolving ties to zero. Alternatively keep two or four of the longest foreground intervals per row, with one byte per endpoint. These are independent frame encodings. They require no velocity input.
- **Haar.** Retain the largest 128 or 256 coefficients of an orthonormal separable transform. Each uses a 16-bit location and FP16 value. Apply a 0.5 threshold to the inverse transform.
- **SVD.** Each component uses 256 int8 values plus two FP32 scales, with singular values absorbed into the left factor. The two slot sizes fit ranks one and three. The shifted form also spends 128 bytes on integer offsets maximizing circular binary overlap with the first filled frame. Invert the shifts and threshold the reconstruction at 0.5. Ranking is on binary errors after quantization.
- **Codebooks.** Greedily add the farthest frame under nearest-template Hamming distance. Charge 16 bytes per template and one index per frame. With shifts, spend one more byte per frame and find the best translation by FFT correlation. A 512-byte slot holds 24 ordinary or 16 shifted templates. Stop early at zero error.
- **Refit.** Initialize from the most observed row after filling. Score a shifted template with weights +1 for observed foreground, −1 for observed background and zero for holes. Maximizing correlation is equivalent to minimizing observed Hamming loss. Interpolate unwrapped shifts across blank frames, align the observations and update each template bit by majority vote. Stop after four passes or when unchanged. Store the profile and shifts in 144 bytes, then correct observed disagreements in raster order with 16-bit one-based positions until the slot fills. Zero means unused. Interpolation assumes less than half a row's motion between supported estimates. Circular shifts are a reversible reindexing. They may select physically implausible correspondences.

## Timing and reproduction

Run `python bench.py` with Python 3.12 and NumPy 2.3.5 to report the recorded cases. `python bench.py --run new.csv` builds and decodes all payloads and writes `new.csv` plus `new.extra.csv`. Use fresh filenames. The checks include an inverse Haar round trip, direct comparisons of masked correlation scores, validation of shifted Hamming scores and exact expected reconstructions. The reader reports wrong bits overall, on hidden inputs, and in changes between adjacent frames. Raw data include errors on observed positions and the worst single frame.

Primary timings on an i7-6700K use the median of seven shuffled repetitions after a validation round. The Python process requests single-threaded numerical libraries. Times include filling, estimating shifts, constructing the representation, allocating arrays, serialization and padding. Decoding is separate. Input generation, correctness checks and scoring are excluded. These are Python/NumPy prototype times for a whole clip. They include interpreter and library overhead.

| Case, 512 B | Used bytes | Encode μs | Decode μs |
| --- | ---: | ---: | ---: |
| Crossing, complete, runs | 512 | 1479.2 | 115.1 |
| Slats, gaps, shifted SVD | 392 | 2907.1 | 312.4 |
| Slats, gaps, refit | 144 | 1656.1 | 196.9 |
| Arrivals, gaps, ordinary codebook | 512 | 865.2 | 87.1 |

The primary refit encoder ranged from 1519.7 to 1692.4 μs on the slats with gaps. An output this small gives no guarantee of low runtime, working memory or bandwidth. No GPU timing or cache counters were collected.

**Next test.** Restrict each method to past observations. Estimate confidence on withheld known positions, switch away from a translated template when objects appear, and measure false visibility and worst-frame error separately. Include the cost of detecting a bad fit, signaling the selected method and falling back.
