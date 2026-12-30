# math-research

Reproducible experiments in mathematical optimization. Each study starts with a problem and a conventional method, then tests what another representation, algorithm, or implementation changes. Counterexamples and regressions belong alongside improvements.

## Experiments

| Problem | Methods | What the test establishes |
| --- | --- | --- |
| [Evaluating a polygon edge](experiments/approximation/polygon-edge/) | Rational fit, discrete Remez exchange, FP32 coefficient search | On the restricted interval [0.875, 1], a cubic reduces peak scalar error by about 13.7×. Its compiled intermediate code has no division. |
| [Sharing light across pixels](experiments/rendering/panel-irradiance/) | Spatial derivatives, Taylor bounds, numerical quadrature | A conservative bound selects where a rectangular light's diffuse field can be shared. The normal can change at every pixel. |
| [Timing shared panel lighting on a GPU](experiments/rendering/panel-grid-gpu/) | Vulkan timestamps, bilinear reconstruction, specialized arithmetic | At 1440p on a GTX 970, eight distant panels took 2.05 ms with direct shading and 0.45 ms using a 4×4 grid and cubic. A single panel favored direct shading. |
| [Compressing a moving edge](experiments/linear-algebra/moving-shadow/) | Truncated SVD, Haar wavelets, coordinate alignment | One moving step needs rank 243 of 256 for 1% relative Frobenius error. A change of coordinates represents it exactly. |
| [Skipping depth comparisons](experiments/geometry/depth-bounds/) | Min/max intervals, plane prediction, residual bounds | Plane prediction finds many more uniform sloped tiles. Simple min/max wins on flat tiles. |

All studies use synthetic inputs. The panel grid study includes measured GPU times for an isolated compute workload. Full application performance remains an open question.

## Reproduce the studies

Use Python 3.12, NumPy and Rust. The recorded environment used NumPy 2.3.5 and rustc 1.100.1 on Windows x64. The Rust search has no crate dependencies. No private datasets or game assets are required.

```sh
python -m pip install numpy==2.3.5
python verify.py
```

For the optional shader checks, put `slangc`, `spirv-val`, `spirv-dis` and `dxc` on PATH or supply their directory.

```sh
python verify.py --shaders
python verify.py --shaders --bin /path/to/sdk/bin
```

The runner checks numerical assertions and reports the results. It leaves the recorded observations untouched. The individual experiment pages also explain how to run just one study. The [GPU benchmark](experiments/rendering/panel-grid-gpu/) has a separate, opt-in runner. Its recorded results can be summarized on any machine using Python alone.

## Adding a problem

Keep each question under `experiments/<area>/<problem>/`. Use the [study template](STUDY.md) and add a row to this index. A useful study makes it possible to reproduce a comparison, identify where the candidate fails, and decide which measurement would change the conclusion.

[Open questions](QUESTIONS.md) collects ideas for further research in rendering, simulation, numerical methods, and scheduling.
