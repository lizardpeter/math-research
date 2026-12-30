# A cubic for small polygon edges

Can a bounded angular range make a polygonal light cheaper to integrate? For a pair of unit directions, the vector contribution uses their cross product times a scalar function of their dot product $x$.

$$
f(x)=\frac{\arccos x}{2\pi\sqrt{(1-x)(1+x)}},\qquad f(1)=\frac{1}{2\pi}.
$$

The [polygonal light paper](https://eheitzresearch.wordpress.com/415-2/) describes the broader shading problem. The baseline uses the coefficients in the [public LTC quadrilateral example](https://github.com/selfshadow/ltc_code/blob/master/webgl/shaders/ltc/ltc_quad.fs) for the rational approximation on positive inputs. The [general technique of Remez fitting](https://sollya.org/sollya-8.0/help.php?name=remez) motivates the independent search here.

## Domain and geometry

The candidate requires a **computed** $x$ in $[0.875,1]$. For two rays with lengths $a,b$ to endpoints separated by $l$, the cosine rule gives

$$
1-x=\frac{l^2-(a-b)^2}{2ab}\leq\frac{l^2}{2d^2},\qquad d\leq\min(a,b),\quad d>0.
$$

For an untransformed edge, $d\geq2l$ suffices in real arithmetic. This suggests classifying a whole group of receivers once against the longest edge. Allow for rounding of distances, normalization and dot products. Test the actual range or use a proven margin and a defined upper-end policy. Horizon clipping can create new edges. An inverse material transform can change the angle. Both require a new check.

## Search and results

[The Rust program](edge_search.rs) seeds a cubic in $z=1-x$ by discrete Remez exchange. It tests nine neighboring FP32 values per coefficient, including the seed. The 6,561 candidates are scored at 2,049 points using both separate and fused multiply-adds. The smallest sampled peak error wins, with summed squared error breaking ties. This is a local search.

The final check covers all **2,097,153 binary32 inputs** in the closed interval against a binary64 reference. The maximum absolute errors below apply to the scalar alone.

| Evaluation model | Rational | Cubic |
| --- | ---: | ---: |
| Separate multiply and add | 2.55203e−7 | 1.86256e−8 |
| Fused multiply-add where applicable | 2.52097e−7 | 1.85946e−8 |

All six other contraction patterns for the cubic stayed below 1.863e−8. The maximum paired difference from the rational result was 2.534e−7 rounded up. The cubic changes some answers even as it moves closer to the reference. See the [numeric output](results/numeric.txt).

The [four isolated Slang entry points](panel_edge.slang) compare the general function, a positive-only control, the preclassified cubic, and a guarded variant. With Slang 2026.23.1 at `-O3`, SPIR-V and DXIL both showed one subtraction and three multiply-adds for the cubic after the dot product. The guarded module retained both paths. [Compiler output](results/compiler.txt) reports static operations in intermediate representations. The GPU may fuse, reorder or predicate instructions differently.

## Reproduce

From this directory with a Rust compiler installed, run

```sh
rustc --edition 2021 -O edge_search.rs
./edge_search
```

On Windows, run `.\edge_search.exe`. For the compiler check use `python check_shader.py` with the SDK tools on PATH or add `--bin /path/to/sdk/bin`. The recorded run used the Windows Vulkan SDK 1.4.370.0 tool directory and shader model 6.6. The check validates SPIR-V for Vulkan 1.3 and disassembles both targets.

## What could make it lose?

A group may contain too few qualifying edges. A guard can increase register pressure or split a wave. Three dependent multiply-adds compete with a rational expression whose numerator and denominator can overlap. Numerical testing excludes direction normalization, derivative error, the cross product, full shading and device arithmetic.

The decisive comparison is full-pass GPU time with equal inputs and coverage. Count eligible edges, include classification and dispatch costs, examine spills and inspect the worst differing pixels during motion. The [spatial reuse study](../../rendering/panel-irradiance/) uses an analytic integral. Combining the two requires bounding derivative error as well as value error.
