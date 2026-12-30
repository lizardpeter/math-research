# Sharing a rectangular light across pixels

A tile may contain sharp normal-map detail even when the incident diffuse light varies smoothly. This study shares the vector irradiance of one uniform, planar emitter and evaluates the receiver normal separately at every pixel.

## Conditions

Use a one-sided rectangle of area $A$, unit radiance and unit inward direction $m$ pointing **toward** the emitter from its lit side. The receiver stays on that side. With $r=q-p$ from receiver $p$ to light point $q$, define

$$
E(p)=\int_A \frac{r(m\cdot r)}{\|r\|^4}\,dA.
$$

The diffuse irradiance is $n\cdot E(p)$ when the entire rectangle lies above the local horizon of the unit shading normal $n$. Testing its four corners suffices at a pixel because the dot product is affine on the rectangle. A horizon crossing requires clipping or the reference path. The test below assumes no external occlusion, range window, or glossy lobe.

## A bound that survives detailed normals

Let $p_0$ be the tile center, $\rho$ an upper bound on the receiver displacement and $d>0$ a lower bound on every light-to-receiver distance along every segment from $p_0$ to a sample. Work in world units.

| Reconstruction | Upper bound on absolute vector error |
| --- | --- |
| Center value $E(p_0)$ | $2A\rho/d^3$ |
| Center and spatial Jacobian $E(p_0)+J_E(p_0)(p-p_0)$ | $3A\rho^2/d^4$ |

**Derivation.** Set $u=r/\|r\|^2$. In the plane of $r$ and any unit direction $v$, inversion along the line $r+tv$ is the reciprocal of the complex conjugate. Its first two derivatives have norms $1/\|r\|^2$ and $2/\|r\|^3$ at $t=0$. The collinear case follows directly. The integrand is $u(m\cdot u)$. The product rule bounds its first directional derivative by $2/d^3$ and its second by $6/d^4$. Integrate over the emitter and apply Taylor's theorem along each displacement. The second-order remainder contributes the factor $1/2$.

A unit normal cannot amplify a vector error under a dot product. There is no restriction on how much normals differ across pixels beyond the per-pixel horizon test. For colored emitters multiply each bound by that channel's radiance. Sum absolute contributions across lights before comparing with a shared tolerance. A bound on irradiance alone does not cover later nonlinear operations.

## A possible scheduler

1. Start at 4×4 and bound the world-space footprint using the current geometry. Check surface identity and the horizon. Treat discontinuities separately.
2. If the first-order bound fits the allocated budget, compute the vector and its Jacobian at the center. Evaluate a linear model at each actual position and use its own normal.
3. Otherwise split into 2×2 regions. Evaluate remaining uncertain pixels directly, with horizon clipping.
4. Keep visibility, gloss and textures at their reference rates until they have independent error arguments.

One center value alone provides no slope. Either compute the Jacobian analytically, as in this test, or obtain enough other samples to recover it. On hardware, include derivative evaluation, synchronization, divergence, storage, and reconstruction in the cost. Outward rounding or extra error terms are necessary for a rigorous floating-point implementation.

## Verification

Run `python field_check.py` with NumPy. [The program](field_check.py) differentiates the analytic polygon edge sum and independently integrates the area formula with 88-point Gauss–Legendre quadrature on each axis. It checks the clipped projection separately. Among 256 cases, 73 cross the receiver horizon. The largest component discrepancy across all three checks was below 5e−14. For the uncut field the largest ratio of measured Taylor error to its bound was about 0.523. [Recorded output](results/numeric.txt)

These checks exercise the formulas. A production renderer needs comparisons under motion, occlusion, exposure, and actual GPU timing. The [polygon-edge approximation](../../approximation/polygon-edge/) is a separate experiment.

Related work includes [analytical multirate shading bounds](https://graphics.cs.yale.edu/sites/default/files/multirate_shading_with_piecewise_interpolatory_approximation_0.pdf), [polygonal light gradients](https://cseweb.ucsd.edu/~liw086/diff-sh-s20/diff-sh.pdf), and [Hessian-based irradiance caching](https://cs.dartmouth.edu/~wjarosz/publications/schwarzhaupt12practical.html).
