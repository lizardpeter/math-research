# A family of valid depth bounds from two stored directions

For an 8×8 integer depth tile write $x=(i,j)$ with $0\le i,j\le 7$. Tap $x$ passes if $D(x)\ge a+v\cdot x$. For each stored direction $s_k$, keep the minimum and maximum of $D(x)-s_k\cdot x$ over the 64 actual taps. Denote them by $L_k,H_k$.

## Mix the evidence before taking extrema

For a fixed tap the comparison difference $d=D(x)-a-v\cdot x$ obeys both stored inequalities

$$
L_k-a+(s_k-v)\cdot x \ \le\ d\ \le\ H_k-a+(s_k-v)\cdot x.
$$

They refer to the same unknown $d$. Consequently **any convex combination of the two lower expressions remains a lower bound**. The upper expressions behave the same way. A weighted sum with nonnegative integer weights $u,w$ and $u+w>0$ bounds $(u+w)d$. Define

$$
r=u(s_0-v)+w(s_1-v).
$$

A lower bound over the entire tile is

$$
B=u(L_0-a)+w(L_1-a)+7\min(0,r_x)+7\min(0,r_y).
$$

The upper bound $T$ replaces each $L$ with $H$ and each minimum with a maximum. Test $B\ge0$ for 64 passes or $T<0$ for zero. Equality passes the hardware test modeled here. Otherwise try another weight or enumerate every tap. These tests never estimate an intermediate count.

## Which weights are enough?

Take the normalized weight $t=w/(u+w)$ on the second plane. The normalized lower and upper bounds are piecewise linear functions of $t$. A piece changes slope only where a component of $(1-t)(s_0-v)+t(s_1-v)$ vanishes. Each linear piece takes its extreme at an endpoint, including a flat piece. Thus the best lower bound and best upper bound among *all* constant convex weights occur in at most four trials.

1. Try each stored direction by itself.
2. For each coordinate take $p=s_{0,j}-v_j$ and $q=s_{1,j}-v_j$. When their signs are strictly opposite use $u=|q|$ and $w=|p|$. A zero at a stored endpoint was already tried. If both are zero, this coordinate causes no break.

No division, slope fitting or extra stored coefficients are needed. The best lower and upper bound can use different weights. The midpoint control simply adds the two unscaled expressions. It is especially useful when two unknown slope errors cancel.

There is a second view of this calculation. Over the continuous tile square, the higher of the two lower planes gives a piecewise affine floor. Its minimum occurs at a square corner or where the planes exchange order on a square edge. The lower of the upper planes supplies a ceiling in the same way. [An exact rational check](envelope.py) compares those spatial extrema with the weight search on 1,944 generated tiles, including zero and repeated slopes. It also checks against all 64 discrete taps. The proof of the weight search above only needs piecewise linearity. It makes no optimality claim for additional evidence, nonconstant weights or a tighter integer-grid analysis.

## One extra inference from integer depth

Since $d$ is integer, $(u+w)d \ge B > -(u+w)$ already implies $d\ge0$. This sharpens the lower test. The upper test remains strict. Consider a profile constant in $y$ after removing the tile's base plane,

$$
D(i)=\max(-i,2i-7).
$$

The stored lower expressions at slopes $-1$ and $2$ are the two arms themselves. A weight of one third on the second gives a horizontal floor at $-7/3$. The continuous minimum is below $-2$ but every discrete depth is at least $-2$. At threshold $a=-2$ the scaled bound on $3d$ is $-1$. The conservative integer rule proves all taps pass. The ordinary sign test falls through. Arbitrary floating-point depths or filtered comparisons require a different argument.

## Domain and overflow

The runner restricts depth to 0 through 65,535, slopes to −64 through 64 per component and intercepts to −2,048 through 67,583. Residuals lie within −896 through 66,431. Adding 65,536 fits an 18-bit unsigned field. The biased slope fits the remaining 14 bits. Each compact word stores one residual endpoint and one slope. Encoding and decoding are lossless on this domain.

The magnitude of an endpoint minus an intercept is below 69,000. Each slope difference has magnitude at most 128. For opposite signs the sum of the two weights equals the distance between stored slope components, at most 128. Even the loose bound $128(69{,}000+14\cdot128)$ is below 9.1 million. The arithmetic fits signed 32-bit integers. The shader uses unsigned shifts for packing and signed comparisons after decoding. Its CPU oracle uses signed 64-bit values, evaluates the four spatial corners explicitly and compares results and state against direct enumeration.

[Timings and failures](README.md) · [Shader](slopes.slang) · [Generator and replay](slopes.cpp)
