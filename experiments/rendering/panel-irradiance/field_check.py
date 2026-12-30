"""Cross-check a uniform rectangular light's spatial derivatives and tile bounds.

Requires NumPy. Geometry is measured in metres. The receiver is the z=0 plane
and the emitter of unit radiance is parallel to it, facing down.
"""
from itertools import product
from math import atan2, hypot, sqrt

import numpy as np


HALF_W, HALF_H = 0.6, 0.2
AREA = 4 * HALF_W * HALF_H
SPACING = 0.0125
NODES, WEIGHTS = np.polynomial.legendre.leggauss(88)


def corners(u, v, height):
    return np.array([[u + i * HALF_W, v + j * HALF_H, height]
                     for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def edge_sum(points, derivatives=False):
    """Return the vector field and its derivatives as the receiver moves in x,y."""
    e = np.zeros(3)
    jac = np.zeros((3, 2))
    for i, b in enumerate(points):
        a = points[i-1]
        c = np.cross(a, b)
        s, g = np.linalg.norm(c), a @ b
        if s < 1e-18:
            continue
        k = 0.5 * atan2(s, g) / s
        e += c * k
        if derivatives:
            for j, axis in enumerate(np.eye(3)[:2]):
                dc = np.cross(axis, a - b)
                ds, dg = (c @ dc) / s, -(a[j] + b[j])
                dk = (0.5 * (g * ds - s * dg) / (s*s + g*g) - k * ds) / s
                jac[:, j] += dc * k + c * dk
    return e, jac


def projected(points, n):
    """Clip against the receiver horizon before evaluating the edge sum."""
    polygon = []
    for i, b in enumerate(points):
        a = points[i - 1]
        h0, h1 = a @ n, b @ n
        if h0 > 0:
            polygon.append(a)
        if (h0 > 0) != (h1 > 0):
            polygon.append(a + (b - a) * (h0 / (h0 - h1)))
    return edge_sum(polygon)[0] @ n


def quad(left, right):
    return (0.5 * ((right-left)*NODES + right+left), 0.5 * (right-left)*WEIGHTS)


def integrate(u, v, h, a, b):
    """Independent Gauss-Legendre integration of the area integrand."""
    left, right, low, high = u-HALF_W, u+HALF_W, v-HALF_H, v+HALF_H
    x, wx = quad(left, right)
    y, wy = quad(low, high)
    x, y = np.meshgrid(x, y)
    d = x*x + y*y + h*h
    f = (h * np.outer(wy, wx) / d**2)[..., None]
    r = np.stack([x, y, 0*x+h], axis=-1)
    field = np.sum(r*f, axis=(0, 1))
    jac = np.array([np.sum(f*(4*(c/d)[..., None]*r-e), axis=(0, 1))
                    for e, c in zip(np.eye(3), [x, y])]).T
    # Split the x integral at the two possible changes in the clipped y range.
    cuts = [left, right]
    if a:
        cuts += [t for t in [-(h+b*low)/a, -(h+b*high)/a] if left < t < right]
    cuts.sort()
    out = 0.0
    for x0, x1 in zip(cuts, cuts[1:]):
        xx, ww = quad(x0, x1)
        xx, ww = xx[:, None], ww[:, None]
        if b:
            limit = np.clip(-(h+a*xx)/b, low, high)
            yy, hh = quad(limit, high) if b > 0 else quad(low, limit)
        elif h+a*(x0+x1)/2 > 0:
            yy, hh = quad(low, high)
        else:
            continue
        out += np.sum(ww*hh*h*(a*xx+b*yy+h)/(xx*xx+yy*yy+h*h)**2)/hypot(a, b, 1)
    return field, jac, out


def sample_cases():
    # Deterministic inputs shared with the independent implementation.
    state = 12345678

    def rand():
        nonlocal state
        state = (1664525*state+1013904223) % (2**32)
        return state / 2**32

    for _ in range(168):
        yield 9*(rand()-.5), 4*(rand()-.5), .2+2*rand(), 2*rand()-1, 2*rand()-1
    for _ in range(88):
        yield .85*(rand()-.5), .9*(rand()-.5), .2+.4*rand(), 4*rand()-2, 4*rand()-2


def main():
    errors = []
    peak = np.zeros(2)
    clipped = 0
    for u, v, h, a, b in sample_cases():
        n = np.array([a, b, 1]) / hypot(a, b, 1)
        poly = corners(u, v, h)
        clipped += int(min(poly @ n) < 0 < max(poly @ n))
        e, jac = edge_sum(poly, True)
        ei, ji, pi = integrate(u, v, h, a, b)
        errors.append([np.max(abs(e-ei)), np.max(abs(jac-ji)), abs(projected(poly, n)-pi)])
        for block in [2, 4]:
            r = (block-1)*SPACING/2
            d = hypot(h, max(0, abs(u)-HALF_W-r), max(0, abs(v)-HALF_H-r))
            rho = sqrt(2)*r
            limits = np.array([2*AREA*rho/d**3, 3*AREA*rho*rho/d**4])
            for offset in product(np.linspace(-r, r, block), repeat=2):
                actual = edge_sum(corners(u-offset[0], v-offset[1], h))[0]
                delta = actual-e
                measured = [np.linalg.norm(delta), np.linalg.norm(delta-jac @ offset)]
                peak = np.maximum(peak, measured/limits)
    print(f"{len(errors)} rectangles, {clipped} crossing the horizon")
    print("Peak errors vs quadrature, vector / Jacobian / clipped projection", np.max(errors, axis=0))
    print("Largest error divided by bound, center / first order", peak)
    assert np.max(errors) < 1e-10
    assert np.max(peak) <= 1.0


if __name__ == "__main__":
    main()
