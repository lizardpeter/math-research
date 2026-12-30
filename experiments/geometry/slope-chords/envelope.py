"""Check the two-plane argument using exact rational arithmetic and an independent spatial construction."""
from fractions import Fraction
from itertools import product
from math import ceil, floor
from random import Random

TAPS = list(product(range(8), repeat=2))
CORNERS = ((0, 0), (7, 0), (7, 7), (0, 7))


def value(plane, p):
    return plane[0]+plane[1]*p[0]+plane[2]*p[1]


def vertices(a, b):
    # Split the square where two affine envelopes exchange order.
    yield from CORNERS
    for p, q in zip(CORNERS, CORNERS[1:]+CORNERS[:1]):
        first, second = (value(a, t)-value(b, t) for t in (p, q))
        if first*second < 0:
            s = Fraction(first, first-second)
            yield tuple(x+s*(y-x) for x, y in zip(p, q))


def spatial(a, b, lower):
    if lower:
        return min(max(value(a, p), value(b, p)) for p in vertices(a, b))
    return max(min(value(a, p), value(b, p)) for p in vertices(a, b))


def weighting(a, b, lower):
    candidates = {Fraction(0), Fraction(1)}
    for x, y in zip(a[1:], b[1:]):
        if x*y < 0:
            candidates.add(Fraction(x, x-y))
    results = []
    for t in candidates:
        plane = tuple((1-t)*x+t*y for x, y in zip(a, b))
        results.append((min if lower else max)(value(plane, p) for p in CORNERS))
    return (max if lower else min)(results)


def verify(d, s, t):
    # Absorb the receiver plane into d, so the target slope is zero.
    def limits(u):
        residuals = [z-u[0]*x-u[1]*y for z, (x, y) in zip(d, TAPS, strict=True)]
        return (min(residuals), *u), (max(residuals), *u)

    a, b = limits(s), limits(t)
    low, high = [weighting(x, y, k == 0) for k, (x, y) in enumerate(zip(a, b))]
    if (low != spatial(a[0], b[0], True) or high != spatial(a[1], b[1], False)
            or ceil(low) > min(d) or floor(high) < max(d)):
        raise ValueError((low, high, min(d), max(d)))
    return low, high


def main():
    special = [max(-x, 2*x-7) for x, y in TAPS]
    lo, hi = verify(special, (-1, 0), (2, 0))
    if lo != Fraction(-7, 3) or ceil(lo) != -2:
        raise ValueError("lattice example")
    rng = Random(390471)
    n = 0
    for s, t in product(product((-2, 0, 3), repeat=2), repeat=2):
        for kind in range(4):
            for _ in range(6):
                a, b = rng.randrange(-20, 21), rng.randrange(-20, 21)
                data = []
                for x, y in TAPS:
                    first, second = a+x*s[0]+y*s[1], b+x*t[0]+y*t[1]
                    if kind == 0:
                        data.append(max(first, second))
                    elif kind == 1:
                        data.append(min(first, second))
                    elif kind == 2:
                        data.append(first+rng.randrange(-2, 3))
                    else:
                        data.append(rng.randrange(-100, 101))
                verify(data, s, t)
                n += 1
    print("Validated", n, "two-slope bounds by exact spatial intersection and rational weights.")
    print("Fractional lower envelope", lo, "integer threshold", ceil(lo))


if __name__ == "__main__":
    main()
