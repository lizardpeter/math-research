"""Recompute the two minimax seeds and check the generated shader constants."""
import argparse
from pathlib import Path
import numpy as np

UPPER = .081
CUBIC = [.15915494, .053053882, .021132188, .010194059]


def exact(z):
    denom = np.sqrt(z*(2-z))
    return np.divide(np.arcsin(np.sqrt(z*.5)), np.pi*denom,
                     out=np.full_like(z, 1/(2*np.pi)), where=z != 0)


def exchange(degree):
    x = np.linspace(0, 1, 65537)
    y = exact(UPPER*x)
    order = np.arange(degree+2)
    support = np.rint(32768*(1-np.cos(np.pi*order/(degree+1)))).astype(int)
    for _ in range(24):
        a = np.column_stack([x[support]**j for j in range(degree+1)] + [(-1.)**order])
        c = np.linalg.solve(a, y[support])[:-1]
        error = y-np.polynomial.polynomial.polyval(x, c)
        # Each interval between consecutive roots of the error contributes
        # one maximum of its absolute value for these smooth low degrees.
        zeros = np.where(np.signbit(error[1:]) != np.signbit(error[:-1]))[0]+1
        groups = np.split(np.arange(len(x)), zeros)
        if len(groups) != len(order):
            raise ValueError("unexpected alternation count")
        new = np.array([g[np.argmax(abs(error[g]))] for g in groups])
        if np.array_equal(new, support):
            return np.float32(c/UPPER**np.arange(degree+1))
        support = new
    raise ValueError("exchange failed to converge")


def shader():
    values = dict(C=np.array(CUBIC, dtype=np.float32), Q=exchange(2), L=exchange(1))
    return "".join(f"static const float {letter}{j}={float(v):.9g}f;\n"
                   for letter, c in values.items() for j, v in enumerate(c))


def verify():
    expected = (Path(__file__).parent/"fit.slang").read_text().splitlines()
    if shader().splitlines() != expected:
        raise ValueError("coefficient file differs from the exchange result")
    z = np.linspace(0, UPPER, 524289)
    for name, c in (("linear", exchange(1)), ("quadratic", exchange(2)), ("cubic", CUBIC)):
        # Use FP32 coefficients and double Horner arithmetic for this scalar census.
        fitted = np.polynomial.polynomial.polyval(z, np.float64(np.float32(c)))
        print(name, "sampled peak scalar error", max(abs(fitted-exact(z))))
    rng = np.random.default_rng(5831)
    dx, dy, dz = rng.uniform([-3.5, -1.625, 2.5], [3.5, 1.625, 4.25], (100000, 3)).T
    d = np.stack([dx, dy, dz], axis=1)
    pts = d[:, None, :]+np.array([[-.5, -.2, 0], [.5, -.2, 0], [.5, .2, 0], [-.5, .2, 0]])
    unit = pts/np.linalg.norm(pts, axis=2, keepdims=True)
    nxt = np.roll(unit, -1, axis=1)
    z = 1-(unit*nxt).sum(axis=2)
    t = (d*d).sum(axis=1)+.29
    mid = np.stack([t-.4*dy, t+dx, t+.4*dy, t-dx], axis=1)
    delta = np.stack([dx, .4*dy, dx, .4*dy], axis=1)
    inv = 1/np.sqrt(mid**2-delta**2)
    other = 1-inv*(mid-np.array([.5, .08, .5, .08]))
    np.testing.assert_allclose(z, other, rtol=0, atol=1e-14)
    assert z.min() > 0 and z.max() <= UPPER
    q = inv*exact(other)
    u, v = .4*(q[:, 3]-q[:, 1]), q[:, 0]-q[:, 2]
    field = np.stack([u*dz, v*dz, .2*q.sum(axis=1)-u*dx-v*dy], axis=1)
    standard = (np.cross(unit, nxt)*exact(z)[..., None]).sum(axis=1)
    np.testing.assert_allclose(field, standard, rtol=0, atol=1e-14)
    print("100000 FP64 checks, max field discrepancy", np.max(abs(field-standard)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--print-shader", action="store_true")
    if p.parse_args().print_shader:
        print(shader(), end="")
    else:
        verify()
