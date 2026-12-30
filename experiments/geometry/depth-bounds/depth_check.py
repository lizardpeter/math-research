"""Compare conservative tile tests with every discrete depth comparison.

All inputs and intermediate values use small integers in signed int64.
Depth grows away from the light. Equality counts as lit.
"""
import numpy as np


SIDE, COUNT = 8, 4096
LAST = SIDE - 1
Y, X = np.indices((SIDE, SIDE), dtype=np.int64)


def interval(data):
    return data.min(axis=(-2, -1)), data.max(axis=(-2, -1))


def corners(data):
    return interval(data[:, ::LAST, ::LAST])


def classify(bounds):
    low, high = bounds
    # +1 for all lit, -1 for all shadowed, 0 for unknown.
    return (low >= 0).astype(int) - (high < 0).astype(int)


def compare(stored, receiver):
    # The receiver is affine on this grid. Every extremum is at a corner.
    sm, sx = interval(stored)
    rm, rx = corners(receiver)
    raw = (sm - rx, sx - rm)
    # Predict stored depth with an affine plane through three corners.
    # Work in units of 1/LAST to avoid rounding the slope.
    origin = stored[:, :1, :1]
    dx = stored[:, :1, -1:] - origin
    dy = stored[:, -1:, :1] - origin
    predictor = LAST * origin + X * dx + Y * dy
    em, ex = interval(LAST * stored - predictor)
    am, ax = corners(predictor - LAST * receiver)
    plane = (am + em, ax + ex)
    joint = (np.maximum(LAST * raw[0], plane[0]), np.minimum(LAST * raw[1], plane[1]))
    exact = interval(stored - receiver)
    truth = classify(exact)
    results = []
    for bounds, scale in [(raw, 1), (plane, LAST), (joint, LAST)]:
        assert np.all(bounds[0] <= scale * exact[0])
        assert np.all(bounds[1] >= scale * exact[1])
        decision = classify(bounds)
        assert np.all((decision == 0) | (decision == truth))
        results.append(np.count_nonzero(decision))
    return [np.count_nonzero(truth), *results]


def run():
    rng = np.random.Generator(np.random.PCG64(1729))

    def sample(limit, per_pixel=False):
        length = SIDE if per_pixel else 1
        return rng.integers(-limit, limit+1, (COUNT, length, length), dtype=np.int64)

    flat = np.broadcast_to(32768 + sample(512), (COUNT, SIDE, SIDE))
    ramp = flat + X * sample(12) + Y * sample(12)
    offset = sample(32)
    noise = sample(2, True)
    # A discontinuity of random position and sign within each footprint.
    jump = np.where(X >= rng.integers(1, SIDE, (COUNT, 1, 1)), sample(80), 0)
    fixtures = {
        "Flat": (flat + offset + noise, flat),
        "Parallel ramps": (ramp + offset + noise, ramp),
        "Unrelated slopes": (flat + X*sample(12) + Y*sample(12) + offset + noise, ramp),
        "Step occluder": (ramp + jump + offset + noise, ramp),
        "Rough depth": (ramp + offset + sample(22, True), ramp),
        "Equal depths": (ramp, ramp),
    }
    print(f"{COUNT} footprints per case, {SIDE} x {SIDE} comparisons per footprint")
    print("Case                  Uniform    Min/max      Plane       Both")
    for name, (stored, receiver) in fixtures.items():
        counts = compare(stored, receiver)
        print(f"{name:<20}" + "".join(f"{v:>11}" for v in counts))
    print(f"Checked {len(fixtures)*COUNT} tiles, zero incorrect classifications.")


if __name__ == "__main__":
    run()
