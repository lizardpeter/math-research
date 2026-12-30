"""Equal-byte coding of binary masks with unknown shifts. This is an offline test."""
import argparse
import csv
from itertools import product
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

T = N = 128
BUDGETS = (512, 1024)
SCENES = "cross convoy arrivals churn".split()
METHODS = "blocks runs haar svd shiftedSVD book shiftedBook refit".split()
CHECK = False
X = np.arange(N)
HERE = Path(__file__).resolve().parent


def scene(name):
    t = np.arange(T)[:, None]
    a, b = 9 + 109*t//127, 116 - 108*t//127
    cross = (abs(X-a) <= 6) | (abs(X-b) <= 8)
    if name == "cross":
        return cross
    if name == "convoy":
        # A rigid group of nine thin slats with nonlinear motion, kept in frame.
        z = X - (30 + np.rint(27*np.sin(t*.079) + 2*np.cos(t*.21)).astype(int))
        return (z >= 0) & (z < 70) & (z % 8 < 3)
    if name == "arrivals":
        extra = (t >= 33) & (t < 84) & (X >= 13) & (X < 111) & (X % 13 < 4)
        blink = (t >= 77) & (t < 110) & (X >= 61) & (X < 107)
        return cross | extra | blink
    if name != "churn":
        raise ValueError(name)
    return cross ^ (np.random.default_rng(1041).random((T, N)) < .18)


def observe(truth, gaps, seed=6181):
    known = np.ones_like(truth)
    if gaps:
        known = np.random.default_rng(seed).random(truth.shape) >= .25
        known[30:38, 5:104] = False
        known[62:66] = False
        known[105:112, 50:112] = False
    return np.where(known, truth, -1).astype(np.int8), known


def fill(obs):
    # Nearest observed time at the same column. Ties go to the earlier sample.
    t = np.arange(T)[:, None]
    left = np.maximum.accumulate(np.where(obs >= 0, t, -T*2), axis=0)
    right = np.minimum.accumulate(np.where(obs >= 0, t, T*3)[::-1], axis=0)[::-1]
    src = np.where(t-left <= right-t, left, right)
    if np.any((src < 0) | (src >= T)):
        raise ValueError("unobserved column")
    return obs[src, X].astype(bool)


def haar_axis(a, inverse=False):
    a = a.copy()
    for i in (range(1, 8) if inverse else range(7, 0, -1)):
        x = a[:, :1 << i]
        if inverse:
            low, high = np.split(x.copy(), 2, axis=1)
            x[:, ::2], x[:, 1::2] = (low+high)/np.sqrt(2), (low-high)/np.sqrt(2)
        else:
            l, r = x[:, ::2], x[:, 1::2]
            x[:] = np.hstack([l+r, l-r])/np.sqrt(2)
    return a


def wavelet(a, inverse=False):
    return haar_axis(haar_axis(a, inverse).T, inverse).T


def registration(a, count, align):
    """Greedy binary templates. Also computes the offsets using the image data."""
    p = a.astype(float)
    weights = p.sum(axis=1)
    spectrum = np.fft.rfft(p) if align else None
    closest = np.full(T, N+1)
    choices = np.zeros(T, np.uint8)
    shifts = np.zeros(T, np.uint8)
    templates = []
    for i in range(count):
        j = int(np.argmax(closest))
        templates.append(a[j])
        if align:
            scores = np.fft.irfft(spectrum*spectrum[j].conj(), n=N).round().astype(int)
            shift = scores.argmax(axis=1)
            match = scores[np.arange(T), shift]
        else:
            match = p @ p[j]
        costs = (weights + weights[j] - 2*match).astype(int)
        take = costs < closest
        choices[take] = i
        if align:
            shifts[take] = shift[take]
        closest[take] = costs[take]
        if closest.max() == 0:
            break
    bank = np.array(templates)
    if CHECK:
        decoded = bank[choices[:, None], (X-shifts[:, None].astype(int)) % N]
        np.testing.assert_array_equal((a != decoded).sum(axis=1), closest)
    return bank, choices, shifts


def refit(obs, initial, budget):
    """Choose the shift against actual observations and re-estimate the binary profile."""
    known = obs >= 0
    support = known.sum(axis=1)
    profile = initial[support.argmax()].copy()
    # Known zeros penalize a predicted one. Known ones reward it. Unknowns do neither.
    weights = np.where(known, 2*obs-1, 0)
    spectrum = np.fft.rfft(weights)
    rows = np.arange(T)[:, None]
    for _ in range(4):
        score = np.fft.irfft(spectrum * np.fft.rfft(profile).conj(), n=N).round()
        if CHECK:
            shifted = profile[(X-X[:, None]) % N].astype(int)
            np.testing.assert_array_equal(score, weights.astype(int) @ shifted.T)
        shifts = score.argmax(axis=1)
        # Only complete frame gaps need temporal interpolation. The unwrap
        # assumes under half a row of motion between supported estimates.
        valid = support > 0
        path = np.unwrap(shifts[valid].astype(float), period=N)
        shifts = np.rint(np.interp(np.arange(T), np.flatnonzero(valid), path)).astype(int) % N
        votes = weights[rows, (X+shifts[:, None]) % N].sum(axis=0)
        improved = np.where(votes == 0, profile, votes > 0)
        if np.array_equal(improved, profile):
            break
        profile = improved
    approximate = profile[(X-shifts[:, None]) % N]
    # Correct observed errors in raster order. A zero code is unused padding.
    head = shifts.astype("u1").tobytes() + np.packbits(profile).tobytes()
    ids = np.flatnonzero(known & (approximate != obs))[:(budget-len(head))//2]
    return head + (ids+1).astype("<u2").tobytes()


def encode(obs, method, budget):
    a = fill(obs)
    if method == "refit":
        return refit(obs, a, budget)
    if method == "blocks":
        k = T*N//(budget*8)
        cells = a.reshape(T, -1, k).sum(axis=2) > k//2
        return np.packbits(cells).tobytes()
    if method == "runs":
        n = budget//(2*T)
        out = np.zeros((T, n, 2), np.uint8)
        edges = np.diff(a.astype(np.int8), axis=1, prepend=0, append=0)
        for i, e in enumerate(edges):
            spans = np.flatnonzero(e).reshape(-1, 2)
            ids = np.argsort(spans[:, 0]-spans[:, 1], kind="stable")[:n]
            out[i, :len(ids)] = spans[ids]
        return out.tobytes()
    if method == "haar":
        q = wavelet(a.astype(float)).ravel()
        ids = np.argsort(-abs(q), kind="stable")[:budget//4]
        return ids.astype("<u2").tobytes() + q[ids].astype("<f2").tobytes()
    if method in ("book", "shiftedBook"):
        align = method == "shiftedBook"
        n = (budget-T*(1+int(align)))//(N//8)
        bank, ids, shifts = registration(a, n, align)
        return ids.tobytes() + (shifts.tobytes() if align else b"") + np.packbits(bank).tobytes()
    if method not in ("svd", "shiftedSVD"):
        raise ValueError(method)
    data = b""
    if method == "shiftedSVD":
        _, _, shifts = registration(a, 1, True)
        a = a[np.arange(T)[:, None], (X+shifts[:, None]) % N]
        data = shifts.tobytes()
    rank = (budget-len(data))//(T+N+8)
    u, s, vh = np.linalg.svd(a.astype(float), full_matrices=False)
    for f in (u[:, :rank].T * s[:rank, None], vh[:rank]):
        scale = np.maximum(1e-12, abs(f).max(axis=1)/127)
        data += scale.astype("<f4").tobytes() + np.rint(f/scale[:, None]).astype("i1").tobytes()
    return data


def decode(data, method, budget):
    def read(dtype, n, start=0):
        return np.frombuffer(data, dtype=dtype, count=n, offset=start)
    if len(data) != budget:
        raise ValueError("payload size")
    if method == "refit":
        shifts = read("u1", T).astype(int)
        profile = np.unpackbits(read("u1", N//8, T)).astype(bool)
        output = profile[(X-shifts[:, None]) % N]
        pos = T+N//8
        ids = read("<u2", (budget-pos)//2, pos)
        output.ravel()[ids[ids > 0]-1] ^= True
        return output
    if method == "blocks":
        bits = np.unpackbits(read("u1", budget))
        return np.repeat(bits, T*N//bits.size).reshape(T, N).astype(bool)
    if method == "runs":
        spans = read("u1", budget).reshape(T, -1, 2, 1)
        return ((X >= spans[:, :, 0]) & (X < spans[:, :, 1])).any(axis=1)
    if method == "haar":
        q = np.zeros(T*N)
        q[read("<u2", budget//4)] = read("<f2", budget//4, budget//2)
        return wavelet(q.reshape(T, N), True) >= .5
    if method in ("book", "shiftedBook"):
        ids = read("u1", T)
        align = method == "shiftedBook"
        shift = read("u1", T, T)[:, None].astype(int) if align else 0
        h = T*(1+int(align))
        bank = np.unpackbits(read("u1", budget-h, h)).reshape(-1, N)
        return bank[ids[:, None], (X-shift) % N].astype(bool)
    pos = 0
    shift = 0
    if method == "shiftedSVD":
        shift = read("u1", T)[:, None].astype(int)
        pos = T
    rank = (budget-pos)//(T+N+8)
    f = []
    for k in (T, N):
        scale = read("<f4", rank, pos).astype(float)
        pos += 4*rank
        f.append(read("i1", rank*k, pos).reshape(rank, k) * scale[:, None])
        pos += rank*k
    y = f[0].T @ f[1]
    return y[np.arange(T)[:, None], (X-shift) % N] >= .5


def metrics(out, truth, known):
    bad = truth != out
    return (int(bad.sum()), int(bad[~known].sum()), int(bad[known].sum()),
            int(bad.sum(axis=1).max()), int(((truth[1:] ^ truth[:-1]) != (out[1:] ^ out[:-1])).sum()))


KEY = ["scene", "gaps", "bytes", "method"]
SCORES = ["used", "missing", "wrong", "wrong_missing", "wrong_observed", "peak_row", "wrong_changes"]
TIMES = [part+str(i) for part in ("encode_us_", "decode_us_") for i in range(1, 8)]
CASES = list(product(SCENES, (0, 1), BUDGETS, METHODS))


def run(path):
    global CHECK
    rng = np.random.default_rng(64)
    q = rng.random((T, N))
    np.testing.assert_allclose(wavelet(wavelet(q), True), q, atol=1e-12)
    scores, times = {}, {k: ([], []) for k in CASES}
    for round_id in range(-1, 7):
        CHECK = round_id == -1
        for ix in rng.permutation(len(CASES)):
            k = CASES[ix]
            name, gaps, budget, method = k
            truth = scene(name)
            obs, known = observe(truth, gaps)
            start = perf_counter_ns()
            packed = encode(obs, method, budget)
            used = len(packed)
            code = packed.ljust(budget, b"\0")
            split = perf_counter_ns()
            out = decode(code, method, budget)
            end = perf_counter_ns()
            if used > budget or out.dtype != bool or out.shape != truth.shape:
                raise ValueError("invalid encoding")
            if not gaps and name == "cross" and method == "runs":
                np.testing.assert_array_equal(out, truth)
            if not gaps and name == "convoy" and method in ("refit", "shiftedBook"):
                np.testing.assert_array_equal(out, truth)
            values = (used, int((~known).sum()), *metrics(out, truth, known))
            if scores.setdefault(k, values) != values:
                raise ValueError("inconsistent reconstruction")
            if round_id >= 0:
                times[k][0].append((split-start)/1e3)
                times[k][1].append((end-split)/1e3)
    with path.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(KEY+SCORES+TIMES)
        for k in CASES:
            w.writerow([*k, *scores[k], *times[k][0], *times[k][1]])


CHECK_SEEDS = list(range(8327, 8343))


def extra(path):
    # New random holes. Keep the same long, structured gaps for every run.
    with path.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["scene", "seed", "method", *SCORES, "wrong_blank_frames"])
        for name, seed in product(SCENES, CHECK_SEEDS):
            truth = scene(name)
            obs, known = observe(truth, True, seed=seed)
            for method in METHODS + ["filled"]:
                if method == "filled":
                    data = np.packbits(fill(obs)).tobytes()
                    out = np.unpackbits(np.frombuffer(data, dtype="u1")).reshape(T, N).astype(bool)
                else:
                    data = encode(obs, method, 512)
                    out = decode(data.ljust(512, b"\0"), method, 512)
                blank = ~known.any(axis=1)
                w.writerow([name, seed, method, len(data), int((~known).sum()),
                            *metrics(out, truth, known), int((truth[blank] != out[blank]).sum())])


def holdout(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    keys = {(r["scene"], int(r["seed"]), r["method"]) for r in rows}
    if len(rows) != len(keys) or keys != set(product(SCENES, CHECK_SEEDS, METHODS+["filled"])):
        raise ValueError("incomplete held-out data")
    print("Extra masks, 512 B or 2048 B filled, hidden median [min, max], blank-frame mistakes median, total median %")
    for s, m in product(SCENES, METHODS+["filled"]):
        data = [r for r in rows if r["scene"] == s and r["method"] == m]
        pct = [100*int(r["wrong_missing"])/int(r["missing"]) for r in data]
        total = [100*int(r["wrong"])/(T*N) for r in data]
        print(s, m, f"{median(pct):.3f} [{min(pct):.3f}, {max(pct):.3f}]",
              median(int(r["wrong_blank_frames"]) for r in data), f"{median(total):.3f}")


def report(path):
    seen = set()
    print("scene gaps bytes method used wrong% hidden% peak-row change-mismatches encode-us decode-us")
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            k = (r["scene"], int(r["gaps"]), int(r["bytes"]), r["method"])
            used, hidden, wrong, miss, known, peak, change = (int(r[x]) for x in SCORES)
            times = [float(r[x]) for x in TIMES]
            if (k in seen or used > k[2] or wrong != miss+known or not 0 <= miss <= hidden or
                    not 0 <= known <= T*N-hidden or min(times) <= 0):
                raise ValueError(k)
            seen.add(k)
            print(*k, used, f"{100*wrong/(T*N):.3f}",
                  f"{100*miss/hidden:.3f}" if hidden else "-", peak, change,
                  round(median(times[:7]), 1), round(median(times[7:]), 1))
    if seen != set(CASES):
        raise ValueError("incomplete study")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, metavar="NEW_CSV")
    p.add_argument("--read", type=Path, default=HERE / "results.csv")
    args = p.parse_args()
    if args.run:
        run(args.run)
        extra(args.run.with_suffix(".extra.csv"))
    path = args.run or args.read
    report(path)
    holdout(path.with_suffix(".extra.csv"))
