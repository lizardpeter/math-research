"""Replay existing GPU launch timings. Extra transition costs are assumptions."""
import csv
import sys
from itertools import product
from pathlib import Path
from statistics import median, mean

ROOT = Path(__file__).resolve().parents[2] / "rendering/visibility-reuse-gpu/results"
METHODS = ("fused", "repair", "cached")
IDS = range(len(METHODS))


def switches(p):
    return sum(a != b for a, b in zip(p, p[1:]+p[:1]))


def score(t, p, cost):
    return sum(row[m] for row, m in zip(t, p)) + switches(p)*cost


def fixed(t, k, cost):
    return min(([m]*len(t) for m in IDS if not m or k == len(t)),
               key=lambda p: score(t, p, cost))


def greedy(t, k, cost):
    p = [0]*len(t)
    options = []
    for i, row in enumerate(t):
        m = min(IDS, key=row.__getitem__)
        if m:
            options.append((row[m]-row[0], i, m))
    for _, i, m in sorted(options)[:k]:
        p[i] = m
    return p


def peak(t, p, cost):
    return max(t[j][m]+cost*(m != p[j-1]) for j, m in enumerate(p))


def optimal(t, k, cost, limit=None):
    # Keep one minimizing prefix per (first, last, number of approximate phases).
    dp = {(m, m, int(m != 0)): (t[0][m], [m]) for m in IDS if not m or k}
    for row in t[1:]:
        nxt = {}
        for (first, last, used), (value, path) in dp.items():
            for m in IDS:
                new = used + int(m != 0)
                if new > k or (limit is not None and row[m]+cost*(last != m) > limit):
                    continue
                key = first, m, new
                candidate = value + row[m] + cost*(last != m), path+[m]
                if key not in nxt or candidate < nxt[key]:
                    nxt[key] = candidate
        dp = nxt
    choices = [(v+cost*(f != m), p) for (f, m, _), (v, p) in dp.items()
               if limit is None or t[0][f]+cost*(f != m) <= limit]
    return min(choices)[1] if choices else None


def limited(t, k, cost):
    # Permit exactly the largest training fused time as a predicted deadline.
    return optimal(t, k, cost, max(row[0] for row in t))


def check(t):
    short = t[:7]
    paths = [list(p) for p in product(IDS, repeat=len(short))]
    for k, c in product((0, 1, 3, 7), (0, 25000, 250000)):
        target = min(score(short, p, c) for p in paths if sum(x != 0 for x in p) <= k)
        if score(short, optimal(short, k, c), c) != target:
            raise ValueError("exhaustive check failed")
        limit = max(row[0] for row in short)
        target = min(score(short, p, c) for p in paths if sum(x != 0 for x in p) <= k
                     and peak(short, p, c) <= limit)
        if score(short, limited(short, k, c), c) != target:
            raise ValueError("deadline check failed")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def benchmark(scene, rows):
    data = {(int(r["launch"]), int(r["phase"])): r for r in rows if r["scene"] == scene}
    if set(data) != set(product(range(1, 6), range(24))):
        raise ValueError("incomplete timing data")
    # Work in integer nanoseconds.
    times = {i: [[round(1e6*float(data[i, j][m+"_ms"])) for m in METHODS]
                 for j in range(24)] for i in range(1, 6)}
    train = [[median(times[i][j][m] for i in (1, 2, 3)) for m in IDS] for j in range(24)]
    check(train)
    for k, us in product((0, 6, 12, 18, 24), (0, 25, 100, 250, 500, 1000)):
        c = us*1000
        baseline = score(train, fixed(train, k, c), c)
        for solver in (fixed, greedy, optimal, limited):
            p = solver(train, k, c)
            fit = score(train, p, c)
            used = sum(m != 0 for m in p)
            deadline = max(row[0] for row in train)
            if solver == limited and peak(train, p, c) > deadline:
                raise ValueError("deadline exceeded in training")
            if used > k or (solver == optimal and fit > baseline):
                raise ValueError("invalid solution")
            trials = [score(times[i], p, c)/24e6 for i in (4, 5)]
            peaks = [peak(times[i], p, c)/1e6 for i in (4, 5)]
            yield [scene, k, us, solver.__name__, used, switches(p), "".join("FRC"[m] for m in p),
                   *[f"{x:.6f}" for x in (fit/24e6, *trials, mean(trials), max(peaks), deadline/1e6)]]


def main():
    timings = read(ROOT/"timings.csv")
    quality = read(ROOT/"quality.csv")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("scene cap switch_us policy approx changes path fit_ms launch4_ms launch5_ms mean_ms worst_ms train_limit_ms".split())
    for scene in ("cycle", "wipe"):
        q = {r["method"]: float(r["peak_vs_direct"]) for r in quality if r["scene"] == scene}
        if q["fused"] != 0 or max(q[m] for m in METHODS) > 5.1e-6:
            raise ValueError("empirical error allowance changed")
        writer.writerows(benchmark(scene, timings))


if __name__ == "__main__":
    main()
