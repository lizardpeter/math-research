"""Causal boundary search on the same 128-bit scanlines with a controlled observation gap."""
import argparse
import csv
from itertools import product
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

import gating as base
from bench import ALL, SHIFTS, np, online

ROOT = Path(__file__).resolve().parent
SCENES = ("cross", "offset", "switch", "convoy")
SEEDS = range(31901, 31909)
GAPS = (0, 4, 12, 28)
METHODS = ("shared", "split", "keep16", "free0", "free4", "free16", "strict16", "exhaustive")
ROUNDS = range(5)
START = 52
LOW, HIGH = 8, 120
SPLITS = range(LOW, HIGH+1)
PREFIX = [(1 << x)-1 for x in range(129)]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inputs(scene, seed, gap):
    # Use the earlier trajectories. Regenerate only the observation masks.
    _, truth = base.inputs(scene, seed)
    rng = np.random.default_rng(seed)
    mask = rng.random((128, 128)) >= .25
    mask[START:START+gap] = False
    rng = np.random.default_rng(seed+5671)
    samples = []
    for actual, row in zip(truth, mask, strict=True):
        seen = online.pack(row)
        order = tuple(1 << int(x) for x in rng.permutation(128))
        require((ALL ^ seen).bit_count() >= 8, "insufficient hidden positions")
        samples.append((actual & seen, seen, order))
    return samples, truth


def candidates(errors, prior):
    # A column affects the relative loss only if not all hypotheses agree.
    union, intersection = 0, ALL
    for bits in errors:
        union |= bits
        intersection &= bits
    changes = (union ^ intersection) & (PREFIX[HIGH] ^ PREFIX[LOW])
    left = LOW
    while changes:
        bit = changes & -changes
        right = bit.bit_length()-1
        yield min(right, max(prior, left))
        left = right+1
        changes ^= bit
    yield min(HIGH, max(prior, left))


def boundary(errors, prior, exhaustive):
    totals = [e.bit_count() for e in errors]
    best = (1000, 0, 0)
    visits = 0
    for x in SPLITS if exhaustive else candidates(errors, prior):
        left = PREFIX[x]
        # The two disjoint populations can choose shifts independently.
        a = [(e & left).bit_count() for e in errors]
        b = [total-loss for total, loss in zip(totals, a)]
        score = min(a)+min(b), abs(x-prior), x
        visits += 1
        if score < best:
            best = score
    return best[2], min(totals)-best[0], totals, visits


def run(method, samples, reveal):
    if method in METHODS[:3]:
        records, uses = base.run(method, samples, reveal)
        return records, uses, 0, []
    retain = {"free0": 0, "free4": 4}.get(method, 16)
    penalty = 2 if method == "strict16" else 1
    prev = va = vb = vg = uses = visits = 0
    cut, last = 64, -1000
    records, route = [], []
    for t, (obs, seen, order) in enumerate(samples):
        moves = [online.shift(prev, dx) for dx in SHIFTS]
        errors = [(move ^ obs) & seen for move in moves]
        x, gain, totals, count = boundary(errors, cut, method == "exhaustive")
        visits += count
        if gain >= penalty:
            cut, last = x, t
        if t-last <= retain:
            left = PREFIX[cut]
            a = [(e & left).bit_count() for e in errors]
            b = [v-c for v, c in zip(totals, a)]
            l, dl, va = base.estimate(moves, a, va)
            r, dr, vb = base.estimate(moves, b, vb)
            pred = (l & left) | (r & ~left)
            ambiguity = (dl & left) | (dr & ~left)
            uses += 1
            route.append((cut, va, vb))
        else:
            pred, ambiguity, vg = base.estimate(moves, totals, vg)
            va = vb = vg
            route.append((0, vg, vg))
        hidden = seen ^ ALL
        q = online.request(order, hidden, (ambiguity,), 8)
        prev = (pred & hidden & ~q) | obs | reveal(t, q)
        records.append((prev, q))
    return records, uses, visits, route


def score(samples, truth, answer, gap):
    records, uses, visits, route = answer
    hidden = blocked = leaked = dark = peak = gap_errors = 0
    for t, ((obs, seen, _), actual, (pred, q)) in enumerate(zip(samples, truth, records, strict=True)):
        require((seen & actual) == obs and q.bit_count() == 8 and not (q & (seen | ~ALL)), "queries")
        require(not ((pred ^ actual) & (seen | q)) and not (pred & ~ALL), "reconstruction")
        hidden += (ALL ^ seen).bit_count()
        blocked += (actual & ~seen).bit_count()
        leaked += (actual & ~pred).bit_count()
        dark += (pred & ~actual).bit_count()
        miss = (pred ^ actual).bit_count()
        peak = max(peak, miss)
        if START <= t < START+gap:
            gap_errors += miss
    return hidden, blocked, leaked, dark, peak, gap_errors, uses, visits


def audit():
    # Brute force all pairs of shift indices as well as every split on small tests.
    rng = Random(8501)
    for _ in range(100):
        seen = rng.getrandbits(128)
        prior = rng.choice(SPLITS)
        errors = [rng.getrandbits(128) & seen for _ in SHIFTS]
        x, gain, totals, _ = boundary(errors, prior, False)
        score, _, cut = min(((a & PREFIX[p]).bit_count()+(b & ~PREFIX[p]).bit_count(),
                            abs(p-prior), p) for p, a, b in product(SPLITS, errors, errors))
        require((x, gain) == (cut, min(totals)-score), "event search")
    for prior in SPLITS:
        require(list(candidates([ALL]*9, prior)) == [prior], "constant columns")


HEADER = ["scene", "gap", "seed", "method", "hidden", "blockers", "leaks", "dark", "peak",
          "gap_errors", "uses", "visits", *(f"us{i+1}" for i in ROUNDS)]


def measure(file):
    rng = Random(81093)
    order = list(product(SCENES, GAPS, SEEDS))
    rng.shuffle(order)
    with file.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        for scene, gap, seed in order:
            samples, truth = inputs(scene, seed, gap)

            def reveal(t, mask):
                return truth[t] & mask

            results = {m: run(m, samples, reveal) for m in METHODS}
            left, right = results["free16"], results["exhaustive"]
            require(left[:2] == right[:2] and left[3] == right[3], "changed route or bits")
            for m in METHODS:
                if seed == SEEDS[0]:
                    stop = 70
                    prefix = run(m, samples[:stop], reveal)
                    require(prefix[0] == results[m][0][:stop], "future observation")
            times = {m: [] for m in METHODS}
            schedule = list(METHODS)
            for _ in ROUNDS:
                rng.shuffle(schedule)
                for m in schedule:
                    start = perf_counter_ns()
                    actual = run(m, samples, reveal)
                    times[m].append((perf_counter_ns()-start)/1000)
                    require(actual == results[m], "changed reconstruction")
            for m in METHODS:
                writer.writerow([scene, gap, seed, m, *score(samples, truth, results[m], gap), *times[m]])
            stream.flush()


def read(file):
    data = {}
    with file.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames == HEADER, "fields")
        for row in reader:
            key = row["scene"], int(row["gap"]), int(row["seed"]), row["method"]
            gap, m = key[1], key[3]
            h, b, l, d, p, g, u, v = (int(row[k]) for k in HEADER[4:12])
            samples = [float(row[k]) for k in HEADER[12:]]
            require(key not in data and 0 <= l <= b <= h <= 16384 and 0 <= d <= h-b and
                    0 <= p <= 120 and 0 <= g <= min(l+d, 120*gap) and 0 <= u <= 128 and
                    min(samples) > 0 and max(samples) < float("inf"), key)
            require(v == 0 if m in METHODS[:3] else 128 <= v <= 128*113, "visit count")
            if m == "exhaustive":
                require(v == 128*113, "exhaustive work")
            data[key] = h, b, l, d, p, g, u, v, median(samples)
    require(set(data) == set(product(SCENES, GAPS, SEEDS, METHODS)), "missing results")
    for k in product(SCENES, GAPS, SEEDS):
        require(len({data[*k, m][:2] for m in METHODS}) == 1, "different masks")
        require(data[*k, "free16"][:7] == data[*k, "exhaustive"][:7], "search changed results")
        samples, truth = inputs(k[0], k[2], k[1])
        for method in METHODS[:-1]:
            obs = run(method, samples, lambda t, mask: truth[t] & mask)
            require(data[*k, method][:8] == score(samples, truth, obs, k[1]), "replay")
    return data


def fixed_controls(data):
    # Untimed quality controls. Hold the expiry rule fixed when changing the cut.
    for scene, gap in product(SCENES, GAPS):
        scores = {m: [] for m in ("now", "keep4", "keep16", "free0", "free4", "free16")}
        for seed in SEEDS:
            samples, truth = inputs(scene, seed, gap)
            for name, values in scores.items():
                if name.startswith("free"):
                    row = data[scene, gap, seed, name]
                else:
                    records, uses = base.run(name, samples, lambda t, q: truth[t] & q)
                    row = score(samples, truth, (records, uses, 0, []), gap)
                    if name == "keep16":
                        require(row == data[scene, gap, seed, name][:8], "fixed replay")
                values.append(100*(row[2]+row[3])/row[0])
        print(scene, gap, "paired, untimed")
        for label, method in (("now", "free0"), ("keep4", "free4"), ("keep16", "free16")):
            a, b = scores[label], scores[method]
            wins = sum(y < x for x, y in zip(a, b, strict=True))
            print(f"  {label} {median(a):.4f}% vs {method} {median(b):.4f}% search wins {wins}/8")


def report(data, detail):
    print("Median initially hidden error (%)", *METHODS)
    for scene, gap in product(SCENES, GAPS):
        scores = {}
        for m in METHODS:
            cells = [data[scene, gap, seed, m] for seed in SEEDS]
            rate = median(100*(r[2]+r[3])/r[0] for r in cells)
            scores[m] = rate
            if detail:
                miss = median(100*r[2]/r[1] for r in cells)
                print(f"  {m:11} error {rate:.4f}% leaks {miss:.3f}% peak {max(r[4] for r in cells)} "
                      f"gap errors {median(r[5] for r in cells)} visits {median(r[7] for r in cells)} "
                      f"time {median(r[8] for r in cells):.1f} us")
        print(scene, gap, *(f"{x:.3f}" for x in scores.values()))
    for m in METHODS:
        obs = [data[*k, m] for k in product(SCENES, GAPS, SEEDS)]
        print(m, "median us", median(r[8] for r in obs), "mean splits tried per frame",
              sum(r[7] for r in obs)/(128*len(obs)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="write a new CSV")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    audit()
    if args.run:
        measure(args.run)
    data = read(args.run or ROOT/"boundaries.csv")
    report(data, args.detail)
    if args.detail:
        fixed_controls(data)
