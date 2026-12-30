"""Fit piecewise translations from causal shadow observations."""
import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
source = spec_from_file_location("online", HERE.parent/"online-shadows"/"bench.py")
online = module_from_spec(source)
source.loader.exec_module(online)
import numpy as np

CONTROL = ("hold", "align", "uniform8", "uncertain8", "edge8")
TEST = {f"w{w}p{p}q{q}": (w, p, q) for w, p in
        ((64, 0), (16, 0), (16, 1), (16, 4), (8, 1)) for q in (0, 8)}
METHODS = (*CONTROL, *TEST)
SCENES, SEEDS = online.SCENES, online.SEEDS
ROUNDS = range(7)
ALL = online.ALL
SHIFTS = tuple(range(-4, 5))
COLUMNS = ("hidden", "hidden_blocked", "probes", "false_visible", "false_occluded",
           "peak_visible", "peak_wrong", "blank_wrong", "boundaries")


def sweep(cost, penalty):
    table = [cost[0]]
    for row in cost[1:]:
        last = table[-1]
        cap = min(last)+penalty
        table.append([u+min(v, cap) for u, v in zip(row, last)])
    return table


def solve(mismatch, prior, penalty, tolerance):
    """Exact chain optimum, including the best achievable cost for each label."""
    n, k = len(mismatch), len(mismatch[0])
    # The secondary sum is strictly smaller than scale for every path.
    scale = 1+n*(k-1)
    cost = [[scale*u+abs(j-old) for j, u in enumerate(row)]
            for row, old in zip(mismatch, prior)]
    change = scale*penalty
    f = sweep(cost, change)
    best = min(f[-1])
    end = f[-1].index(best)
    path = [end]
    for row in reversed(f[:-1]):
        low = min(row)
        if row[end] > low+change:
            end = row.index(low)
        path.append(end)
    path.reverse()
    if tolerance is None:
        return path, best, None
    back = sweep(cost[::-1], change)[::-1]
    limit = (best//scale+tolerance+1)*scale
    feasible = [[j for j in range(k) if left[j]+right[j]-row[j] < limit]
                for left, right, row in zip(f, back, cost)]
    return path, best, feasible


def run(method, samples, reveal):
    if method in CONTROL:
        return online.run(method, samples, reveal), 0
    width, penalty, budget = TEST[method]
    blocks = [((1 << width)-1) << i for i in range(0, 128, width)]
    labels = [4]*len(blocks)
    previous = changes = 0
    output = []
    for t, (obs, seen, order) in enumerate(samples):
        moves = [online.shift(previous, dx) for dx in SHIFTS]
        errors = [(pred ^ obs) & seen for pred in moves]
        unary = [[(err & mask).bit_count() for err in errors] for mask in blocks]
        labels, _, feasible = solve(unary, labels, penalty, 2 if budget else None)
        changes += sum(x != y for x, y in zip(labels, labels[1:]))
        current = ambiguity = 0
        for i, (j, mask) in enumerate(zip(labels, blocks)):
            current |= moves[j] & mask
            if budget:
                for alternative in feasible[i]:
                    ambiguity |= (moves[j] ^ moves[alternative]) & mask
        hole = ALL ^ seen
        query = online.request(order, hole, (ambiguity,), budget)
        previous = (current & hole & ~query) | obs | reveal(t, query)
        output.append((previous, query))
    return output, changes


def exact_check():
    rng = np.random.default_rng(8040)
    count = 0
    for n, p, repeat in product(range(1, 6), (0, 1, 4), range(10)):
        mismatch = rng.integers(0, 4, size=(n, 3)).tolist()
        prior = rng.integers(0, 3, size=n).tolist()
        path, score, feasible = solve(mismatch, prior, p, 2)
        def evaluate(v):
            e = sum(row[j] for row, j in zip(mismatch, v))
            e += p*sum(a != b for a, b in zip(v, v[1:]))
            d = sum(abs(a-b) for a, b in zip(prior, v))
            return e, d
        costs = {v: evaluate(v) for v in product(range(3), repeat=n)}
        best, secondary = min(costs.values())
        assert costs[tuple(path)] == (best, secondary) == divmod(score, 1+2*n)
        assert solve(mismatch, prior, p, None) == (path, score, None)
        for i, choices in enumerate(feasible):
            assert set(choices) == {v[i] for v, (e, _) in costs.items() if e <= best+2}
        count += 1
    print("Exhaustively checked", count, "short chains including near-optimal labels.")


def measure(m, samples, truth, audit=False):
    def read(t, query):
        return truth[t] & query

    start = perf_counter_ns()
    result, changes = run(m, samples, read)
    elapsed = (perf_counter_ns()-start)/1000
    if audit:
        for stop in (32, 65, 108):
            assert run(m, samples[:stop], read)[0] == result[:stop]
    budget = online.BUDGET[m] if m in CONTROL else TEST[m][-1]
    hidden = blocked = asked = blank = 0
    misses, dark = [], []
    assert len(result) == len(truth) == len(samples) == 128
    for (obs, mask, _), actual, (pred, q) in zip(samples, truth, result):
        assert not q & (mask | ~ALL) and q.bit_count() == budget
        assert actual & mask == obs and not (pred ^ actual) & (mask | q)
        assert not pred & ~ALL
        hidden += (ALL ^ mask).bit_count()
        blocked += (actual & ~mask).bit_count()
        asked += q.bit_count()
        misses.append((actual & ~pred).bit_count())
        dark.append((pred & ~actual).bit_count())
        if not mask:
            blank += misses[-1]+dark[-1]
    return (hidden, blocked, asked, sum(misses), sum(dark), max(misses),
            max(a+b for a, b in zip(misses, dark)), blank, changes), elapsed


def benchmark(folder):
    rng = np.random.default_rng(4035)
    records, times = [], []
    for scene, seed in product(SCENES, SEEDS):
        samples, truth = online.inputs(scene, seed)
        warm = {}
        for m in METHODS:
            values, _ = measure(m, samples, truth, seed == SEEDS[0])
            records.append((scene, seed, m, *values))
            warm[m] = values
        if seed == SEEDS[0]:
            for r in ROUNDS:
                for j in rng.permutation(len(METHODS)):
                    m = METHODS[j]
                    result, elapsed = measure(m, samples, truth)
                    if result != warm[m]:
                        raise ValueError("replay mismatch")
                    times.append((scene, r, m, elapsed))
    folder.mkdir(parents=True)
    for name, header, rows in [
        ("errors", ("scene", "seed", "method", *COLUMNS), records),
        ("times", ("scene", "round", "method", "us"), times),
    ]:
        with (folder/(name+".csv")).open("x", newline="", encoding="utf8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)


def read_csv(f):
    with f.open(encoding="utf8", newline="") as stream:
        yield from csv.DictReader(stream)


def report(folder, replay):
    records, times = {}, {}
    for row in read_csv(folder/"errors.csv"):
        m = row["method"]
        key = row["scene"], int(row["seed"]), m
        values = tuple(int(row[name]) for name in COLUMNS)
        h, b, q, fv, fo, peak, worst, blank, cuts = values
        budget = online.BUDGET[m] if m in CONTROL else TEST[m][-1]
        width = 128 if m in CONTROL else TEST[m][0]
        if (key in records or not 0 < b <= h <= 16384 or q != 128*budget
                or not 0 <= fv <= b or not 0 <= fo <= h-b or not 0 <= blank <= min(512, fv+fo)
                or not 0 <= peak <= worst <= 128 or peak > fv or not worst <= fv+fo <= h-q
                or not 0 <= cuts <= 128*(128//width-1)):
            raise ValueError(key)
        records[key] = values
    if set(records) != set(product(SCENES, SEEDS, METHODS)):
        raise ValueError("incomplete scores")
    original = {(r["scene"], int(r["seed"]), r["method"]): tuple(int(r[c]) for c in COLUMNS[:-1])
                for r in read_csv(online.ROOT/"results"/"errors.csv") if r["method"] in CONTROL}
    for s, seed, m in product(SCENES, SEEDS, METHODS):
        v = records[s, seed, m]
        if v[:2] != original[s, seed, "hold"][:2] or m in CONTROL and v[:-1] != original[s, seed, m]:
            raise ValueError(("changed baseline", s, seed, m))
    for s, seed in product(SCENES, SEEDS if replay else SEEDS[:1]):
        samples, truth = online.inputs(s, seed)
        for m in METHODS:
            v, _ = measure(m, samples, truth, seed == SEEDS[0])
            if v != records[s, seed, m]:
                raise ValueError(("changed decision", s, seed, m))
    for row in read_csv(folder/"times.csv"):
        key = row["scene"], int(row["round"]), row["method"]
        t = float(row["us"])
        if key in times or not 0 < t < float("inf"):
            raise ValueError(key)
        times[key] = t
    if set(times) != set(product(SCENES, ROUNDS, METHODS)):
        raise ValueError("incomplete times")
    print("scene method error% missBlocked% peakMiss peakError blankWrong changes/frame min_us median_us max_us")
    for s, m in product(SCENES, METHODS):
        values = []
        for seed in SEEDS[1:]:
            h, b, _, fv, fo, peak, worst, blank, cuts = records[s, seed, m]
            values.append((100*(fv+fo)/h, 100*fv/b, peak, worst, blank, cuts/128))
        t = [times[s, r, m] for r in ROUNDS]
        print(s, m, *(f"{median(v):.3f}" for v in zip(*values)),
              *(f"{x:.1f}" for x in (min(t), median(t), max(t))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="fresh directory to create")
    parser.add_argument("--read", type=Path, default=HERE/"results")
    parser.add_argument("--replay", action="store_true", help="also recompute all additional masks")
    options = parser.parse_args()
    if not __debug__:
        parser.error("do not disable assertions")
    exact_check()
    if options.run:
        if options.run.exists():
            parser.error("use a fresh directory")
        benchmark(options.run)
    report(options.run or options.read, options.replay)
