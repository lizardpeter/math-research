"""Causal transport and budgeted corrections on binary occlusion scans."""
import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parent
source = spec_from_file_location("clips", ROOT.parent/"crossing-shadows"/"bench.py")
clips = module_from_spec(source)
source.loader.exec_module(clips)
import numpy as np

SIZE = clips.N
ALL = (1 << SIZE)-1
SCENES = tuple(clips.SCENES)
SEEDS = (6181, *clips.CHECK_SEEDS)
METHODS = ("dark", "hold", "predict", "rank2", "align", "union", "uniform8", "uncertain8", "edge8", "full")
BUDGET = {m: 8 if m.endswith("8") else 128 if m == "full" else 0 for m in METHODS}


def pack(row):
    return int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")


def unpack(bits):
    return np.unpackbits(np.frombuffer(bits.to_bytes(16, "little"), dtype=np.uint8),
                         bitorder="little").astype(float)


def shift(bits, dx):
    # Clip to the finite scanline. Newly exposed positions default to visible.
    return (bits << dx) & ALL if dx >= 0 else bits >> -dx


def dilate(bits):
    for s in (1, 2):
        bits |= shift(bits, s) | shift(bits, -s)
    return bits


def choose(prev, velocity, obs, seen):
    hypotheses = []
    for dx in range(-4, 5):
        proposal = shift(prev, dx)
        miss = ((proposal ^ obs) & seen).bit_count()
        hypotheses.append((miss, abs(dx-velocity), abs(dx), dx, proposal))
    loss, _, _, dx, picked = min(hypotheses)
    lower, upper = ALL, 0
    for n, _, _, _, proposal in hypotheses:
        if n <= loss+2:
            lower &= proposal
            upper |= proposal
    return picked, dx, upper, upper ^ lower


def subspace(history, obs, seen):
    if len(history) < 2:
        return history[-1] if history else 0
    # Fit this frame's two coefficients only where the current scan is observed.
    # All basis vectors come exclusively from previous reconstructed frames.
    basis = np.linalg.svd(np.stack([unpack(v) for v in history]), full_matrices=False)[2][:2].T
    mask = unpack(seen).astype(bool)
    if not mask.any():
        return history[-1]
    x = basis[mask]
    a = np.linalg.solve(x.T @ x + .001*np.eye(2), x.T @ unpack(obs)[mask])
    return pack(basis @ a >= .5)


def request(order, hole, priorities, budget):
    if not budget:
        return 0
    if hole.bit_count() <= budget:
        return hole
    chosen = 0
    for level in (*priorities, ALL):
        options = hole & level & ~chosen
        if not options:
            continue
        for bit in order:
            if bit & options:
                chosen |= bit
                if chosen.bit_count() == budget:
                    return chosen
    raise ValueError("unfilled budget")


def run(method, samples, reveal):
    history = []
    previous = velocity = 0
    output = []
    for t, (obs, seen, order) in enumerate(samples):
        hole = ALL ^ seen
        priorities = ()
        if method == "dark":
            current = ALL
        elif method == "hold" or method == "full":
            current = previous
        elif method == "rank2":
            current = subspace(history, obs, seen)
        else:
            prior = shift(previous, velocity)
            current, velocity, upper, ambiguity = choose(previous, velocity, obs, seen)
            if method == "predict":
                current = prior
            elif method == "union":
                current = upper
            elif method == "uncertain8":
                priorities = (ambiguity,)
            elif method == "edge8":
                arrival = obs & ~current
                edge = dilate(current) & ~current
                priorities = (dilate(arrival) & ~current, upper & ~current, ambiguity, edge)
        query = request(order, hole, priorities, BUDGET[method])
        current = (current & hole & ~query) | obs | reveal(t, query)
        output.append((current, query))
        previous = current
        if method == "rank2":
            history = (history+[current])[-8:]
    return output


def inputs(name, seed):
    truth = clips.scene(name)
    observed, known = clips.observe(truth, True, seed=seed)
    # The permutation affects only which equal-priority bits are verified.
    rng = np.random.default_rng(seed+10589)
    samples = []
    for row, mask in zip(observed, known):
        order = tuple(1 << int(j) for j in rng.permutation(SIZE))
        samples.append((pack(row == 1), pack(mask), order))
    return samples, [pack(row) for row in truth]


def measure(method, samples, truth, audit=False):
    calls = []

    def reveal(t, query):
        if audit:
            assert t == len(calls) and not (samples[t][1] & query)
            calls.append(query)
        return truth[t] & query

    start = perf_counter_ns()
    result = run(method, samples, reveal)
    elapsed = (perf_counter_ns()-start)/1000
    if audit:
        assert len(calls) == len(samples)
        for stop in (1, 32, 64, 84, 109):
            def prefix(t, query):
                assert t < stop
                return truth[t] & query
            assert result[:stop] == run(method, samples[:stop], prefix)
    hidden = blocked = asked = blank = 0
    misses = []
    dark = []
    for t, ((obs, mask, _), actual, (pred, query)) in enumerate(zip(samples, truth, result)):
        assert (pred ^ actual) & (mask | query) == 0 and not (query & mask)
        assert mask & actual == obs and pred & ~ALL == 0
        n = (ALL ^ mask).bit_count()
        assert query.bit_count() == min(BUDGET[method], n)
        hidden += n
        blocked += (actual & ~mask).bit_count()
        asked += query.bit_count()
        misses.append((actual & ~pred).bit_count())
        dark.append((pred & ~actual).bit_count())
        if not mask:
            blank += misses[-1]+dark[-1]
    values = (hidden, blocked, asked, sum(misses), sum(dark), max(misses),
              max(a+b for a, b in zip(misses, dark)), blank)
    return values, elapsed


def sanity():
    # A single abrupt arrival confined to a 32-bit hole. Both worlds have
    # exactly the same observations and identical direct-query choices.
    order = tuple(1 << j for j in range(SIZE))
    gap = ((1 << 32)-1) << 45
    samples = [(0, ALL, order)]*12+[(0, ALL ^ gap, order)]
    for m in METHODS:
        clear = run(m, samples, lambda t, q: 0)
        arrival = run(m, samples, lambda t, q: q & gap if t == 12 else 0)
        assert clear[-1][1] == arrival[-1][1]
        missed = (gap & ~arrival[-1][0]).bit_count()
        dark = (gap & clear[-1][0]).bit_count()
        assert missed+dark == 32-min(BUDGET[m], 32)
        if BUDGET[m] == 8:
            assert missed == 24
    print("Abrupt hidden arrival: 24 missed blockers for every eight-query method.")
    rng = np.random.default_rng(99)
    for _ in range(100):
        bits = rng.integers(2, size=SIZE).astype(bool)
        for dx in range(-4, 5):
            moved = np.roll(bits, dx)
            if dx < 0:
                moved[dx:] = False
            elif dx > 0:
                moved[:dx] = False
            assert pack(moved) == shift(pack(bits), dx)


def benchmark(folder):
    rng = np.random.default_rng(913)
    records, times = [], []
    for scene, seed in product(SCENES, SEEDS):
        samples, truth = inputs(scene, seed)
        answers = {}
        for m in METHODS:
            values, _ = measure(m, samples, truth, seed == SEEDS[0])
            records.append((scene, seed, m, *values))
            answers[m] = values
        if seed == SEEDS[0]:
            for r in range(9):
                for j in rng.permutation(len(METHODS)):
                    m = METHODS[j]
                    result, elapsed = measure(m, samples, truth)
                    if result != answers[m]:
                        raise ValueError("nondeterministic replay")
                    times.append((scene, r, m, elapsed))
    folder.mkdir(parents=True)
    for filename, header, rows in [
        ("errors", ["scene", "seed", "method", "hidden", "hidden_blocked", "probes", "false_visible",
                    "false_occluded", "peak_visible", "peak_wrong", "blank_wrong"], records),
        ("times", ["scene", "round", "method", "us"], times),
    ]:
        with (folder/(filename+".csv")).open("x", newline="", encoding="utf8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(header)
            w.writerows(rows)


def report(folder):
    data = {}
    with (folder/"errors.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            k = r["scene"], int(r["seed"]), r["method"]
            hidden, blocked, probes, fv, fo, peak, worst, blank = (
                int(r[m]) for m in ("hidden", "hidden_blocked", "probes", "false_visible",
                                     "false_occluded", "peak_visible", "peak_wrong", "blank_wrong"))
            if (k in data or not 0 < blocked <= hidden <= 16384 or not 0 <= peak <= worst <= 128
                    or not 0 <= fv <= blocked or not 0 <= fo <= hidden-blocked or peak > fv
                    or not 0 <= blank <= min(fv+fo, 512) or not worst <= fv+fo <= hidden-probes):
                raise ValueError(k)
            if k[2] == "full" and (probes != hidden or fv+fo):
                raise ValueError("exact control mismatch")
            if k[2] == "dark" and (fv or fo != hidden-blocked):
                raise ValueError("pessimistic control mismatch")
            if k[2] != "full" and probes != BUDGET[k[2]]*128:
                raise ValueError("unequal budgets")
            data[k] = (100*(fv+fo)/hidden, 100*fv/blocked, peak, worst, blank, fv, fo)
    if set(data) != set(product(SCENES, SEEDS, METHODS)):
        raise ValueError("missing scores")
    # Replay the primary integer decisions and all shorter-prefix checks.
    # Rank-2 thresholding can depend on the SVD basis on a different machine.
    for s in SCENES:
        samples, truth = inputs(s, SEEDS[0])
        for m in METHODS:
            values, _ = measure(m, samples, truth, audit=True)
            if m != "rank2":
                hidden, blocked, probes, fv, fo, peak, worst, blank = values
                reproduced = 100*(fv+fo)/hidden, 100*fv/blocked, peak, worst, blank, fv, fo
                if data[s, SEEDS[0], m] != reproduced:
                    raise ValueError(("primary replay differs", s, m))
    timing = {}
    with (folder/"times.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            k = r["scene"], r["method"], int(r["round"])
            if k in timing or not np.isfinite(float(r["us"])) or float(r["us"]) <= 0:
                raise ValueError(k)
            timing[k] = float(r["us"])
    if set(timing) != set(product(SCENES, METHODS, range(9))):
        raise ValueError("missing times")
    print("Medians over 16 extra masks, then primary clip median time")
    print("scene method hidden% missedBlocked% peakVisible peakWrong blankWrong falseVisible falseOccluded us")
    for s, m in product(SCENES, METHODS):
        values = [data[s, seed, m] for seed in SEEDS[1:]]
        us = median(timing[s, m, i] for i in range(9))
        print(s, m, *(f"{median(v):.3f}" for v in zip(*values)), f"{us:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="fresh directory to create")
    parser.add_argument("--read", type=Path, default=ROOT/"results")
    options = parser.parse_args()
    if not __debug__:
        parser.error("do not disable Python assertions")
    sanity()
    if options.run:
        if options.run.exists():
            parser.error("use a fresh directory")
        benchmark(options.run)
    report(options.run or options.read)
