"""Follow-up. Can disagreement on observed bits choose one versus two motions?"""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from bench import ALL, HERE, SHIFTS, np, online

SCENES = (*online.SCENES, "offset", "switch")
SEEDS = range(13771, 13787)
METHODS = ("shared", "split", "now", "keep4", "keep16")
ROUNDS = range(7)
HALF = (1 << 64)-1


def inputs(scene, seed):
    if scene in online.SCENES:
        return online.inputs(scene, seed)
    x = np.arange(128)
    t = np.arange(128)[:, None]
    if scene == "offset":
        # Both fronts cross near column 35. The midpoint split is poorly placed.
        a, b = 9+53*t//127, 62-53*t//127
    elif scene == "switch":
        # Equal displacement, opposing displacement, equal displacement again.
        z = np.rint(15*np.sin(.15*t)).astype(int)
        a, b = 31+z, 96+np.where((t >= 42) & (t < 84), -z, z)
    else:
        raise ValueError(scene)
    truth = (abs(x-a) <= 6) | (abs(x-b) <= 8)
    obs, known = online.clips.observe(truth, True, seed)
    rng = np.random.default_rng(seed+10589)
    samples = [(online.pack(row == 1), online.pack(mask),
                tuple(1 << int(j) for j in rng.permutation(128))) for row, mask in zip(obs, known)]
    return samples, [online.pack(row) for row in truth]


def estimate(moves, costs, prior):
    low = min(costs)
    j = min((abs(dx-prior), abs(dx), dx, i)
            for i, dx in enumerate(SHIFTS) if costs[i] == low)[-1]
    pick = moves[j]
    ambiguity = 0
    for loss, proposal in zip(costs, moves):
        if loss <= low+2:
            ambiguity |= proposal ^ pick
    return pick, ambiguity, SHIFTS[j]


def run(m, samples, reveal):
    if m == "shared":
        return online.run("uncertain8", samples, reveal), 0
    last = -1000
    va = vb = vg = prev = uses = 0
    result = []
    for t, (obs, mask, order) in enumerate(samples):
        moves = [online.shift(prev, dx) for dx in SHIFTS]
        errors = [(pred ^ obs) & mask for pred in moves]
        a = [(e & HALF).bit_count() for e in errors]
        b = [(e >> 64).bit_count() for e in errors]
        if m != "split":
            shared = [i+j for i, j in zip(a, b)]
            if min(shared) > min(a)+min(b):
                last = t
        if m == "split" or t-last <= {"now": 0, "keep4": 4, "keep16": 16}[m]:
            left, dl, va = estimate(moves, a, va)
            right, dr, vb = estimate(moves, b, vb)
            pred = (left & HALF) | (right & ~HALF)
            ambiguity = (dl & HALF) | (dr & ~HALF)
            uses += 1
        else:
            pred, ambiguity, vg = estimate(moves, shared, vg)
            va = vb = vg
        hole = mask ^ ALL
        q = online.request(order, hole, (ambiguity,), 8)
        prev = (pred & hole & ~q) | obs | reveal(t, q)
        result.append((prev, q))
    return result, uses


def measure(m, samples, truth, audit=False):
    def reveal(t, q):
        return truth[t] & q

    start = perf_counter_ns()
    result, uses = run(m, samples, reveal)
    us = (perf_counter_ns()-start)/1000
    if audit:
        for stop in (43, 64, 87):
            assert result[:stop] == run(m, samples[:stop], reveal)[0]
        if m == "split":
            # Independent check using the full-line estimator on each half.
            prev = va = vb = 0
            for (obs, mask, order), (pred, q) in zip(samples, result):
                left, va, _, dl = online.choose(prev, va, obs, mask & HALF)
                right, vb, _, dr = online.choose(prev, vb, obs, mask & ~HALF)
                amb = (dl & HALF) | (dr & ~HALF)
                assert q == online.request(order, mask ^ ALL, (amb,), 8)
                assert not (pred ^ ((left & HALF) | (right & ~HALF))) & ~(mask | q)
                prev = pred
    hidden = blocked = visible = dark = peak = 0
    assert len(result) == 128
    for (obs, mask, _), actual, (pred, q) in zip(samples, truth, result):
        assert q.bit_count() == 8 and not q & (mask | ~ALL)
        assert not (pred ^ actual) & (mask | q) and obs == mask & actual
        assert not pred & ~ALL
        hidden += (mask ^ ALL).bit_count()
        blocked += (actual & ~mask).bit_count()
        visible += (actual & ~pred).bit_count()
        dark += (pred & ~actual).bit_count()
        peak = max(peak, (pred ^ actual).bit_count())
    return (hidden, blocked, visible, dark, peak, uses), us


def experiment(folder):
    rng = np.random.default_rng(9067)
    rows, times = [], []
    for scene, seed in product(SCENES, SEEDS):
        samples, truth = inputs(scene, seed)
        warm = {}
        for m in METHODS:
            warm[m], _ = measure(m, samples, truth, True)
            rows.append((scene, seed, m, *warm[m]))
        if seed == SEEDS[0]:
            for r in ROUNDS:
                for j in rng.permutation(len(METHODS)):
                    m = METHODS[j]
                    scores, t = measure(m, samples, truth)
                    if scores != warm[m]:
                        raise ValueError("different results")
                    times.append((scene, r, m, t))
    folder.mkdir(parents=True)
    for name, header, values in [
        ("errors", "scene,seed,method,hidden,blocked,visible,dark,peak,split_frames", rows),
        ("times", "scene,round,method,us", times),
    ]:
        with (folder/(name+".csv")).open("x", newline="", encoding="utf8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(values)


def report(folder):
    scores, times = {}, {}
    with (folder/"errors.csv").open(encoding="utf8", newline="") as f:
        for row in list(csv.reader(f))[1:]:
            key = row[0], int(row[1]), row[2]
            if key in scores:
                raise ValueError(key)
            scores[key] = tuple(map(int, row[3:]))
    with (folder/"times.csv").open(encoding="utf8", newline="") as f:
        for row in list(csv.reader(f))[1:]:
            key = row[0], int(row[1]), row[2]
            if key in times or not 0 < float(row[3]) < float("inf"):
                raise ValueError(key)
            times[key] = float(row[3])
    if set(scores) != set(product(SCENES, SEEDS, METHODS)) or set(times) != set(product(SCENES, ROUNDS, METHODS)):
        raise ValueError("incomplete archive")
    for s, seed in product(SCENES, SEEDS):
        samples, truth = inputs(s, seed)
        for m in METHODS:
            if measure(m, samples, truth, seed == SEEDS[0])[0] != scores[s, seed, m]:
                raise ValueError(("replay failed", s, seed, m))
    print("scene method error% missedBlocked% peakError splitFrames winsVsShared totalErrors min_us median_us max_us")
    for s, m in product(SCENES, METHODS):
        values, wins, total = [], 0, 0
        for seed in SEEDS:
            h, b, v, d, peak, split = scores[s, seed, m]
            values.append((100*(v+d)/h, 100*v/b, peak, split))
            total += v+d
            wins += v+d < sum(scores[s, seed, "shared"][2:4])
        t = [times[s, r, m] for r in ROUNDS]
        print(s, m, *(f"{median(v):.3f}" for v in zip(*values)), wins, total,
              *(f"{x:.1f}" for x in (min(t), median(t), max(t))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--read", type=Path, default=HERE/"stress")
    options = parser.parse_args()
    if not __debug__:
        parser.error("do not disable assertions")
    if options.run:
        if options.run.exists():
            parser.error("use a fresh directory")
        experiment(options.run)
    report(options.run or options.read)
