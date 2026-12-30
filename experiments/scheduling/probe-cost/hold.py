"""Compare GPU schedules that refresh their indirect commands every 1, 2, 4 or 8 frames."""
from itertools import product
from math import ceil
from statistics import median
from types import SimpleNamespace

import bench

SUITES = {
    "controls": ("smooth", "ripples", "cross", "blink"),
    "step": ("block2", "block4", "early", "late"),
    "mixed": ("smoothWave", "triad", "grain", "pulse"),
}
METHODS = "direct corners lines known jitter jitter2 jitter4 jitter8 pair pair2 pair4 pair8".split()


def route(votes, name, p, i, method):
    if method in METHODS[:3]:
        return METHODS.index(method)
    period = int(method[-1]) if method[-1].isdigit() else 1
    key = "jitterMargin" if method.startswith("pair") else "jitter"
    return int(votes[name, p-p % period, i][key])


def report(logs, detail):
    votes = bench.audit(logs)
    trials = bench.timings(logs)
    reference = (bench.HERE / "results" / "check.csv").read_text(encoding="utf8")
    old = {(r["path"], int(r["phase"]), int(r["launch"])): r for r in bench.rows(reference)}
    for (name, p, i), row in votes.items():
        if (name, p, i) in old:
            prior = old[name, p, i]
            for k in ("fc", "fl", "jc", "jl", "corner_reuse", "line_reuse"):
                if prior[k] != row[k]:
                    raise ValueError("replayed control changed")
        if name in SUITES["step"]:
            crossed = (p//2) % 2 if name == "block2" else p >= dict(block4=4, early=3, late=5)[name]
            if any(route(votes, name, p, i, m) != int(not crossed) for m in ("jitter", "pair")):
                raise ValueError("unexpected step choice")

    def launches(n, p, m):
        return [median(trials[n, p, i, r][m] for r in bench.ROUNDS) for i in bench.LAUNCHES]

    summary = {(n, p, m): median(launches(n, p, m)) for n, p, m in
               product(bench.PATHS, range(9), METHODS)}
    print(len(trials)*len(METHODS), "GPU intervals. Sequence medians in us", *METHODS)
    for label, names in SUITES.items():
        print(label)
        for name in names:
            sizes = {m: summary[name, 8, m] for m in METHODS}
            best = min(METHODS[:3], key=sizes.get)
            print(name, *(f"{v:.3f}" for v in sizes.values()), "best fixed", best)
            for m in METHODS:
                if not detail:
                    continue
                active = launches(name, 8, m)
                wins = sum(x < y for x, y in zip(active, launches(name, 8, best)))
                live = "pair" if m.startswith("pair") else "jitter"
                fresh = sum(x < y for x, y in zip(active, launches(name, 8, live)))
                changes = sum(route(votes, name, p, i, m) != route(votes, name, p, i, live)
                              for p, i in product(bench.PHASES, bench.LAUNCHES))
                peak = max(summary[name, p, m] for p in bench.PHASES)
                pool = sorted(trials[name, 8, i, r][m] for i, r in product(bench.LAUNCHES, bench.ROUNDS))
                print(f"  {m} {100*(1-sizes[m]/sizes[best]):+.2f}% vs {best}, {wins}/5, "
                      f"{fresh}/5 vs {live}, peak {peak:.3f}, p95 {pool[ceil(.95*len(pool))-1]:.3f}, "
                      f"route differences {changes}/40")
                if m in METHODS[4:]:
                    patterns = ["".join("DCL"[route(votes, name, p, i, m)] for p in bench.PHASES)
                                for i in bench.LAUNCHES]
                    print("   ", *patterns)
        print(" totals", *(f"{sum(summary[name, 8, m] for name in names):.3f}" for m in METHODS))


if __name__ == "__main__":
    bench.main(SimpleNamespace(SUITES=SUITES, METHODS=METHODS, report=report, __doc__=__doc__))
