"""Compare seeded and fixed probe locations at identical shading settings."""
import argparse
import csv
import io
from itertools import product
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import tempfile

from build import compile_study
from calibrate import calibrate

HERE = Path(__file__).resolve().parent
SUITES = {
    "baseline": ("smooth", "ripples", "cross", "blink"),
    "previous": ("boxMix", "lineMix", "fineDust", "boundary"),
    "alignment": ("cover1", "shift1", "cover4", "shift4"),
    "new": ("grain", "sparse", "wedge", "pulse"),
}
PATHS = sum(SUITES.values(), ())
METHODS = "direct corners lines known fixed jitter fixedMargin jitterMargin pair".split()
LAUNCHES, ROUNDS, PHASES = range(1, 6), range(7), range(8)
FILES = ("check", "stats", *SUITES)
HELD = False


def rows(raw):
    return csv.DictReader(io.StringIO(raw), strict=True)


def route(c, l, margin):
    a, b = 1395*64 + 299*c, 1509*64 + 339*l
    return 0 if min(a, b)+100*64*margin >= 1570*64 else (1 if a <= b else 2)


def start(r, p, seed):
    x = 8*r+p+1
    if not seed:
        x = (2654435761*x) & 0xffffffff
        return (x ^ (x >> 16)) & 63
    x ^= (seed*0x9e3779b9) & 0xffffffff
    x = ((x ^ (x >> 16))*0x85ebca6b) & 0xffffffff
    x = ((x ^ (x >> 13))*0xc2b2ae35) & 0xffffffff
    return (x ^ (x >> 16)) & 63


def audit(logs):
    seen, original = {}, {}
    limits = dict(rgb=5e-5, diffuse=3.2e-5, gloss=1.8e-5, direct_error=2e-7)
    for row in rows(logs["check"]):
        name, p, i = key = row["path"], int(row["phase"]), int(row["launch"])
        seed = int(row["seed"])
        fc, fl, jc, jl = (int(row[k]) for k in ("fc", "fl", "jc", "jl"))
        routes = [route(c, l, margin) for margin in (0, 1) for c, l in ((fc, fl), (jc, jl))]
        changes = sum(start(r, p, seed) != start(r, p, 0) for r in range(64))
        invariant = tuple(row[k] for k in ("fc", "fl", "corner_reuse", "line_reuse", *limits))
        if (key in seen or seed != 208367+79999*i or changes != int(row["changed"])
                or max(fc, jc) > 192 or max(fl, jl) > 128 or min(fc, fl, jc, jl) < 0
                or original.setdefault((name, p), invariant) != invariant
                or not 0 <= int(row["corner_reuse"]) <= 393216
                or not 0 <= int(row["line_reuse"]) <= 262144
                or any(not 0 <= float(row[k]) <= limit for k, limit in limits.items())
                or routes != [int(row[k]) for k in ("fixed", "jitter", "fixedMargin", "jitterMargin")] or 2 in routes[2:]):
            raise ValueError(("bad decision record", key))
        if name in SUITES.get("alignment", ()):
            offset = 7 if name.startswith("shift") else 0
            for salt, observed in ((0, (fc, fl)), (seed, (jc, jl))):
                hard = sum((start(r, p, salt)-start(r, p, 0)-offset) % 64 not in
                           {17*j for j in range(int(name[-1]))} for r in range(64))
                if observed != (3*hard, 2*hard):
                    raise ValueError(("wrong cover count", key, observed, hard))
        seen[key] = row
    if set(seen) != set(product(PATHS, PHASES, LAUNCHES)):
        raise ValueError("missing decision")
    print("maxima", {k: max(float(r[k]) for r in seen.values()) for k in limits})
    print("average changed per 64 strips", mean(int(r["changed"]) for r in seen.values()))
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("registers", regs or "unavailable")
    return seen


def pack(streams):
    data = {}
    for i, stream in enumerate(streams, 1):
        for row in rows(stream):
            key = row["path"], int(row["phase"]), i, int(row["round"])
            dest = data.setdefault(key, {})
            method = row["method"]
            if method in dest or method not in METHODS:
                raise ValueError(("duplicate or unknown method", key))
            dest[method] = row["total_us"]
    if set(data) != set(product(PATHS, range(9), LAUNCHES, ROUNDS)):
        raise ValueError("incomplete measurements")
    logs = {}
    for label, paths in SUITES.items():
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "phase", "launch", "round", *METHODS])
        for k, row in sorted(data.items()):
            if k[0] in paths:
                writer.writerow([*k, *(row[m] for m in METHODS)])
        logs[label] = stream.getvalue()
    return logs


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        compile_study(tmp, args.sdk.resolve(), HELD)

        def run(*cmd):
            return subprocess.check_output([tmp/"cost.exe", *cmd], cwd=tmp, text=True)

        logs = {task: run(task) for task in ("check", "stats")}
        audit(logs)
        if args.check_only:
            return None
        logs.update(pack(run("run", str(i)) for i in LAUNCHES))
        return logs


def timings(logs):
    data = {}
    for label, paths in SUITES.items():
        for row in rows(logs[label]):
            key = row["path"], int(row["phase"]), int(row["launch"]), int(row["round"])
            values = {m: float(row[m]) for m in METHODS}
            if key in data or key[0] not in paths or any(not isfinite(t) or t <= 0 for t in values.values()):
                raise ValueError(("invalid time", key))
            data[key] = values
    if set(data) != set(product(PATHS, range(9), LAUNCHES, ROUNDS)):
        raise ValueError("missing timings")
    return data

def report(logs, detail):
    votes, times = audit(logs), timings(logs)
    by_launch = {(name, p, i, m): median(times[name, p, i, r][m] for r in ROUNDS)
                 for name, p, i, m in product(PATHS, range(9), LAUNCHES, METHODS)}
    summary = {(name, p, m): median(by_launch[name, p, i, m] for i in LAUNCHES)
               for name, p, m in product(PATHS, range(9), METHODS)}
    print(len(times)*len(METHODS), "GPU intervals. Columns in us", *METHODS)
    for label, paths in SUITES.items():
        print(label)
        for name in paths:
            get = lambda m: summary[name, 8, m]
            best = min(METHODS[:3], key=get)
            print(name, *(f"{get(m):.3f}" for m in METHODS), "best fixed", best)
            if detail:
                for m in METHODS:
                    group = [by_launch[name, 8, i, m] for i in LAUNCHES]
                    wins = sum(by_launch[name, 8, i, m] < by_launch[name, 8, i, best] for i in LAUNCHES)
                    vs_fixed = sum(by_launch[name, 8, i, m] < by_launch[name, 8, i, "fixed"] for i in LAUNCHES)
                    pool = sorted(times[name, 8, i, r][m] for i, r in product(LAUNCHES, ROUNDS))
                    peak = max(summary[name, p, m] for p in PHASES)
                    print(f"  {m} {100*(1-get(m)/get(best)):+.2f}% vs {best}, {wins}/5, "
                          f"{vs_fixed}/5 vs fixed, range {min(group):.3f} to {max(group):.3f}, "
                          f"p95 {pool[ceil(.95*len(pool))-1]:.3f}, peak {peak:.3f}")
                for m in METHODS[4:8]:
                    strings = ["".join("DCL"[int(votes[name, p, i][m])] for p in PHASES)
                               for i in LAUNCHES]
                    print(" ", m, *strings)
        totals = {m: sum(summary[n, 8, m] for n in paths) for m in METHODS}
        print(" totals", *(f"{totals[m]:.3f}" for m in METHODS))
        print(" savings vs direct %", *(f"{100*(1-totals[m]/totals['direct']):.2f}" for m in METHODS))
        for method in METHODS[4:8]:
            excess, best = [], []
            for name, p, i in product(paths, PHASES, LAUNCHES):
                costs = [summary[name, p, m] for m in METHODS[:3]]
                route_id = int(votes[name, p, i][method])
                excess.append(costs[route_id]-min(costs))
                best.append(min(costs))
            print(f"  {method} {sum(x > 0 for x in excess)}/{len(excess)} misses, "
                  f"mean replay penalty {mean(excess):.3f} us, {100*sum(excess)/sum(best):.2f}% above hindsight")
    overhead = [(by_launch[path, 8, i, 'jitter']-by_launch[path, 8, i, 'known'])/8
                for path, i in product(PATHS, LAUNCHES)]
    print(f"median live-minus-known per frame {median(overhead):.3f} us")
    print("pair faster than jitterMargin on",
          sum(summary[n, 8, 'pair'] < summary[n, 8, 'jitterMargin'] for n in PATHS), "paths")


def main(study=None):
    global HELD, SUITES, PATHS, METHODS, FILES
    if study:
        HELD = True
        SUITES, METHODS = study.SUITES, study.METHODS
        PATHS = sum(SUITES.values(), ())
        FILES = ("check", "stats", *SUITES)
    parser = argparse.ArgumentParser(description=study.__doc__ if study else __doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--read", type=Path, default=HERE/("hold" if HELD else "results"))
    args = parser.parse_args()
    if args.save and (args.save.exists() or not args.run):
        parser.error("use --save with --run and a fresh directory")
    calibrate()
    if args.run or args.check_only:
        if not args.sdk or os.name != "nt":
            parser.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        logs = acquire(args)
        if logs is None:
            return
    else:
        logs = {key: (args.read/(key+".csv")).read_text(encoding="utf8") for key in FILES}
    if study:
        study.report(logs, args.detail)
    else:
        report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for key, content in logs.items():
            (args.save/(key+".csv")).write_text(content, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
