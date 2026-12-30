"""Measure counting and reacting to failed interpolation waves."""
import argparse
import csv
import io
from itertools import product
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from build import compile_study

HERE = Path(__file__).resolve().parent
SUITES = {
    "controls": ("smooth", "cross", "blink", "block4"),
    "change": ("early", "late", "back2", "back5"),
    "recovery": ("flash", "dip", "grain", "pulse")
}
PATHS = sum(SUITES.values(), ())
METHODS = "direct corners meter fresh hold4 hold8 stop wake4 retry".split()
LAUNCHES, ROUNDS, PHASES = range(1, 6), range(7), range(8)
FILES = ("check", "stats", *SUITES)


def rows(raw):
    for r in csv.DictReader(io.StringIO(raw), strict=True):
        if None in r or None in r.values():
            raise ValueError("columns")
        yield r


def audit(logs):
    seen, original = {}, {}
    limits = dict(rgb=5e-5, diffuse=3.2e-5, gloss=1.8e-5, direct_error=2e-7)
    old = HERE.parent/"probe-cost"/"hold"/"check.csv"
    reference = {(r["path"], int(r["phase"]), int(r["launch"])): r
                 for r in rows(old.read_text(encoding="utf8"))}
    for row in rows(logs["check"]):
        name, p, i = key = row["path"], int(row["phase"]), int(row["launch"])
        sampled, full, reused = (int(row[k]) for k in ("sample", "failures", "reuse"))
        invariant = tuple(row[k] for k in ("failures", "reuse", *limits))
        if (key in seen or int(row["seed"]) != 208367+79999*i
                or not 0 <= sampled <= min(full, 192) or not 0 <= full <= 12288
                or not full <= 393216-reused <= 32*full
                or original.setdefault((name, p), invariant) != invariant
                or any(not 0 <= float(row[k]) <= limit for k, limit in limits.items())):
            raise ValueError(("bad decision", key))
        if key in reference:
            prior = reference[key]
            if (sampled, reused) != (int(prior["jc"]), int(prior["corner_reuse"])):
                raise ValueError(("control changed", key))
        seen[key] = row
    if set(seen) != set(product(PATHS, PHASES, LAUNCHES)):
        raise ValueError("incomplete decisions")
    for n, i in product(PATHS, LAUNCHES):
        state = ["D"]*6
        for p in PHASES:
            row = seen[n, p, i]
            probes = ""
            for j, m in enumerate(METHODS[3:]):
                fresh = (not p or m == "fresh" or (p == 4 and m in ("hold4", "wake4"))
                         or (m == "retry" and state[j] == "D"))
                probes += str(int(fresh))
                if fresh:
                    state[j] = "C" if int(row["sample"]) <= 16 else "D"
                elif m in ("stop", "wake4", "retry") and state[j] == "C":
                    if int(seen[n, p-1, i]["failures"]) > 1027:
                        state[j] = "D"
            if probes != row["probes"] or "".join(state) != row["routes"]:
                raise ValueError(("policy mismatch", n, p, i))
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("maxima", {k: max(float(r[k]) for r in seen.values()) for k in limits})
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
        compile_study(tmp, args.sdk.resolve())

        def run(*cmd):
            return subprocess.check_output([tmp/"feedback.exe", *cmd], cwd=tmp, text=True)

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


def summarize(logs):
    votes, times = audit(logs), timings(logs)
    by_launch = {(n, p, i, m): median(times[n, p, i, r][m] for r in ROUNDS)
                 for n, p, i, m in product(PATHS, range(9), LAUNCHES, METHODS)}
    summary = {(n, p, m): median(by_launch[n, p, i, m] for i in LAUNCHES)
               for n, p, m in product(PATHS, range(9), METHODS)}
    return votes, times, by_launch, summary


def report(logs, detail):
    votes, times, launches, t = summarize(logs)
    print(len(times)*len(METHODS), "GPU intervals. Columns in us", *METHODS)
    for name in PATHS:
        get = lambda m: t[name, 8, m]
        best = min(METHODS[:2], key=get)
        print(name, *(f"{get(m):.3f}" for m in METHODS), "best fixed", best)
        if detail:
            print("  rejection counts", *(votes[name, p, 1]["failures"] for p in PHASES))
            for j, m in enumerate(METHODS):
                wins = sum(launches[name, 8, i, m] < launches[name, 8, i, best] for i in LAUNCHES)
                pool = sorted(times[name, 8, i, r][m] for i, r in product(LAUNCHES, ROUNDS))
                peak = max(t[name, p, m] for p in PHASES)
                print(f"  {m} {100*(1-get(m)/get(best)):+.2f}% vs {best}, {wins}/5, "
                      f"p95 {pool[ceil(.95*len(pool))-1]:.3f}, peak {peak:.3f}")
                if j >= 3:
                    for field in ("routes", "probes"):
                        print("   ", field, *("".join(votes[name, p, i][field][j-3] for p in PHASES)
                                             for i in LAUNCHES))
    print("sums", *(f"{sum(t[n, 8, m] for n in PATHS):.3f}" for m in METHODS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--read", type=Path, default=HERE/"results")
    args = parser.parse_args()
    if args.save and (args.save.exists() or not args.run):
        parser.error("use --save with --run and a fresh directory")
    if args.run or args.check_only:
        if not args.sdk or os.name != "nt":
            parser.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        logs = acquire(args)
        if logs is None:
            return
    else:
        logs = {key: (args.read/(key+".csv")).read_text(encoding="utf8") for key in FILES}
    report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for key, content in logs.items():
            (args.save/(key+".csv")).write_text(content, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
