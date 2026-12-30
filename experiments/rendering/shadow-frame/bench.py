"""Audit complete dynamic soft-shadow frames and replay the training decision."""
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

from build import compile_study, TRAIN, HELD, PLAN

ROOT = Path(__file__).resolve().parent
PATHS = TRAIN+HELD
METHODS = tuple(PLAN)
DIRECT = tuple(k for k in METHODS if PLAN[k][1] == 0)
PROOFS = tuple(k for k in METHODS if PLAN[k][1] != 0)
PIXELS = 1024*1024
LAUNCHES, ROUNDS, PHASES = range(1, 6), range(5), range(8)
FILES = ("check", "stats", "train", "selection", "held", "stages")
PARTS = ("raster", "transfer", "summary", "screen")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(raw):
    for r in csv.DictReader(io.StringIO(raw), strict=True):
        require(None not in r and None not in r.values(), "malformed CSV")
        yield r


def encode(header, records):
    s = io.StringIO()
    w = csv.writer(s, lineterminator="\n")
    w.writerow(header)
    w.writerows(records)
    return s.getvalue()


def audit(logs):
    checks = {}
    for r in rows(logs["check"]):
        key = r.pop("path"), int(r.pop("phase"))
        z = {k: int(v) for k, v in r.items()}
        require(key not in checks and min(z.values()) >= 0 and
                z["pixel_checks"] == PIXELS*len(METHODS) and z["visibility_errors"] == z["rgba_errors"] == 0
                and z["visibility_sum"] <= 12544*PIXELS and max(z["partial"], z["wrong_center"],
                z["ties"], z["changed"]) <= PIXELS and (z["changed"] == 0) == (key[1] == 0)
                and z["wide_solved"] <= z["box_solved"] <= PIXELS-z["partial"], key)
        checks[key] = z
    require(set(checks) == set(product(PATHS, PHASES)), "missing reference frame")
    require(sum(x["wrong_center"] for x in checks.values()) > 0 and
            sum(x["ties"] for x in checks.values()) > 0, "stress cases")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count" and not r["pipeline"].startswith("audit_")}
    return checks, regs


def get_times(raw, paths):
    t = {}
    for r in rows(raw):
        key = r["path"], int(r["phase"]), int(r["launch"]), int(r["round"])
        values = {m: float(r[m]) for m in METHODS}
        require(key not in t and all(isfinite(v) and v > 0 for v in values.values()), key)
        t[key] = values
    require(set(t) == set(product(paths, PHASES, LAUNCHES, ROUNDS)), "timing grid")
    return t


def stages(raw):
    t = {}
    for r in rows(raw):
        key = r["path"], int(r["phase"]), int(r["launch"]), r["method"]
        x = [float(r[k]) for k in PARTS]
        require(key not in t and all(isfinite(v) and v >= 0 for v in x) and min(x[0], x[1], x[3]) > 0
                and abs(sum(x)-float(r["us"])) < .001, key)
        t[key] = x
    require(set(t) == set(product(PATHS, PHASES, LAUNCHES, METHODS)), "incomplete profiling")
    return t


def summary(t, paths):
    report = {}
    for n, m in product(paths, METHODS):
        per_launch = [median(sum(t[n, p, i, r][m] for p in PHASES) for r in ROUNDS)/8 for i in LAUNCHES]
        phases = [median(median(t[n, p, i, r][m] for r in ROUNDS) for i in LAUNCHES) for p in PHASES]
        pool = sorted(t[n, p, i, r][m] for p, i, r in product(PHASES, LAUNCHES, ROUNDS))
        report[n, m] = median(per_launch), pool[ceil(.95*len(pool))-1], max(phases), per_launch, phases
    return report


def pick(train):
    # No held-out key may be passed to selection.
    t = summary(get_times(train, TRAIN), TRAIN)
    scores = {m: sum(t[n, m][0] for n in TRAIN)/len(TRAIN) for m in METHODS}
    choices = tuple(min(group, key=scores.get) for group in (DIRECT, PROOFS))
    return choices, encode(["method", "mean_us", "chosen"],
                           ([m, f"{scores[m]:.6f}", int(m in choices)] for m in METHODS))


def acquire(args):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        compile_study(tmp, args.sdk.resolve())

        def run(*cmd):
            return subprocess.check_output([tmp/"frame.exe", *cmd], cwd=tmp, text=True)

        logs = {task: run(task) for task in ("check", "stats")}
        audit(logs)
        if args.check_only:
            return
        profile = []
        for suite in ("train", "held"):
            table = {}
            for i in LAUNCHES:
                for r in rows(run(suite, str(i))):
                    key = r["path"], int(r["phase"]), i
                    j = int(r["round"])
                    if j == 5:
                        profile.append([*key, r["method"], r["us"], *(r[k] for k in PARTS)])
                    else:
                        values = table.setdefault((*key, j), {})
                        require(r["method"] in METHODS and r["method"] not in values, key)
                        values[r["method"]] = r["us"]
            logs[suite] = encode(["path", "phase", "launch", "round", *METHODS],
                                 ([*key, *(v[m] for m in METHODS)] for key, v in sorted(table.items())))
            if suite == "train":
                choices, logs["selection"] = pick(logs[suite])
                print("fixed before held timings", choices, flush=True)
        logs["stages"] = encode(["path", "phase", "launch", "method", "us", *PARTS], profile)
        return logs

def analyze(logs):
    checks, regs = audit(logs)
    profile = stages(logs["stages"])
    choices, expected = pick(logs["train"])
    require(logs["selection"] == expected, "training decision")
    times = {**get_times(logs["train"], TRAIN), **get_times(logs["held"], HELD)}
    t = summary(times, PATHS)
    parts = {(n, m): [median(sum(profile[n, p, i, m][k] for p in PHASES)/8 for i in LAUNCHES)
                      for k in range(len(PARTS))] for n, m in product(PATHS, METHODS)}
    return checks, regs, choices, t, parts


def report(logs, detail):
    checks, regs, (a, b), t, parts = analyze(logs)
    print("registers", regs or "unavailable")
    print("fixed", a, b, "full GPU us per frame", *METHODS)
    for n in PATHS:
        best = min(DIRECT, key=lambda m: t[n, m][0])
        print(n, *(f"{t[n, m][0]:.3f}" for m in METHODS), "best direct", best)
        if detail:
            print("  checks", {k: sum(checks[n, p][k] for p in PHASES) for k in checks[n, 0]})
            for m in METHODS:
                x, tail, peak, by_launch, phases = t[n, m]
                wins = sum(x < y for x, y in zip(by_launch, t[n, best][3]))
                print(f"  {m} {100*(1-x/t[n, best][0]):+.2f}% vs {best}, {wins}/5, "
                      f"p95 {tail:.3f}, slowest phase median {peak:.3f}, "
                      f"stage means (us)", *(round(x, 3) for x in parts[n, m]))
                print("    launches", by_launch, "phase medians", phases)
    for group in (TRAIN, HELD):
        direct, proof = [sum(t[n, m][0] for n in group)/len(group) for m in (a, b)]
        print(group, "fixed comparison", direct, proof, f"{100*(1-proof/direct):+.2f}%")
    print("checked pixels per output type", sum(v["pixel_checks"] for v in checks.values()))


def main(folder="results", description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--read", type=Path, default=ROOT/folder)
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
