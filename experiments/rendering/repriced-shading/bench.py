"""Time adaptive methods against a faster direct shader."""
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
import build

HERE = Path(__file__).resolve().parent
SCENES = ("smooth", "ripples", "rotate", "patch", "cross", "steps", "spikes", "wipe", "spin", "rings")
PHASES = range(8)
METHODS = tuple(build.SPECS)
ROUNDS = range(9)
LAUNCHES = range(1, 6)
FILES = ("check", "stats", "first", "second")
LIMITS = {"delta_direct": 3.2e-5, "rgb_err": 5e-5, "diffuse_err": 3.2e-5,
          "gloss_err": 1.8e-5, "gloss_delta": 1e-5, "rms": 5e-5}


def csv_rows(raw):
    return csv.DictReader(io.StringIO(raw))


def check(logs):
    data = {}
    for r in csv_rows(logs["check"]):
        s, p, m = r["scene"], int(r["phase"]), r["method"]
        k = s, p, m
        count = 393216 if m == "tight" or m.startswith("corner") else 0 if m.startswith("direct") else 262144
        shared, groups = int(r["shared"]), int(r["groups_fallback"])
        if (k in data or int(r["lights"]) != 8 or not 0 <= shared <= count
                or not 0 <= groups <= count//32 or not groups <= count-shared <= 32*groups):
            raise ValueError(k)
        if any(not 0 <= float(r[c]) <= limit for c, limit in LIMITS.items()):
            raise ValueError(("outside validation budget", k))
        if m == "directFast" and float(r["diffuse_err"]) > 2e-7:
            raise ValueError("direct shader lost accuracy")
        data[k] = r
    if set(data) != set(product(SCENES, PHASES, METHODS)):
        raise ValueError("missing validation cases")
    for k in product(SCENES, PHASES):
        for group in (("tight", "cornerLoop", "cornerUnroll"), ("local", "axisLoop", "axisUnroll")):
            for c in ["shared", "groups_fallback", "horizontal"]:
                if len({data[*k, m][c] for m in group}) != 1:
                    raise ValueError(("changed decision", k))
    for name, sample in (("directFast", [r for r in data.values() if r["method"] == "directFast"]),
                         ("all", list(data.values()))):
        print(name, "peak validation errors",
              *(f"{c}={max(float(r[c]) for r in sample):.7g}" for c in LIMITS))
    regs = {r["pipeline"]: int(r["value"]) for r in csv_rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("Registers", regs or "unavailable")
    return data


def pack(launches):
    records = {}
    for launch, log in enumerate(launches, 1):
        for r in csv_rows(log):
            k = r["scene"], int(r["phase"]), launch, int(r["round"])
            row = records.setdefault(k, {})
            m = r["method"]
            if m in row or m not in METHODS or int(r["lights"]) != 8:
                raise ValueError((k, m))
            row[m] = r["total_us"]
    if set(records) != set(product(SCENES, PHASES, LAUNCHES, ROUNDS)):
        raise ValueError("missing rounds")
    logs = {}
    for key, subset in (("first", SCENES[:5]), ("second", SCENES[5:])):
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene", "phase", "launch", "round", *METHODS])
        for k in sorted(records):
            if k[0] in subset:
                writer.writerow([*k, *(records[k][m] for m in METHODS)])
        logs[key] = stream.getvalue()
    return logs


def acquire(args):
    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)

        build.prepare(tmp, sdk)

        def execute(*cmd):
            return subprocess.check_output([tmp/"lines.exe", *cmd], cwd=tmp, text=True)

        logs = {task: execute(task) for task in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs.update(pack(execute("run", str(88472+i)) for i in LAUNCHES))
        return logs


def report(logs, detail):
    audit = check(logs)
    t = {}
    for key in ("first", "second"):
        for r in csv_rows(logs[key]):
            k = r["scene"], int(r["phase"]), int(r["launch"]), int(r["round"])
            row = {m: float(r[m]) for m in METHODS}
            if k in t or any(not isfinite(v) or v <= 0 for v in row.values()):
                raise ValueError(("bad timing", k))
            t[k] = row
    if set(t) != set(product(SCENES, PHASES, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete timing records")
    print(len(t)*len(METHODS), "dispatches, mean microseconds in order", *METHODS)
    profile_means = []
    for s in SCENES:
        times, runs, tails = {}, {}, {}
        for m in METHODS:
            med = [[median(t[s, p, i, r][m] for r in ROUNDS) for p in PHASES] for i in LAUNCHES]
            runs[m] = list(map(mean, med))
            times[m] = [median(column) for column in zip(*med)]
            pool = sorted(t[s, p, i, r][m] for p, i, r in product(PHASES, LAUNCHES, ROUNDS))
            tails[m] = pool[ceil(.95*len(pool))-1]
        average = {m: mean(v) for m, v in times.items()}
        profile_means.append(average)
        fast = "directFast"
        print(s, *(f"{average[m]:.3f}" for m in METHODS))
        for m in ("cornerLoop", "cornerUnroll", "axisLoop", "axisUnroll"):
            wins = sum(x < y for x, y in zip(runs[m], runs[fast]))
            print(f"  {m} vs direct", f"{100*(1-average[m]/average[fast]):+.2f}%", f"{wins}/5")
        print("  peaks", *(f"{max(times[m]):.3f}" for m in METHODS))
        print("  p95", *(f"{tails[m]:.3f}" for m in METHODS))
        if detail:
            for m in METHODS:
                print(" ", m, "launch means", *(f"{v:.3f}" for v in runs[m]),
                      "mean reused pixels", mean(int(audit[s, p, m]["shared"]) for p in PHASES))
            for p in PHASES:
                print("  phase", p, *(f"{times[m][p]:.3f}" for m in METHODS))

    fixed = {m: mean(row[m] for row in profile_means) for m in METHODS}
    ideal = mean(min(row[m] for m in METHODS[3:]) for row in profile_means)
    print("equal-weight profile means", *(f"{fixed[m]:.3f}" for m in METHODS))
    print(f"best method per profile in hindsight {ideal:.3f}, room over direct",
          f"{fixed['directFast']-ideal:.3f} us ({100*(1-ideal/fixed['directFast']):.2f}%)")


if __name__ == "__main__":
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
            raise SystemExit(0)
    else:
        logs = {key: (args.read/(key+".csv")).read_text(encoding="utf8") for key in FILES}
    report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for key, content in logs.items():
            (args.save/(key+".csv")).write_text(content, encoding="utf8", newline="\n")
