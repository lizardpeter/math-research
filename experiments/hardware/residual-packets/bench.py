"""Measure exact integer depth layouts, traversal order and overflow handling."""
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

from build import build, PLAN

HERE = Path(__file__).resolve().parent
SUITES = {"regular": ("thin", "half", "groups", "all", "repeat", "small"),
          "overflow": ("edges", "bytes", "wide")}
PATHS = sum(SUITES.values(), ())
METHODS = list(PLAN)
LAUNCHES, ROUNDS = range(1, 6), range(7)
FILES = ("check", "stats", *SUITES)


def rows(raw):
    for r in csv.DictReader(io.StringIO(raw), strict=True):
        if None in r or None in r.values():
            raise ValueError("columns")
        yield r


def audit(logs):
    counts = {}
    seeds = dict(thin=71171, half=97381, groups=97381, all_=71171,
                 repeat=61757, small=61757, edges=31103, bytes=31103, wide=31103)
    for row in rows(logs["check"]):
        name = row.pop("scene")
        z = {k: int(v) for k, v in row.items()}
        w, a, b = z["width"], z["wide_groups"], z["mixed_groups"]
        hard = {"thin": 16384, "all": 131072}.get(name, 65536)
        wide = {"edges": (8192, 4096), "bytes": (65536, 0), "wide": (65536, 65536)}.get(name, (0, 0))
        if (name in counts or z["seed"] != seeds[name if name != "all" else "all_"]
                or z["tiles"] != (2048 if name == "small" else 131072)
                or z["hard"] != hard or (z["over4"], z["over8"]) != wide
                or w <= 0 or min(z.values()) < 0 or sum(z[k] for k in ("empty", "partial", "full"))*w != 131072
                or not z["full"]*w+z["partial"] <= hard <= z["full"]*w+z["partial"]*(w-1)
                or not (0 <= b <= a <= z["partial"]+z["full"] and a <= wide[0] <= w*a)
                or not 0 < z["sum"] < 131072*64):
            raise ValueError(("audit", name, z))
        counts[name] = z
    if set(counts) != set(PATHS) or counts["half"]["sum"] != counts["groups"]["sum"]:
        raise ValueError("coverage mismatch")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("registers", regs or "unavailable")
    return counts


def pack(streams):
    data = {}
    for i, stream in enumerate(streams, 1):
        for row in rows(stream):
            key = row["scene"], i, int(row["round"])
            dest = data.setdefault(key, {})
            method = row["method"]
            if method in dest or method not in METHODS:
                raise ValueError(("duplicate or unknown method", key))
            dest[method] = row["us"]
    if set(data) != set(product(PATHS, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete measurements")
    logs = {}
    for label, paths in SUITES.items():
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene", "launch", "round", *METHODS])
        for k, row in sorted(data.items()):
            if k[0] in paths:
                writer.writerow([*k, *(row[m] for m in METHODS)])
        logs[label] = stream.getvalue()
    return logs


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        build(tmp, args.sdk.resolve())

        def run(*cmd):
            return subprocess.check_output([tmp/"pack.exe", *cmd], cwd=tmp, text=True)

        logs = {task: run(task) for task in ("check", "stats")}
        audit(logs)
        if args.check_only:
            return None
        task = "sustained" if args.sustained else "run"
        logs.update(pack(run(task, str(i)) for i in LAUNCHES))
        return logs


def timings(logs):
    data = {}
    for label, paths in SUITES.items():
        for row in rows(logs[label]):
            key = row["scene"], int(row["launch"]), int(row["round"])
            values = {m: float(row[m]) for m in METHODS}
            if key in data or key[0] not in paths or any(not isfinite(t) or t <= 0 for t in values.values()):
                raise ValueError(("invalid time", key))
            data[key] = values
    if set(data) != set(product(PATHS, LAUNCHES, ROUNDS)):
        raise ValueError("missing timings")
    return data


def summarize(logs):
    counts, times = audit(logs), timings(logs)
    by_launch = {(n, i, m): median(times[n, i, r][m] for r in ROUNDS)
                 for n, i, m in product(PATHS, LAUNCHES, METHODS)}
    summary = {(n, m): median(by_launch[n, i, m] for i in LAUNCHES)
               for n, m in product(PATHS, METHODS)}
    return counts, times, by_launch, summary


def report(logs, detail):
    info, times, launches, t = summarize(logs)
    print(len(times)*len(METHODS), "GPU intervals. Columns in us", *METHODS)
    for n in PATHS:
        direct = min((m for m in METHODS if m.startswith("direct")), key=lambda m: t[n, m])
        best = min(METHODS, key=lambda m: t[n, m])
        print(n, *(f"{t[n, m]:.3f}" for m in METHODS), "best", best, "control", direct)
        if detail:
            print(info[n])
            for m in METHODS:
                wins = sum(launches[n, i, m] < launches[n, i, direct] for i in LAUNCHES)
                pool = sorted(times[n, i, r][m] for i, r in product(LAUNCHES, ROUNDS))
                print(f"  {m} {100*(1-t[n, m]/t[n, direct]):+.2f}% vs {direct}, {wins}/5, "
                      f"p95 {pool[ceil(.95*len(pool))-1]:.3f}", *(launches[n, i, m] for i in LAUNCHES))
    print("sums", *(f"{sum(t[n, m] for n in PATHS):.3f}" for m in METHODS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--read", type=Path)
    parser.add_argument("--sustained", action="store_true", help="condition each input with 1024 direct passes")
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
        def load(folder):
            return {key: (folder/(key+".csv")).read_text(encoding="utf8") for key in FILES}
        if not args.read and not args.sustained:
            print("Short warmup")
            short = load(HERE/"results")
            report(short, args.detail)
            print("Additional 1024 direct passes")
            logs = load(HERE/"sustained")
            if logs["check"] != short["check"]:
                raise ValueError("different workload")
        else:
            logs = load(args.read or HERE/"sustained")
    report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for key, content in logs.items():
            (args.save/(key+".csv")).write_text(content, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
