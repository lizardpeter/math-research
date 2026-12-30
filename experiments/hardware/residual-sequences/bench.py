"""Price exact residual packing from a common GPU-resident 16-bit input."""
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

from build import build

HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent/"residual-packets"/"sustained"/"check.csv"
SUITES = {"smooth": ("thin", "half", "groups", "all", "repeat"),
          "overflow": ("edges", "bytes", "wide")}
SCENES = sum(SUITES.values(), ())
SEPARATE = ("proof", "byte", "nibble")
FIRST = ("first16", "first8", "first4")
SETUP = SEPARATE+FIRST
DIRECT = ("direct", "pair", "four")
METHODS = DIRECT+SETUP
LENGTHS = (1, 2, 3, 4, 5, 6, 8, 12, 16)
LAUNCHES, ROUNDS = range(1, 6), range(5)
FILES = ("check", "stats", "setup", *SUITES)


def choices(n):
    if not n:
        return SETUP
    return tuple(m for m in METHODS if n >= {"pair": 2, "four": 4}.get(m, 1))


TRIALS = [(n, m) for n in (0, *LENGTHS) for m in choices(n)]
ANSWERS = sum(n or int(m in FIRST) for n, m in TRIALS)*131072
MAPS = sum(m in SETUP for n, m in TRIALS)


def require(flag, label):
    if not flag:
        raise ValueError(label)


def rows(raw):
    reader = csv.DictReader(io.StringIO(raw), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "header")
    for r in reader:
        require(None not in r and None not in r.values(), "missing field")
        yield r


def audit(logs):
    baseline = {r["scene"]: r for r in rows(BASELINE.read_text(encoding="utf8"))}
    records = {}
    for r in rows(logs["check"]):
        scene = r.pop("scene")
        require(scene in SCENES and scene not in records, scene)
        v = {k: int(x) for k, x in r.items()}
        ref = baseline[scene]
        require(all(v[k] == int(ref[k]) for k in ("seed", "hard", "over4", "over8"))
                and v["first_sum"] == int(ref["sum"]), "initial fixture "+scene)
        require((v["trials"], v["answers"], v["maps"]) == (len(TRIALS), ANSWERS, MAPS), scene)
        require(0 < v["sum"] <= 16*131072*64 and 0 < v["changes"] <= 15*v["hard"], scene)
        records[scene] = v
    require(set(records) == set(SCENES) and records["half"] == records["groups"], "placement control")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    return records, regs


def encode(parts):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerows(parts)
    return stream.getvalue()


def pack(streams):
    grid = {}
    for i, raw in enumerate(streams, 1):
        for r in rows(raw):
            k = r["scene"], int(r["batches"]), i, int(r["round"])
            values = grid.setdefault(k, {})
            method = r["method"]
            require(method in choices(k[1]) and method not in values, (k, method))
            values[method] = r["us"]
    require(set(grid) == set(product(SCENES, (0, *LENGTHS), LAUNCHES, ROUNDS)), "trial keys")
    logs = {}
    for label, scenes in {"setup": SCENES, **SUITES}.items():
        methods = SETUP if label == "setup" else METHODS
        table = [["scene", "batches", "launch", "round", *methods]]
        for key, data in sorted(grid.items()):
            if key[0] in scenes and (key[1] == 0) == (label == "setup"):
                require(set(data) == set(choices(key[1])), key)
                table.append([*key, *(data.get(m, "") for m in methods)])
        logs[label] = encode(table)
    return logs


def acquire(args):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        build(tmp, args.sdk.resolve())

        def run(*cmd):
            return subprocess.check_output([tmp/"sequence.exe", *cmd], cwd=tmp, text=True)

        logs = {task: run(task) for task in ("check", "stats")}
        audit(logs)
        if args.check_only:
            print("Verified", ANSWERS*len(SCENES), "answers and", MAPS*len(SCENES), "producer runs")
            return
        logs.update(pack(run("run", str(i)) for i in LAUNCHES))
        return logs


def analyze(logs):
    info, regs = audit(logs)
    data = {}
    for label, scenes in {"setup": SCENES, **SUITES}.items():
        methods = SETUP if label == "setup" else METHODS
        for r in rows(logs[label]):
            scene, n, i, j = r.pop("scene"), int(r.pop("batches")), int(r.pop("launch")), int(r.pop("round"))
            key = scene, n, i, j
            require(key not in data and scene in scenes and (n == 0) == (label == "setup"), key)
            require(set(r) == set(methods) and {m for m, v in r.items() if v} == set(choices(n)), key)
            values = {m: float(r[m]) for m in choices(n)}
            require(all(isfinite(x) and x > 0 for x in values.values()), key)
            data[key] = values
    require(set(data) == set(product(SCENES, (0, *LENGTHS), LAUNCHES, ROUNDS)), "timing grid")
    t = {}
    for s in SCENES:
        for n, m in TRIALS:
            by_launch = [median(data[s, n, i, j][m] for j in ROUNDS) for i in LAUNCHES]
            pool = sorted(data[s, n, i, j][m] for i, j in product(LAUNCHES, ROUNDS))
            t[s, n, m] = median(by_launch), pool[ceil(.95*len(pool))-1], by_launch
    return info, regs, t


def report(logs, detail):
    info, regs, t = analyze(logs)
    print("registers", regs or "unavailable")
    print("per scene", len(TRIALS)*len(LAUNCHES)*len(ROUNDS), "GPU intervals,", ANSWERS,
          "answers in the separate check run")
    print("scene batches", *METHODS, "best")
    for s in SCENES:
        print(s, "setup us", *(f"{m}={t[s, 0, m][0]:.3f}" for m in SETUP))
        if detail:
            print(info[s])
        for n in LENGTHS:
            best = min(choices(n), key=lambda m: t[s, n, m][0])
            print(s, n, *(f"{t[s, n, m][0]:.3f}" if m in choices(n) else "-" for m in METHODS), best)
            if detail:
                for m in choices(n):
                    us, tail, samples = t[s, n, m]
                    direct, _, ref = t[s, n, "direct"]
                    wins = sum(a < b for a, b in zip(samples, ref))
                    print(f"  {m} {100*(1-us/direct):+.2f}% vs direct, {wins}/5, p95 {tail:.3f}", *samples)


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
