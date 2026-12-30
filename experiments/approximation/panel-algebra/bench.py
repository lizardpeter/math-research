"""Select a full-rate panel shader from training fixtures and test on a separate suite."""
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
import time

import build
import fit

HERE = Path(__file__).resolve().parent
TRAIN = ("smooth0", "smooth4", "ripples1", "steps3")
TEST = ("patch7", "spin2", "rings3", "cross7", "spikes5", "wipe6")
SCENES = TRAIN+TEST
LAUNCHES = range(1, 6)
ROUNDS = range(9)
FILES = ("compile", "quality", "stats", "times", "cost")
BASE = "directUnroll"
# Absolute linear-channel limits. Choose only from methods meeting all three.
LIMITS = {"peak_diffuse": 2e-7, "peak_rgb": 2e-5, "delta_gloss": 0.0}


def rows(raw):
    return csv.DictReader(io.StringIO(raw))


def validate(logs):
    binaries = list(rows(logs["compile"]))
    if [r["shader"] for r in binaries] != list(build.MENU):
        raise ValueError("incomplete menu")
    unique = {}
    for r in binaries:
        if tuple(int(r[k]) for k in ("form", "project", "fit", "expand")) != build.MENU[r["shader"]]:
            raise ValueError("configuration mismatch")
        unique.setdefault(r["normalized_sha256"], r["shader"])
    methods = list(unique.values())
    print(len(binaries), "compiled,", len(methods), "distinct normalized binaries")
    quality = {}
    for r in rows(logs["quality"]):
        k = r["scene"]+r["phase"], r["method"]
        errors = {c: float(r[c]) for c in (*LIMITS, "rms_diffuse", "delta_gpu")}
        if (k in quality or any(not 0 <= v < .001 for v in errors.values())
                or not 0 <= float(r["min_z"]) <= float(r["max_z"]) <= .081):
            raise ValueError(k)
        quality[k] = errors
    if set(quality) != set(product(SCENES, methods)):
        raise ValueError("missing shader checks")
    print("sampled 1-cos range", min(float(r["min_z"]) for r in rows(logs["quality"])),
          max(float(r["max_z"]) for r in rows(logs["quality"])))
    return methods, quality


def pack(samples, methods):
    records = {}
    for i, log in enumerate(samples, 1):
        for r in rows(log):
            k = r["scene"]+r["phase"], i, int(r["round"])
            m = r["method"]
            row = records.setdefault(k, {})
            if m in row or m not in methods:
                raise ValueError(k)
            row[m] = r["us"]
    if set(records) != set(product(SCENES, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete trials")
    return build.table(["scene", "launch", "round", *methods],
                       [[*k, *(records[k][m] for m in methods)] for k in sorted(records)])


def acquire(args):
    fit.verify()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        compiled, seconds = build.prepare(tmp, args.sdk.resolve())

        def execute(*cmd):
            return subprocess.check_output([tmp/"test.exe", *cmd], cwd=tmp, text=True)

        start = time.perf_counter()
        logs = {"compile": compiled, "quality": execute("check"), "stats": execute("stats")}
        audited = time.perf_counter()-start
        methods, _ = validate(logs)
        if args.check_only:
            return None
        start = time.perf_counter()
        logs["times"] = pack((execute("run", str(6990+i)) for i in LAUNCHES), methods)
        logs["cost"] = build.table(["stage", "wall_seconds"],
                                   [("shader_build_and_inspect", round(seconds, 5)),
                                    ("check_and_stats", round(audited, 5)),
                                    ("timings_and_pack", round(time.perf_counter()-start, 5))])
        return logs


def report(logs, detail):
    methods, checks = validate(logs)
    records = {}
    for r in rows(logs["times"]):
        k = r["scene"], int(r["launch"]), int(r["round"])
        cell = {m: float(r[m]) for m in methods}
        if k in records or any(not isfinite(v) or v <= 0 for v in cell.values()):
            raise ValueError(k)
        records[k] = cell
    if set(records) != set(product(SCENES, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete archive")
    print(len(records)*len(methods), "timed dispatches")
    for r in rows(logs["cost"]):
        print(r["stage"], float(r["wall_seconds"]), "s")
    stats = {(r["pipeline"][:-1], r["statistic"]): int(r["value"])
             for r in rows(logs["stats"]) if r["executable"] == "0"
             and r["statistic"] in ("Register Count", "Binary Size", "Stack Size")}

    def per_launch(scene, m):
        return [median(records[scene, i, r][m] for r in ROUNDS) for i in LAUNCHES]

    times = {(s, m): median(per_launch(s, m)) for s, m in product(SCENES, methods)}

    def peak(m, group, c):
        return max(checks[s, m][c] for s in group)

    def average(m, group):
        return mean(times[s, m] for s in group)

    def safe(m, group):
        return all(peak(m, group, c) <= limit for c, limit in LIMITS.items())

    passing = [m for m in methods if safe(m, TRAIN)]
    selected = min(passing, key=lambda m: average(m, TRAIN))
    print("passed training", len(passing), "selected", selected,
          "accepted on held-out", safe(selected, TEST))
    if not safe(selected, TEST):
        print("Frozen candidate failed validation. Fall back to the direct shader.")
    print("best held-out in hindsight", min((m for m in methods if safe(m, TEST)),
                                          key=lambda m: average(m, TEST)))
    print("fastest ignoring limits", min(methods, key=lambda m: average(m, TRAIN)))
    print("method train_us test_us test/baseline saving registers native_bytes peakDiffuse peakRGB")
    for m in sorted(methods, key=lambda m: average(m, TRAIN)):
        if detail or m in (BASE, "directLoop", selected):
            print(m, f"{average(m, TRAIN):.3f}", f"{average(m, TEST):.3f}",
                  f"{100*(1-average(m, TEST)/average(BASE, TEST)):+.2f}%",
                  stats.get((m, "Register Count"), "-"), stats.get((m, "Binary Size"), "-"),
                  f"{peak(m, SCENES, 'peak_diffuse'):.6g}", f"{peak(m, SCENES, 'peak_rgb'):.6g}")
    for s in TEST:
        cases = sorted(records[s, i, r][selected] for i, r in product(LAUNCHES, ROUNDS))
        wins = sum(a < b for a, b in zip(per_launch(s, selected), per_launch(s, BASE)))
        print(s, "base", times[s, BASE], "chosen", times[s, selected],
              "chosen p95", cases[ceil(.95*len(cases))-1], "wins", wins, "/5")
    for m in (BASE, selected):
        grouped = [mean(median(records[s, i, r][m] for r in ROUNDS) for s in TEST) for i in LAUNCHES]
        print(m, "held launch means", *(f"{v:.3f}" for v in grouped),
              "largest delta vs GPU control", peak(m, SCENES, "delta_gpu"),
              "gloss", peak(m, SCENES, "delta_gloss"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--read", type=Path, default=HERE/"results")
    p.add_argument("--save", type=Path)
    p.add_argument("--detail", action="store_true")
    args = p.parse_args()
    if args.save and (args.save.exists() or not args.run):
        p.error("use --save with --run and a fresh directory")
    if args.run or args.check_only:
        if not args.sdk or os.name != "nt":
            p.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        logs = acquire(args)
        if logs is None:
            raise SystemExit(0)
    else:
        logs = {f: (args.read/(f+".csv")).read_text(encoding="utf8") for f in FILES}
    report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for name, content in logs.items():
            (args.save/(name+".csv")).write_text(content, encoding="utf-8", newline="\n")
