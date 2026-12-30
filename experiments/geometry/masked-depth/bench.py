"""Inspect the masked depth results or build and time new Vulkan runs."""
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

HERE = Path(__file__).resolve().parent
SCENES = ["ramp", "near", "rough"]
MASKS = ["whole", "diagonal", "bits"]
METHODS = ["direct", "union", "split"]
SCOPE = ["first", "build8", "ready8"]
LAUNCHES = range(1, 6)
ROUNDS = range(9)


def pack(logs):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["scene", "mask", "scope", "launch", "round", *METHODS])
    for i, log in enumerate(logs, 1):
        cells = {}
        for r in csv.DictReader(io.StringIO(log)):
            k = r["scene"], r["mask"], r["scope"], i, int(r["round"])
            m = r["method"]
            cell = cells.setdefault(k, {})
            if m not in METHODS or m in cell:
                raise ValueError(("bad method", m, k))
            cell[m] = r["total_us"]
        for k in sorted(cells):
            w.writerow([*k, *(cells[k][m] for m in METHODS)])
    return out.getvalue()


def check(logs):
    records = {}
    for r in csv.DictReader(io.StringIO(logs["check"])):
        k = r["scene"], r["mask"], r["method"]
        total, resolved, partial, groups = (int(r[c]) for c in
                                           ("queries", "resolved", "partial", "groups_with_fallback"))
        if (k in records or total != 1048576 or not 0 <= partial <= resolved <= total or
                not 0 <= groups <= total//32 or (k[2] == "union" and partial)):
            raise ValueError(k)
        records[k] = resolved, partial, groups
    if set(records) != set(product(SCENES, MASKS, METHODS[1:])):
        raise ValueError("missing audit")
    for s, m in product(SCENES, MASKS):
        plain = records[s, m, "union"][0]
        split, partial, groups = records[s, m, "split"]
        if split < plain or (s == "rough" and split) or (s == "ramp" and split != 917504):
            raise ValueError("unexpected classifications")
        if s == "ramp" and m != "whole" and (plain or partial != split):
            raise ValueError("unexpected partial decisions")
        print(s, m, "union / split / partial decisions, groups left", plain, split, partial, groups)
    regs = {r["pipeline"]: int(r["value"]) for r in csv.DictReader(io.StringIO(logs["stats"]))
            if r["statistic"] == "Register Count"}
    print("Registers", regs or "unavailable")


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        sdk = args.sdk.resolve()

        def build(*args):
            subprocess.run(args, cwd=tmp, check=True)

        def shader(name, mode, algo, audit):
            build(sdk/"Bin/slangc.exe", HERE/"mask.slang", "-entry",
                  "build" if name == "build" else "query", "-target", "spirv",
                  "-profile", "sm_6_6", "-O3", f"-DMODE={mode}", f"-DALGO={algo}",
                  f"-DAUDIT={audit}", "-o", name+".spv")
            build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", name+".spv")

        for m, a, v in product(range(3), range(3), range(2)):
            if a or not v:
                shader(f"m{m}{a}{v}", m, a, v)
        shader("build", 0, 0, 0)
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk/'Include'}", HERE/"masked.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*args):
            return subprocess.check_output([tmp/"masked.exe", *args], cwd=tmp, text=True)

        logs = {k: execute(k) for k in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs["timings"] = pack(execute("run", str(7220+i)) for i in LAUNCHES)
        return logs


def read(raw):
    records = {}
    for r in csv.DictReader(io.StringIO(raw)):
        k = r["scene"], r["mask"], r["scope"], int(r["launch"]), int(r["round"])
        cell = {m: float(r[m]) for m in METHODS}
        if k in records or any(not isfinite(t) or t <= 0 for t in cell.values()):
            raise ValueError("invalid timing")
        records[k] = cell
    if set(records) != set(product(SCENES, MASKS, SCOPE, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete trials")
    return records


def report(logs, detail):
    check(logs)
    data = read(logs["timings"])
    print(len(data)*3, "trials, microseconds per sequence")
    print("scene mask scope direct union split saving vs direct, paired split wins")
    for k in product(SCENES, MASKS, SCOPE):
        launch, tails = {}, {}
        for m in METHODS:
            grouped = [[data[(*k, i, j)][m] for j in ROUNDS] for i in LAUNCHES]
            launch[m] = list(map(median, grouped))
            series = sorted(v for group in grouped for v in group)
            tails[m] = series[ceil(.95*len(series))-1]
        times = {m: median(launch[m]) for m in METHODS}
        wins = sum(a < b for a, b in zip(launch["split"], launch["direct"]))
        gain = 100*(1-times["split"]/times["direct"])
        print(*k, *(f"{times[m]:.3f}" for m in METHODS), f"{gain:+.2f}%", f"{wins}/5")
        if detail:
            for m in METHODS:
                x = launch[m]
                print(f"   {m} launch medians {min(x):.3f} to {max(x):.3f}, pooled p95 {tails[m]:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--read", type=Path, default=HERE/"results")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    if a.save and (a.save.exists() or not a.run):
        p.error("--save requires --run and a fresh directory")
    if a.run or a.check_only:
        if not a.sdk or os.name != "nt":
            p.error("use a Windows x64 MSVC developer prompt with VULKAN_SDK")
        logs = acquire(a)
        if logs is None:
            raise SystemExit(0)
    else:
        logs = {k: (a.read/(k+".csv")).read_text(encoding="utf8") for k in ("timings", "stats", "check")}
    report(logs, a.detail)
    if a.save:
        a.save.mkdir(parents=True)
        for name, content in logs.items():
            (a.save/(name+".csv")).write_text(content, encoding="utf8", newline="\n")
