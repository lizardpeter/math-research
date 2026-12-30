"""Inspect the receiver plane results or build and time new Vulkan runs."""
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
SCENES = ["badOrigin", "badEdges", "single", "fiveSpikes", "cluster", "drift", "jump", "patches", "rough"]
METHODS = ["direct", "corner", "packed", "median", "choose", "five", "least", "anchor"]
SCOPE = ["first", "build8"]
LAUNCHES = range(1, 6)
ROUNDS = range(9)


def pack(logs):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["scene", "scope", "launch", "round", *METHODS])
    for i, log in enumerate(logs, 1):
        cells = {}
        for r in csv.DictReader(io.StringIO(log)):
            k = r["scene"], r["scope"], i, int(r["round"])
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
    total = 1048576
    for row in csv.DictReader(io.StringIO(logs["check"])):
        key = row["scene"], row["method"]
        vals = tuple(int(row[x]) for x in ("uniform", "solved", "first_uniform", "first_solved",
                                           "equal_slope", "equal_uniform", "groups"))
        possible, solved, initial, first, same, certain, groups = vals
        if (key in records or not 0 <= first <= initial <= 131072 or
                not 0 <= solved-first <= possible-initial <= total-131072 or
                not 131072 <= same <= total or not initial <= certain <= min(same, possible) or
                not 0 <= groups <= 32768 or not groups <= total-solved <= 32*groups or
                (key[1] == "anchor" and (first != initial or solved < certain))):
            raise ValueError(key)
        records[key] = vals
    if set(records) != set(product(SCENES, METHODS[1:])):
        raise ValueError("missing decisions")
    for s in SCENES:
        values = [records[s, m] for m in METHODS[1:]]
        if len({(v[0], v[2], v[4], v[5]) for v in values}) != 1:
            raise ValueError("different inputs")
        v = values[-1]
        print(s, "uniform/equal/first", v[0], v[4], v[2], "solved", *(a[1] for a in values))
    regs = {r["pipeline"]: int(r["value"]) for r in csv.DictReader(io.StringIO(logs["stats"]))
            if r["statistic"] == "Register Count"}
    print("Registers", regs or "unavailable")


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        sdk = args.sdk.resolve()

        def build(*args):
            subprocess.run(args, cwd=tmp, check=True)

        def shader(name, mode, entry="query", fit=0, audit=0):
            build(sdk/"Bin/slangc.exe", HERE/"fit.slang", "-entry", entry, "-target", "spirv",
                  "-profile", "sm_6_6", "-O3", f"-DMODE={mode}", f"-DFIT={fit}",
                  f"-DAUDIT={audit}", "-o", name+".spv")
            build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", name+".spv")

        shader("direct", 0)
        for name, mode in (("plane", 2), ("packed", 4)):
            shader(name, mode)
            shader(name+"Check", mode, audit=1)
        for i, name in enumerate(METHODS[1:], 1):
            if i <= 3:
                shader(name+"Build", 2*i, "build", i)
            else:
                shader(name+"Build", 2, "construct", i)
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk/'Include'}", HERE/"fit.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*args):
            out = subprocess.check_output([tmp/"fit.exe", *args], cwd=tmp, text=True)
            if any(x in out for x in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(out[:1500])
            return out

        logs = {k: execute(k) for k in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs["timings"] = pack(execute("run", str(27500+i)) for i in LAUNCHES)
        return logs


def read(raw):
    records = {}
    for r in csv.DictReader(io.StringIO(raw)):
        k = r["scene"], r["scope"], int(r["launch"]), int(r["round"])
        cell = {m: float(r[m]) for m in METHODS}
        if k in records or any(not isfinite(t) or t <= 0 for t in cell.values()):
            raise ValueError("invalid timing")
        records[k] = cell
    if set(records) != set(product(SCENES, SCOPE, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete trials")
    return records


def report(logs, detail):
    check(logs)
    data = read(logs["timings"])
    print(len(data)*len(METHODS), "trials, microseconds per sequence")
    print("scene scope", *METHODS, "best direct, best proof, saving and launch wins")
    for k in product(SCENES, SCOPE):
        launch, tails = {}, {}
        for m in METHODS:
            grouped = [[data[(*k, i, j)][m] for j in ROUNDS] for i in LAUNCHES]
            launch[m] = list(map(median, grouped))
            series = sorted(v for group in grouped for v in group)
            tails[m] = series[ceil(.95*len(series))-1]
        times = {m: median(launch[m]) for m in METHODS}
        base = "direct"
        choice = min(METHODS[1:], key=times.get)
        wins = sum(a < b for a, b in zip(launch[choice], launch[base]))
        gain = 100*(1-times[choice]/times[base])
        print(*k, *(f"{times[m]:.3f}" for m in METHODS), base, choice, f"{gain:+.2f}%", f"{wins}/5")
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
