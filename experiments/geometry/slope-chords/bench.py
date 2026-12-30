"""Inspect two-direction shadow results or build and time new Vulkan runs."""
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
SCENES = ["steady", "oldFlip", "flip", "jump", "blip", "thirdAxis", "midpoint", "three", "oblique", "independent", "drift", "patches", "rough", "limits", "fraction"]
METHODS = ["direct", "five", "choose", "fused", "refresh", "uniform", "delay", "pair", "chord", "fan", "small", "densePair", "denseChord", "denseFan", "rounded"]
SCOPE = ["1", "2", "4", "8"]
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
    n = 131072
    for row in csv.DictReader(io.StringIO(logs["check"])):
        k = row["scene"], row["method"], int(row["batch"])
        seq = tuple(int(row[f]) for f in ("first", "second", "combined", "updated", "mixed"))
        first, second, combined, written, mixed = seq
        solved = first + second + combined
        if (k in records or min(seq) < 0 or solved+written > n or solved+mixed > n or
                (not k[2] and written != n) or (k[2] and k[1] == "fused" and written) or
                (k[1] in METHODS[3:7]+["small"] and second) or
                (k[1] not in ("chord", "fan", "denseChord", "denseFan", "rounded") and combined)):
            raise ValueError(k)
        records[k] = seq
    if set(records) != set(product(SCENES, METHODS[3:], range(8))):
        raise ValueError("missing decisions")
    for s in SCENES:
        for t in range(8):
            if len({records[s, m, t][4] for m in METHODS[3:]}) != 1:
                raise ValueError("different input")
            for a, b in zip(("refresh", "pair", "chord", "fan"), METHODS[10:14], strict=True):
                if records[s, a, t] != records[s, b, t]:
                    raise ValueError(("packing changed the trace", s, a, b, t))
        for m in METHODS[3:]:
            values = [records[s, m, t] for t in range(8)]
            print(s, m, "first second blended updates-after-initial mixed",
                  *(sum(row[j] for row in values[int(j == 3):]) for j in range(5)))
    for t in (2, 4, 6):
        if (records["midpoint", "chord", t][2] != n or records["thirdAxis", "fan", t][2] != n
                or records["thirdAxis", "chord", t][2] != 0
                or records["fraction", "denseFan", t][2] != 0 or records["fraction", "rounded", t][2] != n):
            raise ValueError("interior proof control")
    controls = {"stable": "steady", "alternate": "oldFlip", "rough": "rough",
                "patches": "patches", "drift": "drift"}
    replayed = set()
    with (HERE.parent/"refresh-on-fallback/results/check.csv").open(encoding="utf8") as source:
        for row in csv.DictReader(source):
            if row["scene"] not in controls or row["method"] not in ("fused", "refresh", "uniform"):
                continue
            key = controls[row["scene"]], row["method"], int(row["batch"])
            first, _, _, updated, mixed = records[key]
            if (first, updated, mixed) != tuple(int(row[k]) for k in ("solved", "updated", "mixed")):
                raise ValueError(("replay", key))
            replayed.add(key)
    if len(replayed) != 120:
        raise ValueError("missing controls")
    regs = {r["pipeline"]: int(r["value"]) for r in csv.DictReader(io.StringIO(logs["stats"]))
            if r["statistic"] == "Register Count"}
    print("Registers", regs or "unavailable")


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        sdk = args.sdk.resolve()

        def build(*args):
            subprocess.run(args, cwd=tmp, check=True)

        def shader(name, entry, mode=2, fit=7, policy=0, audit=0, first=0, packed=0):
            build(sdk/"Bin/slangc.exe", HERE/"slopes.slang", "-entry", entry, "-target", "spirv",
                  "-profile", "sm_6_6", "-O3", f"-DMODE={mode}", f"-DFIT={fit}",
                  f"-DFIRST={first}", f"-DPACKED={packed}", f"-DPOLICY={policy}", f"-DAUDIT={audit}", "-o", name+".spv")
            build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", name+".spv")

        shader("direct", "query", mode=0)
        shader("query", "query")
        shader("five", "construct", fit=5)
        shader("choose", "construct", fit=4)
        for audit in (0, 1):
            ext = "Check" if audit else ""
            for prefix, compact in (("wide", 0), ("small", 1)):
                for suffix, mode in (("One", 0), ("Two", 4)):
                    shader(prefix+suffix+ext, "history", policy=mode, audit=audit, first=1, packed=compact)
            for m, mode in zip(METHODS[3:], [0, 1, 2, 3, 4, 5, 6, 1, 4, 5, 6, 7], strict=True):
                shader(m+ext, "history", policy=mode, audit=audit, packed=int(m in METHODS[10:]))
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk/'Include'}", HERE/"slopes.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*args):
            out = subprocess.check_output([tmp/"slopes.exe", *args], cwd=tmp, text=True)
            if any(x in out for x in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(out[:1500])
            return out

        logs = {k: execute(k) for k in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs["timings"] = pack(execute("run", str(34771+i)) for i in LAUNCHES)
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
