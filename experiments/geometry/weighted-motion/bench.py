"""Inspect the weighted dynamic depth results or build and time new Vulkan runs."""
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
SURFACES = ["ramp", "mixed", "rough"]
MOTIONS = ["still", "slow", "fast"]
METHODS = ["direct", "directU", "prefix", "prefixU", "bits", "bitsU", "cache", "cacheU"]
SCOPE = ["first", "build8", "ready8"]
LAUNCHES = range(1, 6)
ROUNDS = range(9)


def pack(logs):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["surface", "motion", "scope", "launch", "round", *METHODS])
    for i, log in enumerate(logs, 1):
        cells = {}
        for r in csv.DictReader(io.StringIO(log)):
            k = r["surface"], r["motion"], r["scope"], i, int(r["round"])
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
    total, dynamic = 1048576, 917504
    for row in csv.DictReader(io.StringIO(logs["check"])):
        k = row["surface"], row["motion"], row["method"]
        values = tuple(int(row[c]) for c in ("resolved", "partial", "groups", "overlap",
                                              "enter", "leave", "invalidations", "conservative", "hits"))
        solved, partial, groups, overlap, add, removed, invalid, redundant, hits = values
        if (k in records or int(row["queries"]) != total or not 0 <= partial <= solved <= total or
                not 0 < overlap <= total or not 0 <= groups <= total//32 or
                not groups <= total-solved <= 32*groups or not 0 <= redundant <= invalid <= dynamic or
                not 0 <= add <= invalid or not 0 <= removed <= invalid or
                hits != (dynamic-invalid if k[2] == "cache" else 0) or
                ((k[1] == "still") != (invalid == 0)) or (k[1] != "still" and min(add, removed) == 0)):
            raise ValueError(k)
        records[k] = values
    if set(records) != set(product(SURFACES, MOTIONS, METHODS[2::2])):
        raise ValueError("incomplete audit")
    for s, m in product(SURFACES, MOTIONS):
        proof = records[s, m, "prefix"]
        if any(records[s, m, z][:-1] != proof[:-1] for z in METHODS[4::2]):
            raise ValueError("methods disagree")
        if any(records[a, m, "prefix"][3:-1] != proof[3:-1] for a in SURFACES):
            raise ValueError("projection mismatch")
        print(s, m, "resolved, partial, groups, overlaps, enter, leave, invalid, extra, hits",
              *records[s, m, "cache"])
    regs = {r["pipeline"]: int(r["value"]) for r in csv.DictReader(io.StringIO(logs["stats"]))
            if r["statistic"] == "Register Count"}
    print("Registers", regs or "unavailable")


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        sdk = args.sdk.resolve()

        def build(*args):
            subprocess.run(args, cwd=tmp, check=True)

        def shader(name, unroll, algo, audit):
            build(sdk/"Bin/slangc.exe", HERE/"weights.slang", "-entry",
                  "build" if name == "build" else "query", "-target", "spirv",
                  "-profile", "sm_6_6", "-O3", f"-DUNROLL={unroll}", f"-DALGO={algo}",
                  f"-DAUDIT={audit}", "-o", name+".spv")
            build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", name+".spv")

        for i, name in enumerate(METHODS):
            shader(name, i % 2, i//2, 0)
            if i >= 2 and i % 2 == 0:
                shader(name+"Check", 0, i//2, 1)
        shader("build", 0, 0, 0)
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk/'Include'}", HERE/"weighted.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*args):
            out = subprocess.check_output([tmp/"weighted.exe", *args], cwd=tmp, text=True)
            if any(x in out for x in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(out[:1500])
            return out

        logs = {k: execute(k) for k in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs["timings"] = pack(execute("run", str(25810+i)) for i in LAUNCHES)
        return logs


def read(raw):
    records = {}
    for r in csv.DictReader(io.StringIO(raw)):
        k = r["surface"], r["motion"], r["scope"], int(r["launch"]), int(r["round"])
        cell = {m: float(r[m]) for m in METHODS}
        if k in records or any(not isfinite(t) or t <= 0 for t in cell.values()):
            raise ValueError("invalid timing")
        records[k] = cell
    if set(records) != set(product(SURFACES, MOTIONS, SCOPE, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete trials")
    return records


def report(logs, detail):
    check(logs)
    data = read(logs["timings"])
    print(len(data)*len(METHODS), "trials, microseconds per sequence")
    print("surface motion scope", *METHODS, "best direct, best proof, saving and launch wins")
    for k in product(SURFACES, MOTIONS, SCOPE):
        launch, tails = {}, {}
        for m in METHODS:
            grouped = [[data[(*k, i, j)][m] for j in ROUNDS] for i in LAUNCHES]
            launch[m] = list(map(median, grouped))
            series = sorted(v for group in grouped for v in group)
            tails[m] = series[ceil(.95*len(series))-1]
        times = {m: median(launch[m]) for m in METHODS}
        base = min(METHODS[:2], key=times.get)
        choice = min(METHODS[2:], key=times.get)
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
