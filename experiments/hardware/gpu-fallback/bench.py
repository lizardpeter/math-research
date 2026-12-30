"""Inspect the subgroup fallback results or build and time new Vulkan runs."""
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
SCENES = ["zero", "tail", "oneEach", "oneRandom", "fourEach", "fourRandom", "fourBlocks",
          "half", "halfBlocks", "full", "small", "smallHalf"]
HARD = (0, 37, 4096, 4096, 16384, 16384, 16384, 65536, 65536, 131072, 16384, 65536)
METHODS = ["direct", "branch", "local8", "local32", "queue1", "queue8", "queue32"]
GROUPS = ["64", "128", "256"]
LAUNCHES = range(1, 6)
ROUNDS = range(9)
TRANSFER = False


def transfer():
    global GROUPS, METHODS, TRANSFER
    GROUPS = ["128"]
    METHODS = ["direct", "branch", "search", "local8", "local32", "hybrid"]
    TRANSFER = True


def pack(logs):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["scene", "group", "launch", "round", *METHODS])
    for i, log in enumerate(logs, 1):
        cells = {}
        for r in csv.DictReader(io.StringIO(log)):
            k = r["scene"], r["group"], i, int(r["round"])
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
    for row in csv.DictReader(io.StringIO(logs["check"])):
        key = row["scene"], row["group"]
        vals = tuple(int(row[x]) for x in ("tiles", "seed", "hard", "width", "empty", "one",
                                            "two_to_four", "five_to_31", "full"))
        n, seed, hard, width, empty, one, few, some, full = vals
        if (key in records or hard != HARD[SCENES.index(key[0])] or width != 32 or
                n != (2048 if key[0].startswith("small") else 131072) or min(vals) < 0 or
                empty+one+few+some+full != 4096 or not
                one+2*few+5*some+32*full <= hard <= one+4*few+31*some+32*full):
            raise ValueError(key)
        records[key] = vals
    if set(records) != set(product(SCENES, GROUPS)):
        raise ValueError("incomplete diagnostic")
    print("scene hard width empty one two_to_four five_to_31 full")
    for s in SCENES:
        if len({records[s, g] for g in GROUPS}) != 1:
            raise ValueError("subgroup mismatch")
        print(s, *records[s, "128"][2:])
    regs = {r["pipeline"]: int(r["value"]) for r in csv.DictReader(io.StringIO(logs["stats"]))
            if r["statistic"] == "Register Count"}
    print("Registers", regs or "unavailable")


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        sdk = args.sdk.resolve()

        def build(*args):
            subprocess.run(args, cwd=tmp, check=True)

        def shader(name, group, path, lanes, entry="mainPass"):
            build(sdk/"Bin/slangc.exe", HERE/"lanes.slang", "-entry", entry, "-target", "spirv",
                  "-profile", "sm_6_6", "-O3", f"-DPATH={path}", f"-DGROUP={group}",
                  f"-DLANES={lanes}", "-o", name+".spv")
            build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", name+".spv")

        for group in GROUPS:
            shader("inspect"+group, group, 9, 1)
            for m in METHODS:
                if m == "search":
                    build(sdk/"Bin/slangc.exe", HERE.parent/"layout-search"/"search.slang",
                          "-entry", "candidate", "-target", "spirv", "-profile", "sm_6_6", "-O3",
                          "-DWIDTH=8", "-DLOAD=4", "-DACC=1", "-DROWS=2", "-DPROOF=1",
                          "-DGROUP=128", "-o", m+group+".spv")
                    build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", m+group+".spv")
                    continue
                i = ["direct", "branch", "local8", "local32", "queue1", "queue8", "queue32",
                     "search", "hybrid"].index(m)
                lanes = (1, 1, 8, 32, 1, 8, 32, 1, 1)[i]
                shader(m+group, group, i, lanes)
                if 4 <= i <= 6:
                    shader(m+group+"Work", group, i, lanes, "consume")
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/DTRANSFER={int(TRANSFER)}", f"/I{sdk/'Include'}", HERE/"lanes.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*args):
            out = subprocess.check_output([tmp/"lanes.exe", *args], cwd=tmp, text=True)
            if any(x in out for x in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(out[:1500])
            return out

        logs = {k: execute(k) for k in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs["timings"] = pack(execute("run", str((29510 if TRANSFER else 28510)+i)) for i in LAUNCHES)
        return logs


def read(raw):
    records = {}
    for r in csv.DictReader(io.StringIO(raw)):
        k = r["scene"], r["group"], int(r["launch"]), int(r["round"])
        cell = {m: float(r[m]) for m in METHODS}
        if k in records or any(not isfinite(t) or t <= 0 for t in cell.values()):
            raise ValueError("invalid timing")
        records[k] = cell
    if set(records) != set(product(SCENES, GROUPS, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete trials")
    return records


def report(logs, detail):
    check(logs)
    data = read(logs["timings"])
    print(len(data)*len(METHODS), "timings in microseconds")
    print("scene group", *METHODS, "best fixed control, fastest local or queue, gain, launch wins")
    avg = {(m, g): [] for m in METHODS for g in GROUPS}
    for s, g in product(SCENES, GROUPS):
        launch, tails = {}, {}
        for m in METHODS:
            grouped = [[data[s, g, i, j][m] for j in ROUNDS] for i in LAUNCHES]
            launch[m] = list(map(median, grouped))
            series = sorted(v for group in grouped for v in group)
            tails[m] = series[ceil(.95*len(series))-1]
        times = {m: median(launch[m]) for m in METHODS}
        for m in METHODS:
            avg[m, g].append(times[m])
        split = 3 if TRANSFER else 2
        base = min(METHODS[:split], key=times.get)
        choice = min(METHODS[split:], key=times.get)
        wins = sum(a < b for a, b in zip(launch[choice], launch[base]))
        gain = 100*(1-times[choice]/times[base])
        print(s, g, *(f"{times[m]:.3f}" for m in METHODS), base, choice, f"{gain:+.2f}%", f"{wins}/5")
        if detail:
            for m in METHODS:
                x = launch[m]
                print(f"   {m} launch medians {min(x):.3f} to {max(x):.3f}, pooled p95 {tails[m]:.3f}")
    print("Equal weighting of all fixtures")
    for g in GROUPS:
        print(g, *(f"{sum(avg[m,g])/len(SCENES):.3f}" for m in METHODS))


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--read", type=Path, default=HERE/("stress" if TRANSFER else "results"))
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


if __name__ == "__main__":
    main()
