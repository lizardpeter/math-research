"""Compare incremental GPU shadow updates with direct filtering and full rebuilds."""
import argparse
import csv
import io
from itertools import product
from math import isfinite, ceil
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SCENES = ["ramp", "rough"]
LAYOUTS = ["bands", "scattered"]
PERCENT = [0, 1, 5, 25, 50, 100]
SCOPE = ["steady", "cold"]
LAUNCHES = range(1, 6)
ROUNDS = range(7)
METHODS = ["direct", "fuseDirect", "rebuild", "repair", "updateBoth", "fuseProof"]
PROGRAMS = ["updateMap", "rebuild", "repair", "updateBoth", "fuseDirect", "fuseProof", "direct", "proof"]


LIMITS = list(range(50, 101, 5))
FINALISTS = ["fuseDirect", "fuseProof"]


def pack(runs, methods=METHODS):
    output = io.StringIO()
    w = csv.writer(output, lineterminator="\n")
    w.writerow(["scene", "layout", "percent", "scope", "launch", "round", *methods])
    for launch, raw in enumerate(runs, 1):
        rows = {}
        for r in csv.DictReader(io.StringIO(raw)):
            k = r["scene"], r["layout"], int(r["percent"]), r["scope"], launch, int(r["round"])
            m = r["method"]
            cell = rows.setdefault(k, {})
            if m not in methods or m in cell:
                raise ValueError("unexpected or duplicate method")
            cell[m] = r["total_us"]
        for k in sorted(rows):
            w.writerow([*k, *(rows[k][m] for m in methods)])
    return output.getvalue()


def acquire(args):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        sdk = args.sdk.resolve()

        def build(*args):
            subprocess.run(args, cwd=tmp, check=True)

        for m in PROGRAMS:
            src = HERE / "update.slang"
            flags = []
            entry = m
            if m in ("direct", "proof"):
                src = HERE.parent / "layout-search" / "search.slang"
                entry = "candidate"
                proof = int(m == "proof")
                flags = ["-DWIDTH=8", "-DLOAD=4", "-DGROUP=128", f"-DPROOF={proof}",
                         f"-DROWS={1+proof}", f"-DACC={4-3*proof}"]
            build(sdk / "Bin/slangc.exe", src, "-entry", entry, "-target", "spirv",
                  "-profile", "sm_6_6", "-O3", *flags, "-o", m+".spv")
            build(sdk / "Bin/spirv-val.exe", "--target-env", "vulkan1.2", m+".spv")
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk/'Include'}", HERE/"frames.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*argv):
            return subprocess.check_output([tmp/"frames.exe", *argv], cwd=tmp, text=True)

        logs = {k: execute(mode) for k, mode in (("audit", "check"), ("stats", "stats"))}
        logs["limits-audit"] = execute("limitsCheck")
        check(logs)
        if args.check_only:
            return None
        logs["timings"] = pack(execute("run", str(9580+i)) for i in LAUNCHES)
        logs["limits"] = pack((execute("limits", str(17820+i)) for i in LAUNCHES), FINALISTS)
        return logs


def check_stream(raw, scenes, fractions):
    seen = set()
    for r in csv.DictReader(io.StringIO(raw)):
        s, layout, pct, b = r["scene"], r["layout"], int(r["percent"]), int(r["batch"])
        k = s, layout, pct, b
        expected = (65536*pct+50)//100 if b else 0
        dirty = int(r["groups_with_updates"])
        if (k in seen or int(r["added"]) != expected or int(r["removed"]) != expected
                or int(r["unresolved"]) != (16384 if s == "ramp" else 131072)
                or not 0 <= dirty <= 4096 or (not b and dirty != 4096)
                or (b and not pct and dirty != 0)):
            raise ValueError(k)
        seen.add(k)
    if seen != set(product(scenes, LAYOUTS, fractions, range(8))):
        raise ValueError("incomplete correctness run")
    print("Verified", len(seen), "fixture batches")


def check(logs):
    check_stream(logs["audit"], SCENES, PERCENT)
    check_stream(logs["limits-audit"], ["ramp"], LIMITS)
    regs = {r["pipeline"]: int(r["value"]) for r in csv.DictReader(io.StringIO(logs["stats"]))
            if r["statistic"] == "Register Count"}
    print("Driver register counts", regs or "unavailable")


def load(log, methods=METHODS, scenes=SCENES, fractions=PERCENT):
    data = {}
    for r in csv.DictReader(io.StringIO(log)):
        k = r["scene"], r["layout"], int(r["percent"]), r["scope"], int(r["launch"]), int(r["round"])
        times = {m: float(r[m]) for m in methods}
        if k in data or not all(isfinite(x) and x > 0 for x in times.values()):
            raise ValueError(k)
        data[k] = times
    if set(data) != set(product(scenes, LAYOUTS, fractions, SCOPE, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete trials")
    return data


def summarize(data, k, methods=METHODS):
    medians, launches, tails = {}, {}, {}
    for m in methods:
        cells = [[data[(*k, i, j)][m] for j in ROUNDS] for i in LAUNCHES]
        launches[m] = list(map(median, cells))
        medians[m] = median(launches[m])
        pooled = sorted(v for cell in cells for v in cell)
        tails[m] = pooled[ceil(.95*len(pooled))-1]
    return medians, launches, tails


def report(logs, verbose):
    check(logs)
    data = load(logs["timings"])
    print(len(data)*len(METHODS), "sequences, microseconds per full scope")
    print("scene layout scope percent", *METHODS, "best proof vs best direct, paired wins")
    for s, layout, window, pct in product(SCENES, LAYOUTS, SCOPE, PERCENT):
        times, launches, tails = summarize(data, (s, layout, pct, window))
        direct = min(METHODS[:2], key=times.get)
        proof = min(METHODS[2:], key=times.get)
        wins = sum(a < b for a, b in zip(launches[proof], launches[direct]))
        gain = 100*(1-times[proof]/times[direct])
        print(f"{s:6} {layout:10} {window:6} {pct:3}",
              *(f"{times[m]:8.2f}" for m in METHODS), f"{proof} {gain:+.2f}% vs {direct}, {wins}/5")
        if verbose:
            for m in METHODS:
                a = launches[m]
                print(f"    {m:11} launch range [{min(a):.3f}, {max(a):.3f}], pooled p95 {tails[m]:.3f}")


    detail = load(logs["limits"], FINALISTS, ["ramp"], LIMITS)
    print(len(detail)*2, "additional high-change sequences")
    for layout, window in product(LAYOUTS, SCOPE):
        print(layout, window, "change % direct us proof us saving % paired wins, direct/proof p95")
        for pct in LIMITS:
            t, runs, tail = summarize(detail, ("ramp", layout, pct, window), FINALISTS)
            d, p = FINALISTS
            wins = sum(a < b for a, b in zip(runs[p], runs[d]))
            print(f"{pct:3} {t[d]:8.2f} {t[p]:8.2f} {100*(1-t[p]/t[d]):+6.2f} "
                  f"{wins}/5 {tail[d]:8.2f} {tail[p]:8.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--read", type=Path, default=HERE/"results")
    p.add_argument("--save", type=Path)
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--detail", action="store_true")
    a = p.parse_args()
    if a.save and (a.save.exists() or not a.run):
        p.error("--save requires --run and a fresh directory")
    if a.run or a.check_only:
        if os.name != "nt" or not a.sdk:
            p.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        results = acquire(a)
        if results is None:
            raise SystemExit(0)
    else:
        results = {name: (a.read/(name+".csv")).read_text(encoding="utf-8")
                   for name in ("audit", "stats", "timings", "limits-audit", "limits")}
    report(results, a.detail)
    if a.save:
        a.save.mkdir(parents=True)
        for k, v in results.items():
            (a.save/(k+".csv")).write_text(v, newline="\n", encoding="utf-8")
