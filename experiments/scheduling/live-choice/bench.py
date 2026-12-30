"""Check archived live scheduling results, or run new GPU tests explicitly."""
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

HERE = Path(__file__).resolve().parent
ORIGINAL = ("smooth", "steps", "cycle", "wipe", "slide", "mosaic", "burst", "dust")
PATHS = ORIGINAL
STRESS = ("boxMix", "lineMix", "fineDust", "boundary", "cover1", "shift1", "cover4", "shift4")
METHODS = ("direct", "corners", "lines", "known", "ready", "readyR", "choose", "regions")
FRAMES = range(8)
SCOPES = range(9)  # 0..7 isolated, 8 the full sequence
ROUNDS = range(7)
LAUNCHES = range(1, 6)
FILES = ("check", "stats", "controls", "new")


def rows(raw):
    return csv.DictReader(io.StringIO(raw))


def check(logs):
    audit = {}
    for r in rows(logs["check"]):
        k = r["path"], int(r["phase"])
        counts = [int(r[m+"_regions"]) for m in ("direct", "corner", "line")]
        if (k in audit or int(r["mode"]) not in (0, 1, 2) or min(counts) < 0 or sum(counts) != 64
                or not 0 <= int(r["corner_reuse"]) <= 393216 or not 0 <= int(r["line_reuse"]) <= 262144
                or not 0 <= float(r["rgb_err"]) <= 5e-5 or not 0 <= float(r["diffuse_err"]) <= 3.2e-5
                or not 0 <= float(r["gloss_err"]) <= 1.8e-5):
            raise ValueError(("invalid audit", k))
        audit[k] = r
    if set(audit) != set(product(PATHS, FRAMES)):
        raise ValueError("incomplete audit")
    for p in FRAMES:
        if PATHS == STRESS:
            for n in (1, 4):
                if audit[f"cover{n}", p]["mode"] != "1" or audit[f"shift{n}", p]["mode"] != "0":
                    raise ValueError("targeted sample control")
            continue
        if int(audit["smooth", p]["corner_regions"]) != 64 or int(audit["smooth", p]["mode"]) != 1:
            raise ValueError("smooth control")
    for c in ("rgb_err", "diffuse_err", "gloss_err"):
        print(c, max(float(r[c]) for r in audit.values()))
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("Registers", regs or "unavailable")
    return audit


def pack(launches):
    records = {}
    for i, launch in enumerate(launches, 1):
        for r in rows(launch):
            k = r["path"], int(r["phase"]), i, int(r["round"])
            row = records.setdefault(k, {})
            m = r["method"]
            if m not in METHODS or m in row:
                raise ValueError((k, m))
            row[m] = r["total_us"]
    if set(records) != set(product(PATHS, SCOPES, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete measurements")
    logs = {}
    for key, subset in (("controls", PATHS[:4]), ("new", PATHS[4:])):
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["path", "phase", "launch", "round", *METHODS])
        for k in sorted(records):
            if k[0] in subset:
                writer.writerow([*k, *(records[k][m] for m in METHODS)])
        logs[key] = stream.getvalue()
    return logs


def acquire(args, stress):
    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)

        def build(*cmd):
            subprocess.run(cmd, cwd=tmp, check=True)

        for entry, area in product(("direct", "share", "lines", "probe", "pick"), (0, 1)):
            spv = entry+("R" if area else "G")+".spv"
            build(sdk/"Bin/slangc.exe", HERE/"choose.slang", "-entry", entry,
                  "-profile", "sm_6_6", "-target", "spirv", "-O3", "-DLIGHTS=8", "-DMODE=2",
                  "-DTIGHT=1", f"-DAREA={area}", f"-DEXPAND={int(entry=='direct')}", "-o", spv)
            build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", spv)
        build("cl.exe", "/O2", "/openmp", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/DSTRESS={int(stress)}", f"/I{sdk/'Include'}", HERE/"live.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*cmd):
            return subprocess.check_output([tmp/"live.exe", *cmd], cwd=tmp, text=True)

        logs = {task: execute(task) for task in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs.update(pack(execute("run", str(51970+i)) for i in LAUNCHES))
        return logs


def compare(records, audit):
    """Recompute per-phase mistakes without inventing a transition cost."""
    for i in (1, 4):
        smooth = {17*j % 64 for j in range(i)}
        counts = [0]*5
        for start in range(64):
            pattern = {(start+17*j) % 64 for j in range(4)}
            counts[len(pattern & smooth)] += 1
        if sum(counts) != 64 or counts[4] != int(i == 4):
            raise ValueError("invalid probe intersection distribution")
        print(i, "easy strips. Matches 0..4 under a uniform starting strip", counts,
              "P(all 64 first probes easy) under independence", f"{(i/64)**64:.4g}")
    for paths in (STRESS[:4], STRESS[4:]):
        misses = 0
        at_cost = []
        best_cost = []
        margins = []
        for path, p in product(paths, FRAMES):
            times = [median(median(records[path, p, i, r][m] for r in ROUNDS)
                            for i in LAUNCHES) for m in METHODS[:3]]
            route = int(audit[path, p]["mode"])
            at_cost.append(times[route])
            best_cost.append(min(times))
            if times[route] != min(times):
                misses += 1
                margins.append(times[route]-min(times))
                print(" miss", path, p, METHODS[route], "vs", METHODS[times.index(min(times))],
                      f"{margins[-1]:.3f} us")
        print(paths, misses, "misses in 32 phases, isolated excess",
              f"{sum(margins):.3f} us, {100*(sum(at_cost)/sum(best_cost)-1):.3f}% above hindsight")


def report(logs, detail):
    audit = check(logs)
    trials = {}
    for key in FILES[2:]:
        for r in rows(logs[key]):
            k = r["path"], int(r["phase"]), int(r["launch"]), int(r["round"])
            values = {m: float(r[m]) for m in METHODS}
            if k in trials or any(not isfinite(v) or v <= 0 for v in values.values()):
                raise ValueError(("bad time", k))
            trials[k] = values
    if set(trials) != set(product(PATHS, SCOPES, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete trials")
    if PATHS == STRESS:
        compare(trials, audit)
    print(len(trials)*len(METHODS), "trials in microseconds, 8-frame sequences in order", *METHODS)
    totals = {m: [] for m in METHODS}
    for path in PATHS:
        def launches(p, m):
            return [median(trials[path, p, i, r][m] for r in ROUNDS) for i in LAUNCHES]

        sequence = {m: median(launches(8, m)) for m in METHODS}
        phases = {m: [median(launches(p, m)) for p in FRAMES] for m in METHODS}
        assigned = [int(audit[path, p]["mode"]) for p in FRAMES]
        decisions = "".join("DCL"[j] for j in assigned)
        oracle = [min(range(3), key=lambda j: phases[METHODS[j]][p]) for p in FRAMES]
        best = min(METHODS[:3], key=sequence.get)
        print(path, *(f"{sequence[m]:.3f}" for m in METHODS))
        print(" routes", decisions, "hindsight", "".join("DCL"[j] for j in oracle), "best fixed", best)
        print(" peak direct, choose, regions", *(f"{max(phases[m]):.3f}"
                                                 for m in ("direct", "choose", "regions")))
        for m in METHODS:
            if path in PATHS[4:]:
                totals[m].append(sequence[m])
            if m in ("choose", "regions") or detail:
                group = launches(8, m)
                wins = sum(a < b for a, b in zip(group, launches(8, best)))
                pooled = sorted(trials[path, 8, i, r][m] for i, r in product(LAUNCHES, ROUNDS))
                gain = 100*(1-sequence[m]/sequence[best])
                print(" ", m, f"{gain:+.2f}% vs {best}, {wins}/5",
                      f"p95 {pooled[ceil(.95*len(pooled))-1]:.3f}",
                      f"launch range {min(group):.3f} to {max(group):.3f}")
        if detail:
            for p in FRAMES:
                print("  phase", p, *(f"{phases[m][p]:.3f}" for m in METHODS))
    print("sum over last four paths", *(f"{sum(totals[m]):.3f}" for m in METHODS))
    print("savings vs direct (%)", *(f"{100*(1-sum(totals[m])/sum(totals['direct'])):.2f}"
                                      for m in METHODS))


def main(stress=False):
    global PATHS
    PATHS = STRESS if stress else ORIGINAL
    parser = argparse.ArgumentParser(description="Check the probe stress test." if stress else __doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--read", type=Path, default=HERE/("stress" if stress else "results"))
    args = parser.parse_args()
    if args.save and (args.save.exists() or not args.run):
        parser.error("use --save with --run and a fresh directory")
    if args.run or args.check_only:
        if not args.sdk or os.name != "nt":
            parser.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        logs = acquire(args, stress)
        if logs is None:
            raise SystemExit(0)
    else:
        logs = {key: (args.read/(key+".csv")).read_text(encoding="utf8") for key in FILES}
    report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for key, content in logs.items():
            (args.save/(key+".csv")).write_text(content, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
