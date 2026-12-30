"""Check archived curved-surface results, or run new GPU tests explicitly."""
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
SCENES = ("smooth", "ripples", "steps", "spikes", "wipe")
LIGHTS = (1, 8)
PHASES = range(8)
METHODS = ("direct", "directUnroll", "share", "shareUnroll")
ROUNDS = range(9)
LAUNCHES = range(1, 6)
FILES = ("check", "stats", "time1", "time8")
LIMITS = {"delta_direct": 3.2e-5, "rgb_err": 5e-5, "diffuse_err": 3.2e-5,
          "gloss_err": 1.8e-5, "gloss_delta": 1e-5, "rms": 5e-5}


def csv_rows(raw):
    return csv.DictReader(io.StringIO(raw))


def check(logs):
    data = {}
    for r in csv_rows(logs["check"]):
        scene, n, p, m = r["scene"], int(r["lights"]), int(r["phase"]), r["method"]
        k = scene, n, p, m
        shared, groups = int(r["shared"]), int(r["groups_fallback"])
        if (k in data or not (0 <= shared <= 393216 and 0 <= groups <= 12288)
                or not groups <= 393216-shared <= 32*groups):
            raise ValueError(k)
        if any(not 0 <= float(r[c]) <= limit for c, limit in LIMITS.items()):
            raise ValueError(("outside validation budget", k))
        if (m.startswith("direct") or scene == "steps") and shared:
            raise ValueError(("unexpected reuse", k))
        if m.startswith("share") and scene == "smooth" and groups:
            raise ValueError(("unexpected fallback", k))
        data[k] = r
    if set(data) != set(product(SCENES, LIGHTS, PHASES, METHODS)):
        raise ValueError("missing validation cases")
    for k in product(SCENES, LIGHTS, PHASES):
        for c in ("shared", "groups_fallback"):
            if data[*k, "share"][c] != data[*k, "shareUnroll"][c]:
                raise ValueError(("unrolling changed a decision", k))
    for group in ("direct", "share"):
        subset = [r for r in data.values() if r["method"].startswith(group)]
        print(group, "peak errors",
              *(f"{c}={max(float(r[c]) for r in subset):.6g}" for c in LIMITS))
    stats = {r["pipeline"]: int(r["value"]) for r in csv_rows(logs["stats"])
             if r["statistic"] == "Register Count"}
    print("Registers", stats or "unavailable")
    return data


def pack(launches):
    records = {}
    for launch, log in enumerate(launches, 1):
        for r in csv_rows(log):
            k = int(r["lights"]), r["scene"], int(r["phase"]), launch, int(r["round"])
            row = records.setdefault(k, {})
            m = r["method"]
            if m in row or m not in METHODS:
                raise ValueError((k, m))
            row[m] = r["total_us"]
    if set(records) != set(product(LIGHTS, SCENES, PHASES, LAUNCHES, ROUNDS)):
        raise ValueError("missing rounds")
    logs = {}
    for lights in LIGHTS:
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene", "phase", "launch", "round", *METHODS])
        for k in sorted(records):
            if k[0] == lights:
                writer.writerow([*k[1:], *(records[k][m] for m in METHODS)])
        logs["time"+str(lights)] = stream.getvalue()
    return logs


def acquire(args):
    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)

        def build(*cmd):
            subprocess.run(cmd, cwd=tmp, check=True)

        for n, name in product(LIGHTS, METHODS):
            spv = name+str(n)+".spv"
            build(sdk/"Bin/slangc.exe", HERE/"curved.slang", "-entry", name.removesuffix("Unroll"),
                  "-target", "spirv", "-profile", "sm_6_6", "-O3", f"-DLIGHTS={n}",
                  f"-DEXPAND={int(name.endswith('Unroll'))}", "-o", spv)
            build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", spv)
        build("cl.exe", "/O2", "/openmp", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk/'Include'}", HERE/"curved.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*cmd):
            return subprocess.check_output([tmp/"curved.exe", *cmd], cwd=tmp, text=True)

        logs = {task: execute(task) for task in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs.update(pack(execute("run", str(14160+i)) for i in LAUNCHES))
        return logs


def report(logs, detail):
    audit = check(logs)
    t = {}
    for n in LIGHTS:
        for r in csv_rows(logs["time"+str(n)]):
            k = r["scene"], n, int(r["phase"]), int(r["launch"]), int(r["round"])
            row = [float(r[m]) for m in METHODS]
            if k in t or any(not isfinite(v) or v <= 0 for v in row):
                raise ValueError(("bad timing", k))
            t[k] = row
    if set(t) != set(product(SCENES, LIGHTS, PHASES, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete timing records")
    print(len(t)*len(METHODS), "dispatches, times in microseconds")
    print("scene lights %shared %groupsWithFallback means in order", *METHODS,
          "saving of share vs directUnroll, launch wins")
    for k in product(SCENES, LIGHTS):
        rows = [audit[*k, p, "share"] for p in PHASES]
        reuse = mean(int(r["shared"]) for r in rows)/524288
        groups = mean(int(r["groups_fallback"]) for r in rows)/12288
        launches, timings, tails = [], [], []
        for j in range(len(METHODS)):
            med = [[median(t[*k, p, i, r][j] for r in ROUNDS) for p in PHASES] for i in LAUNCHES]
            launches.append(list(map(mean, med)))
            timings.append([median(column) for column in zip(*med)])
            samples = sorted(t[*k, p, i, r][j] for p, i, r in product(PHASES, LAUNCHES, ROUNDS))
            tails.append(samples[ceil(.95*len(samples))-1])
        averages = list(map(mean, timings))
        saving = 100*(1-averages[2]/averages[1])
        wins = sum(a < b for a, b in zip(launches[2], launches[1]))
        print(*k, f"{100*reuse:.2f}", f"{100*groups:.2f}",
              *(f"{v:.3f}" for v in averages), f"{saving:+.2f}%", f"{wins}/5")
        for j in (1, 2):
            series = timings[j]
            print(" ", METHODS[j], "max phase", f"{max(series):.3f}", "p95", f"{tails[j]:.3f}",
                  "launch range", f"{min(launches[j]):.3f}–{max(launches[j]):.3f}")
        if detail:
            for p in PHASES:
                print(" ", p, *(f"{series[p]:.3f}" for series in timings),
                      rows[p]["shared"], rows[p]["groups_fallback"])


if __name__ == "__main__":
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
            raise SystemExit(0)
    else:
        logs = {key: (args.read/(key+".csv")).read_text(encoding="utf8") for key in FILES}
    report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for key, content in logs.items():
            (args.save/(key+".csv")).write_text(content, encoding="utf8", newline="\n")
