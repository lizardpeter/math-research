"""Check archived directional shading results, or run new GPU tests explicitly."""
import argparse
import csv
import io
from fractions import Fraction as F
from itertools import product
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SCENES = ("smooth", "ripples", "rotate", "patch", "cross", "steps", "spikes", "wipe", "spin", "rings")
PHASES = range(8)
# entry, line mode, height-dependent coefficient, unroll
SHADERS = {
    "directUnroll": ("direct", 0, 0, 1),
    "share": ("share", 0, 0, 0),
    "tight": ("share", 0, 1, 0),
    "rows": ("lines", 0, 1, 0),
    "cols": ("lines", 1, 1, 0),
    "local": ("lines", 2, 1, 0),
    "loose": ("lines", 2, 0, 0),
}
METHODS = tuple(SHADERS)
ROUNDS = range(9)
LAUNCHES = range(1, 6)
FILES = ("check", "stats", "first", "second")
LIMITS = {"delta_direct": 3.2e-5, "rgb_err": 5e-5, "diffuse_err": 3.2e-5,
          "gloss_err": 1.8e-5, "gloss_delta": 1e-5, "rms": 5e-5}


def csv_rows(raw):
    return csv.DictReader(io.StringIO(raw))


def coefficients():
    # Exact rational arithmetic, with the RGB radiances in eighths.
    rgb = ((8, 2, 1), (1, 8, 2), (2, 1, 8), (6, 7, 8))
    limits = {F(1): (12369505, 37108517), F(3, 4): (24739011, 74217034)}
    for height, expected in limits.items():
        cap = F(1, 4) if height == 1 else F(1, 8)
        peaks = []
        for coefficient, power, bound in [(2, 3, cap), (3, 4, cap*F(5, 8))]:
            values = []
            for c in range(3):
                value = 0
                for i in range(8):
                    distance = F(14+i%4, 4)-height
                    value += coefficient*F(2, 5)*F(rgb[i%4][c], 8)/distance**power
                values.append(value)
            if max(values) > bound:
                raise ValueError("field constant too small")
            peaks.append(float(max(values)))
        if tuple(int(8*k*65536**2*F(3, 100000)/cap) for k in (3, 9)) != expected:
            raise ValueError("incorrect rounding")
        print("height", height, "max derivative constants", *peaks)


def check(logs):
    coefficients()
    data = {}
    for r in csv_rows(logs["check"]):
        s, p, m = r["scene"], int(r["phase"]), r["method"]
        k = s, p, m
        count = 393216 if m in ("share", "tight") else 0 if m == "directUnroll" else 262144
        shared, groups, horizontal = (int(r[c]) for c in ("shared", "groups_fallback", "horizontal"))
        if (k in data or int(r["lights"]) != 8 or not 0 <= shared <= count
                or not 0 <= groups <= count//32 or not groups <= count-shared <= 32*groups
                or not 0 <= horizontal <= 524288 or horizontal%16):
            raise ValueError(k)
        if any(not 0 <= float(r[c]) <= limit for c, limit in LIMITS.items()):
            raise ValueError(("outside validation budget", k))
        if m == "rows" and horizontal != 524288 or m == "cols" and horizontal:
            raise ValueError("incorrect axis")
        data[k] = r
    if set(data) != set(product(SCENES, PHASES, METHODS)):
        raise ValueError("missing validation cases")
    for k in product(SCENES, PHASES):
        if data[*k, "loose"]["horizontal"] != data[*k, "local"]["horizontal"]:
            raise ValueError("coefficient changed the selected axis")
        for loose, tight in [("share", "tight"), ("loose", "local")]:
            if int(data[*k, loose]["shared"]) > int(data[*k, tight]["shared"]):
                raise ValueError("tighter bound reduced reuse")
    print("peak validation errors",
          *(f"{c}={max(float(r[c]) for r in data.values()):.7g}" for c in LIMITS))
    stats = {r["pipeline"]: int(r["value"]) for r in csv_rows(logs["stats"])
             if r["statistic"] == "Register Count"}
    print("Registers", stats or "unavailable")
    return data


def pack(launches):
    records = {}
    for launch, log in enumerate(launches, 1):
        for r in csv_rows(log):
            k = r["scene"], int(r["phase"]), launch, int(r["round"])
            row = records.setdefault(k, {})
            m = r["method"]
            if m in row or m not in METHODS or int(r["lights"]) != 8:
                raise ValueError((k, m))
            row[m] = r["total_us"]
    if set(records) != set(product(SCENES, PHASES, LAUNCHES, ROUNDS)):
        raise ValueError("missing rounds")
    logs = {}
    for key, subset in (("first", SCENES[:5]), ("second", SCENES[5:])):
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene", "phase", "launch", "round", *METHODS])
        for k in sorted(records):
            if k[0] in subset:
                writer.writerow([*k, *(records[k][m] for m in METHODS)])
        logs[key] = stream.getvalue()
    return logs


def acquire(args):
    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)

        def build(*cmd):
            subprocess.run(cmd, cwd=tmp, check=True)

        for name, (entry, mode, tight, expand) in SHADERS.items():
            spv = name+"8.spv"
            build(sdk/"Bin/slangc.exe", HERE/"direction.slang", "-entry", entry,
                  "-profile", "sm_6_6", "-target", "spirv", "-O3", "-DLIGHTS=8",
                  f"-DMODE={mode}", f"-DTIGHT={tight}", f"-DEXPAND={expand}", "-o", spv)
            build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", spv)
        build("cl.exe", "/O2", "/openmp", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk/'Include'}", HERE/"lines.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def execute(*cmd):
            return subprocess.check_output([tmp/"lines.exe", *cmd], cwd=tmp, text=True)

        logs = {task: execute(task) for task in ("check", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs.update(pack(execute("run", str(38210+i)) for i in LAUNCHES))
        return logs


def report(logs, detail):
    audit = check(logs)
    t = {}
    for key in ("first", "second"):
        for r in csv_rows(logs[key]):
            k = r["scene"], int(r["phase"]), int(r["launch"]), int(r["round"])
            row = {m: float(r[m]) for m in METHODS}
            if k in t or any(not isfinite(v) or v <= 0 for v in row.values()):
                raise ValueError(("bad timing", k))
            t[k] = row
    if set(t) != set(product(SCENES, PHASES, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete timing records")
    print(len(t)*len(METHODS), "dispatches, mean microseconds in order", *METHODS)
    for s in SCENES:
        times, runs, tails = {}, {}, {}
        for m in METHODS:
            med = [[median(t[s, p, i, r][m] for r in ROUNDS) for p in PHASES] for i in LAUNCHES]
            runs[m] = list(map(mean, med))
            times[m] = [median(column) for column in zip(*med)]
            pool = sorted(t[s, p, i, r][m] for p, i, r in product(PHASES, LAUNCHES, ROUNDS))
            tails[m] = pool[ceil(.95*len(pool))-1]
        average = {m: mean(v) for m, v in times.items()}
        direct, local = "directUnroll", "local"
        saving = 100*(1-average[local]/average[direct])
        wins = sum(x < y for x, y in zip(runs[local], runs[direct]))
        print(s, *(f"{average[m]:.3f}" for m in METHODS), f"{saving:+.2f}%", f"{wins}/5")
        print(" peak phase", *(f"{max(times[m]):.3f}" for m in (direct, local)),
              "p95", *(f"{tails[m]:.3f}" for m in (direct, local)))
        paired = sorted(100*(1-t[s, p, i, r][local]/t[s, p, i, r][direct])
                        for p, i, r in product(PHASES, LAUNCHES, ROUNDS))
        print(" paired savings p10 / median / p90",
              f"{paired[ceil(.1*len(paired))-1]:.2f}%",
              f"{median(paired):.2f}%", f"{paired[ceil(.9*len(paired))-1]:.2f}%")
        if detail:
            for m in METHODS:
                rows = [audit[s, p, m] for p in PHASES]
                groups = 12288 if m in ("share", "tight") else 8192
                print(" ", m, "reuse, groups with fallback, horizontal (%)",
                      *(f"{100*mean(int(r[c]) for r in rows)/n:.3f}"
                        for c, n in (("shared", 524288), ("groups_fallback", groups),
                                     ("horizontal", 524288))),
                      "launch range", f"{min(runs[m]):.3f} to {max(runs[m]):.3f}")
            for p in PHASES:
                print("  phase", p, *(f"{times[m][p]:.3f}" for m in METHODS))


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
