"""Test whether shifting a packed array by 16 or 32 bytes changes query latency."""
import argparse
import csv
import io
from itertools import product
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import bench

SHIFTS = (0, 16, 32)
NAMES = [f"w{w}b{off}" for w, off in product((4, 8), SHIFTS)]
LAUNCHES = range(6)
ROUNDS = range(11)
SCENES = bench.TRAIN + bench.HELD


def acquire(args):
    times, sectors = {}, {}
    with tempfile.TemporaryDirectory() as path:
        tmp = Path(path)
        bench.compile_all(tmp, args.sdk.resolve(), alignment=True)
        for i in ([0] if args.check_only else LAUNCHES):
            print("Offset run", i, flush=True)
            cmd = [tmp/"tune.exe", "alignment", str(0 if args.check_only else len(ROUNDS)), str(i)]
            data = subprocess.check_output(cmd, cwd=tmp, text=True)
            for r in csv.DictReader(io.StringIO(data)):
                s, j = r["scene"], int(r["round"])
                m = "w" + r["width"] + "b" + r["offset_bytes"]
                value = int(r["distinct_32B_sectors"])
                if sectors.setdefault(s, {}).setdefault(m, value) != value:
                    raise ValueError("unexpected model change")
                cell = times.setdefault((s, i, j), {})
                if m not in NAMES or m in cell:
                    raise ValueError("bad offset experiment")
                cell[m] = round(1000*float(r["us"]))
    if not args.check_only:
        return {"offset": bench.table(["scene", "launch", "round", *NAMES],
                                     [[*k, *(cell[m] for m in NAMES)] for k, cell in sorted(times.items())]),
                "sectors": bench.table(["scene", *NAMES],
                                      [[s, *(cell[m] for m in NAMES)] for s, cell in sorted(sectors.items())])}


def report(logs):
    times = {}
    for r in csv.DictReader(io.StringIO(logs["offset"])):
        key = r["scene"], int(r["launch"]), int(r["round"])
        if key in times:
            raise ValueError("duplicate record")
        times[key] = {m: int(r[m])/1000 for m in NAMES}
        if min(times[key].values()) <= 0:
            raise ValueError("invalid time")
    if set(times) != set(product(SCENES, LAUNCHES, ROUNDS)):
        raise ValueError("missing trials")
    sectors = {r["scene"]: {m: int(r[m]) for m in NAMES}
               for r in csv.DictReader(io.StringIO(logs["sectors"]))}
    print("GPU us and modeled unique depth sectors, columns", *NAMES)
    for s in SCENES:
        c = sectors[s]
        if c["w8b0"] != c["w8b32"] or c["w4b0"] != c["w4b32"]:
            raise ValueError("misplaced control")
        per_run = {m: [median(times[s, i, j][m] for j in ROUNDS) for i in LAUNCHES] for m in NAMES}
        wins = sum(a < b for a, b in zip(per_run["w8b0"], per_run["w8b16"]))
        print(s, *(f"{median(per_run[m]):.3f}" for m in NAMES), wins, "of 6 faster at 0 vs 16 for width 8")
        print("   model", *[c[m] for m in NAMES])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--read", type=Path, default=bench.HERE/"results")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if args.save and (not args.run or args.save.exists()):
        p.error("--save requires --run and a fresh directory")
    if args.run or args.check_only:
        if not args.sdk or os.name != "nt":
            p.error("use an x64 MSVC prompt and VULKAN_SDK")
        results = acquire(args)
        if args.check_only:
            raise SystemExit(0)
    else:
        results = {k: (args.read/(k+".csv")).read_text() for k in ("offset", "sectors")}
    report(results)
    if args.save:
        args.save.mkdir(parents=True)
        for k, v in results.items():
            (args.save/(k+".csv")).write_text(v, encoding="utf8", newline="\n")
