"""Inspect integer AABB timings or collect new results in a separate directory."""
import argparse
import csv
from io import StringIO
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SCENES = "sparse dense fast teleport stationary convoy".split()
METHODS = "avx2 events grid grid2 grid4 grid8 grid16 grid32 skin8 skin16 skin32 skip8 skip16 skip32 span8 span16 span32".split()
LAUNCHES, ROUNDS = range(1, 6), range(7)
TIMES = ["total_us", "tick_p95_us", "peak_us"]
COUNTS = ["tests", "contacts", "builds", "max_pending"]


def collect(streams, folder):
    timings = []
    counts = {}
    for launch, stream in enumerate(streams, 1):
        for r in csv.DictReader(stream):
            k = r["scene"], r["method"]
            v = [int(r[c]) for c in COUNTS]
            if counts.setdefault(k, v) != v:
                raise ValueError("non-reproducible operation counts")
            timings.append([*k, launch, int(r["round"]), *[r[c] for c in TIMES]])
    folder.mkdir(parents=True, exist_ok=False)
    for name, rows, fields in [
        ("counts", [[*k, *v] for k, v in sorted(counts.items())], COUNTS),
        ("times", timings, ["launch", "round", *TIMES]),
    ]:
        with (folder / (name + ".csv")).open("w", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["scene", "method", *fields])
            w.writerows(rows)


def run(folder):
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp) / "motion.exe"
        subprocess.run(["cl", "/nologo", "/EHsc", "/std:c++17", "/O2", "/arch:AVX2",
                        "/FAs", str(HERE / "motion.cpp")], cwd=temp, check=True)
        collect((StringIO(subprocess.check_output([str(exe), "7"], text=True))
                 for _ in LAUNCHES), folder)


def read(folder):
    def load(name, keys, cols, expected):
        data = {}
        with (folder / (name + ".csv")).open(newline="") as f:
            for r in csv.DictReader(f):
                k = (r["scene"], r["method"], *(int(r[c]) for c in keys))
                v = tuple((int if name == "counts" else float)(r[c]) for c in cols)
                if k in data or any(x < 0 or not isfinite(x) for x in v):
                    raise ValueError((k, v))
                data[k] = v
        if set(data) != set(product(SCENES, METHODS, *expected)):
            raise ValueError("missing or unexpected records")
        return data

    c = load("counts", [], COUNTS, [])
    t = load("times", ["launch", "round"], TIMES, [LAUNCHES, ROUNDS])
    if not all(total >= peak >= p95 > 0 for total, p95, peak in t.values()):
        raise ValueError("invalid time order")
    for s in SCENES:
        if len({c[s, m][1] for m in METHODS}) != 1 or c[s, "avx2"][0] != 640*639//2*128:
            raise ValueError("inconsistent contact or pair counts")
        for h in ["8", "16", "32"]:
            if c[s, "skin" + h] != c[s, "skip" + h]:
                raise ValueError("early scan skip changed pair work")
            if c["convoy", "span" + h][1:] != c["sparse", "span" + h][1:]:
                raise ValueError("relative motion changed under translation")
    print(len(t), "trials. Median of five launch medians, times in microseconds.")
    print("scene method total [launch min, max] p95-tick peak-tick worst-observed-tick tests contacts builds pending")
    for s, m in product(SCENES, METHODS):
        values = [[median(t[s, m, i, j][k] for j in ROUNDS) for i in LAUNCHES] for k in range(3)]
        total, tail, high = map(median, values)
        worst = max(t[s, m, i, j][2] for i in LAUNCHES for j in ROUNDS)
        print(s, m, total, [min(values[0]), max(values[0])], tail, high, worst, *c[s, m])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--read", type=Path, default=HERE / "results")
    ap.add_argument("--run", type=Path, metavar="NEW_DIRECTORY")
    args = ap.parse_args()
    if args.run:
        run(args.run)
    read(args.run or args.read)
