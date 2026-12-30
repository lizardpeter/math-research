"""Replay motion outlier results, or time new sequences in an MSVC x64 shell."""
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
SCENES = "convoy one four sixteen sixtyFour allFast rolling dense jump rollingJump".split()
CONTROL = "avx2 fixed1 fixed2 fixed4 fixed8 fixed16 span8 span16 span32 span64".split()
EXCEPT = "except0 except4 except16 except32 except96 narrow wide".split()
LOCAL = "local8 local12 local16 stagger8 stagger16".split()
TREES = "tree8 tree12 tree16 treeStagger8 treeStagger16".split()
METHODS = CONTROL + EXCEPT + LOCAL + TREES
LAUNCHES, ROUNDS = range(1, 6), range(7)
TIMES = "total p95 first later peak".split()
COUNTS = "checks contacts builds pending exceptions max_exceptions insertions peak_after_start crossings nodes".split()


def collect(streams, folder):
    counts, times = {}, {}
    for launch, stream in enumerate(streams, 1):
        times[launch] = []
        for row in csv.DictReader(stream):
            key = row["scene"], row["method"]
            values = tuple(int(row[t]) for t in COUNTS)
            if counts.setdefault(key, values) != values:
                raise ValueError(("operation counts changed", key))
            times[launch].append([*key, int(row["round"]), *(row[t] for t in TIMES)])
    folder.mkdir(parents=True)
    def save(file, fields, rows):
        with (folder/file).open("x", newline="", encoding="utf8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["scene", "method", *fields])
            writer.writerows(rows)
    save("counts.csv", COUNTS, [(*k, *v) for k, v in sorted(counts.items())])
    for launch in LAUNCHES:
        save(f"times{launch}.csv", ["round", *TIMES], times[launch])


def run(folder):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
                        "/FAcs", HERE/"bench.cpp"], cwd=tmp, check=True)
        exe = Path(tmp)/"bench.exe"
        collect((StringIO(subprocess.check_output([exe, "7", str(30540+i)], text=True, cwd=tmp))
                 for i in LAUNCHES), folder)


def rows(file):
    with file.open(newline="", encoding="utf8") as stream:
        yield from csv.DictReader(stream)


def read(folder):
    counts, times = {}, {}
    for r in rows(folder/"counts.csv"):
        key = r["scene"], r["method"]
        v = tuple(int(r[c]) for c in COUNTS)
        if key in counts or min(v) < 0 or v[5] > 640 or v[7] > 640 or v[8] > v[6]:
            raise ValueError(("counts", key))
        counts[key] = v
    if set(counts) != set(product(SCENES, METHODS)):
        raise ValueError("incomplete counts")
    for s in SCENES:
        if len({counts[s, m][1] for m in METHODS}) != 1 or counts[s, "avx2"][0] != 640*639//2*128:
            raise ValueError("contact mismatch")
        for g, b in zip(LOCAL, TREES):
            vg, vb = counts[s, g], counts[s, b]
            if (vg[1:8] != vb[1:8] or vg[6] < 640 or vg[9] or vb[8] or not vb[9]):
                raise ValueError(("dynamic indexes disagree", s, g, b))
        for m in EXCEPT:
            limit = 32 if m in ("narrow", "wide") else int(m[6:])
            c = counts[s, m]
            if c[5] > limit or c[4] > (128-c[2])*limit or c[2] < 1:
                raise ValueError(("invalid exception counts", s, m))
    for i in LAUNCHES:
        for r in rows(folder/f"times{i}.csv"):
            k = r["scene"], r["method"], i, int(r["round"])
            v = tuple(float(r[c]) for c in TIMES)
            total, p95, first, later, peak = v
            if (k in times or not all(isfinite(x) and x > 0 for x in v) or
                    not total >= peak >= p95 or peak != max(first, later)):
                raise ValueError(("timing", k))
            times[k] = v
    if set(times) != set(product(SCENES, METHODS, LAUNCHES, ROUNDS)):
        raise ValueError("incomplete measurements")
    return counts, times


def report(folder, detail):
    counts, times = read(folder)
    print(len(times), "timed sequences, times in microseconds")
    print("scene: fastest controls, exceptions, grid and tree, then except32 vs fastest control")
    for s in SCENES:
        vals = {m: [[median(times[s, m, i, r][k] for r in ROUNDS) for i in LAUNCHES]
                    for k in range(len(TIMES))] for m in METHODS}
        total = {m: median(vals[m][0]) for m in METHODS}
        fast = [min(group, key=total.get) for group in (CONTROL, EXCEPT, LOCAL, TREES)]
        base = fast[0]
        gain = 100*(1-total["except32"]/total[base])
        wins = sum(x < y for x, y in zip(vals["except32"][0], vals[base][0]))
        print(s, *(f"{m} {total[m]:.1f}" for m in fast), total["except32"], f"{gain:+.2f}%", f"{wins}/5")
        if detail:
            print("scene method total launch_min launch_max p95 first later peak worst", *COUNTS)
            for m in METHODS:
                v = vals[m]
                worst = max(times[s, m, i, j][-1] for i in LAUNCHES for j in ROUNDS)
                print(s, m, total[m], min(v[0]), max(v[0]), *(median(t) for t in v[1:]),
                      worst, *counts[s, m])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="new directory to create")
    parser.add_argument("--read", type=Path, default=HERE/"results")
    parser.add_argument("--detail", action="store_true")
    options = parser.parse_args()
    if options.run:
        if options.run.exists():
            parser.error("use a fresh directory")
        run(options.run)
    report(options.run or options.read, options.detail)
