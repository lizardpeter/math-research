"""Change depth slots without changing the compiled proof pipeline or active lanes."""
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
SCENES = ("scattered", "burst", "grouped", "random", "repeat", "rough")
ROTATIONS = range(5)
METHODS = ("direct", "wide", "plane", "widePlane", *(f"p{i}" for i in ROTATIONS),
           *(f"d{i}" for i in ROTATIONS))
LAUNCHES, ROUNDS = range(1, 7), range(9)
FILES = ("check", "stats", "timing")


def require(x, label):
    if not x:
        raise ValueError(label)


def build(tmp, sdk, four=False):
    def run(*args):
        subprocess.run(args, cwd=tmp, check=True)

    for name in ("direct", "wide", "plane", "widePlane", "census", "rotate", "plain"):
        args = []
        entry = name
        source = "../shadow-packets/packets.slang"
        if name in ("rotate", "plain"):
            entry = "visit"
            source = "rotate.slang"
            args = ["-DPROOF="+str(int(name == "rotate"))]
            if four:
                args.append("-DFOUR=1")
        binary = name+".spv"
        run(sdk/"Bin/slangc.exe", HERE/source, "-entry", entry, "-target", "spirv",
            "-profile", "sm_6_6", "-O3", *args, "-o", binary)
        run(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", binary)
    run("cl.exe", "/nologo", "/O2", "/arch:AVX2", "/std:c++17", "/EHsc",
        *(["/DFOUR=1"] if four else []), f"/I{sdk/'Include'}", HERE/"rotate.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")


def rows(raw):
    reader = csv.DictReader(io.StringIO(raw), strict=True)
    require(reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), "header")
    for r in reader:
        require(None not in r and None not in r.values(), "bad column count")
        yield r


def slot(lane, r):
    return ((lane >> r) | (lane << (5-r))) & 31


def touches(mask, r, width):
    return (64//width)*len({slot(i, r)//(8//width) for i in range(32) if (mask >> i) & 1})


def audit(logs, four=False):
    width = 4 if four else 1
    for r in ROTATIONS:
        require(sorted(slot(i, r) for i in range(32)) == list(range(32)), "permutation")
    info = {}
    for row in rows(logs["check"]):
        s = row.pop("scene")
        require(s in SCENES and s not in info, s)
        v = {k: int(x) for k, x in row.items()}
        info[s] = v
        count = v["partial"]+v["full"]
        require(v["hard"] == (131072 if s == "rough" else 16384)
                and 0 <= v["full"] <= count <= 4096 and 0 < v["sum"] < 64*131072
                and v["full"]*32+v["partial"] <= v["hard"] <= v["full"]*32+v["partial"]*31, s)
        masks = {"scattered": (0x01010101, 4096), "burst": (15, 4096),
                 "grouped": (0xffffffff, 512), "rough": (0xffffffff, 4096)}
        for r in ROTATIONS:
            total = v[f"s{r}"]
            require((64//width)*count <= total <= 256*count and total % (64//width) == 0, s)
            if s in masks:
                mask, groups = masks[s]
                require(v["first_mask"] == mask and count == groups and total == groups*touches(mask, r, width),
                        (s, r))
    require(set(info) == set(SCENES) and len({v["sum"] for k, v in info.items() if k != "rough"}) == 1,
            "coverage mismatch")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    return info, regs


def pack(streams):
    table = {}
    for i, raw in enumerate(streams, 1):
        for row in rows(raw):
            k = row["scene"], i, int(row["round"])
            z = table.setdefault(k, {})
            m = row["method"]
            require(m in METHODS and m not in z, k)
            z[m] = row["us"]
    require(set(table) == set(product(SCENES, LAUNCHES, ROUNDS)), "incomplete runs")
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["scene", "launch", "round", *METHODS])
    for k, r in sorted(table.items()):
        writer.writerow([*k, *(r[m] for m in METHODS)])
    return stream.getvalue()


def acquire(args):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        build(tmp, args.sdk.resolve(), args.four)

        def run(*cmd):
            return subprocess.check_output([tmp/"rotate.exe", *cmd], cwd=tmp, text=True)

        logs = {task: run(task) for task in ("check", "stats")}
        audit(logs, args.four)
        if args.check_only:
            return
        logs["timing"] = pack(run("run", str(i)) for i in LAUNCHES)
        return logs


def analyze(logs, four=False):
    info, regs = audit(logs, four)
    values = {}
    for r in rows(logs["timing"]):
        k = r.pop("scene"), int(r.pop("launch")), int(r.pop("round"))
        require(k not in values and set(r) == set(METHODS), k)
        times = {m: float(x) for m, x in r.items()}
        require(all(isfinite(x) and x > 0 for x in times.values()), k)
        values[k] = times
    require(set(values) == set(product(SCENES, LAUNCHES, ROUNDS)), "missing intervals")
    t = {}
    for s, m in product(SCENES, METHODS):
        samples = [median(values[s, i, j][m] for j in ROUNDS) for i in LAUNCHES]
        pool = sorted(values[s, i, j][m] for i, j in product(LAUNCHES, ROUNDS))
        t[s, m] = median(samples), pool[ceil(.95*len(pool))-1], samples
    return info, regs, t


def report(logs, detail, four=False):
    info, regs, t = analyze(logs, four)
    print("depth words per requested load", 4 if four else 1)
    print("registers", regs or "unavailable")
    print("scene", *METHODS)
    for s in SCENES:
        print(s, *(f"{t[s, m][0]:.3f}" for m in METHODS))
        print("modeled proof touches", *(info[s][f"s{i}"] for i in ROTATIONS))
        if detail:
            for m in METHODS:
                x, tail, samples = t[s, m]
                ref = "d0" if m.startswith("d") and m != "direct" else "p0"
                y, _, launches = t[s, ref]
                wins = sum(a < b for a, b in zip(samples, launches))
                print(f"  {m} {100*(1-x/y):+.2f}% vs {ref}, {wins}/6, p95 {tail:.3f}", *samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--read", type=Path)
    parser.add_argument("--four", action="store_true", help="use groups of four instead of scalar depths")
    args = parser.parse_args()
    if args.save and (args.save.exists() or not args.run):
        parser.error("use --save with --run and a fresh directory")
    if args.run or args.check_only:
        if not args.sdk or os.name != "nt":
            parser.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        logs = acquire(args)
        if logs is None:
            return
    else:
        def load(root):
            return {key: (root/(key+".csv")).read_text(encoding="utf8") for key in FILES}
        if not args.read and not args.four:
            scalar, vector = load(HERE/"results"), load(HERE/"vectors")
            a, _ = audit(scalar)
            b, _ = audit(vector, True)
            for scene in SCENES:
                for k in ("sum", "hard", "partial", "full", "first_mask"):
                    require(a[scene][k] == b[scene][k], "changed fixture")
            report(scalar, args.detail)
            report(vector, args.detail, True)
            return
        logs = load(args.read or HERE/"vectors")
    report(logs, args.detail, args.four)
    if args.save:
        args.save.mkdir(parents=True)
        for key, content in logs.items():
            (args.save/(key+".csv")).write_text(content, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
