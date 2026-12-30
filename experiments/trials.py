"""Shared harness for small, self-contained Windows timing studies."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
from itertools import product


def require(condition, why):
    if not condition:
        raise ValueError(why)


def rows(content):
    reader = csv.DictReader(io.StringIO(content), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "header")
    for row in reader:
        require(None not in row and None not in row.values(), "columns")
        yield row


def table(records):
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerows(records)
    return stream.getvalue()


def summary(text, labels, methods, launches, rounds):
    raw = {}
    for row in rows(text):
        k = row.pop("case"), int(row.pop("launch")), int(row.pop("round"))
        require(k not in raw and set(row) == set(methods), k)
        raw[k] = {m: float(row[m]) for m in methods}
        require(all(math.isfinite(x) and x > 0 for x in raw[k].values()), k)
    require(set(raw) == set(product(labels, range(launches), range(rounds))), "trial grid")
    result = {}
    for label, m in product(labels, methods):
        samples = [[raw[label, i, j][m] for j in range(rounds)] for i in range(launches)]
        centers = [statistics.median(x) for x in samples]
        pool = sorted(value for launch in samples for value in launch)
        result[label, m] = statistics.median(centers), pool[math.ceil(.95*len(pool))-1], centers
    return result


def pivot(streams, methods):
    data = {}
    for i, stream in enumerate(streams):
        for r in rows(stream):
            key = r["case"], i, int(r["round"])
            v = data.setdefault(key, {})
            m = r["method"]
            require(m in methods and m not in v, (key, m))
            v[m] = r["us"]
    return table([["case", "launch", "round", *methods],
                  *([*key, *(values[m] for m in methods)] for key, values in sorted(data.items()))])


def compile_study(root, tmp, sdk, shaders=(), flags=()):
    def call(*args):
        subprocess.run(args, cwd=tmp, check=True)
    for name, file, entry, defines in shaders:
        spv = name+".spv"
        call(sdk/"Bin/slangc.exe", root/file, "-entry", entry, "-target", "spirv", "-profile",
             "sm_6_6", "-O3", *["-D"+d for d in defines], "-o", spv)
        call(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", spv)
    gpu = [f"/I{sdk/'Include'}"] if shaders else []
    libs = ["/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib"] if shaders else []
    call("cl.exe", "/nologo", "/O2", "/arch:AVX2", "/EHsc", "/std:c++17", "/fp:precise",
         *flags, *gpu, root/"study.cpp", *libs)


def main(root, description, analyze, labels, methods, launches, rounds, shaders=(), flags=(),
         acquire=None, extra=(), prepare=None):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    parser.add_argument("--save", type=Path)
    parser.add_argument("--read", type=Path, default=root/"results")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    if args.save and (args.save.exists() or not args.run):
        parser.error("use --save with --run and a new directory")
    files = ["check", "timing", *extra]+(["stats"] if shaders else [])
    if args.run or args.check_only:
        if os.name != "nt" or (shaders and not args.sdk):
            parser.error("use an x64 MSVC developer prompt and VULKAN_SDK for GPU builds")
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            if prepare:
                prepare(tmp)
            compile_study(root, tmp, args.sdk.resolve() if args.sdk else None, shaders, flags)

            def run(*argv):
                return subprocess.check_output([tmp/"study.exe", *map(str, argv)], cwd=tmp, text=True)

            logs = {"check": run("check")}
            if shaders:
                logs["stats"] = run("stats")
            analyze(logs)
            if args.check_only:
                print("Check passed.")
                return
            if acquire:
                logs.update(acquire(run, tmp))
            else:
                logs["timing"] = pivot((run("run", i) for i in range(launches)), methods)
    else:
        logs = {k: (args.read/(k+".csv")).read_text(encoding="utf8") for k in files}
    require(set(files) == set(logs), "results")
    analyze(logs)
    t = summary(logs["timing"], labels, methods, launches, rounds)
    print("us per interval", *methods)
    for s in labels:
        print(s, *(f"{t[s, m][0]:.4f}" for m in methods))
        if args.detail:
            for m in methods:
                x, tail, series = t[s, m]
                base, _, ref = t[s, methods[0]]
                wins = sum(a < b for a, b in zip(series, ref))
                print(m, f"{100*(1-x/base):+.2f}% vs {methods[0]}, {wins}/{launches}, "
                      f"p95 {tail:.4f}, launch medians", *series)
    if args.save:
        args.save.mkdir(parents=True)
        for k, v in logs.items():
            (args.save/(k+".csv")).write_text(v, encoding="utf8", newline="\n")
