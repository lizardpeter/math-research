"""Replay archived AVX2 tests or opt into a new single-threaded benchmark."""
import argparse
import csv
import io
from itertools import product
from math import ceil, isfinite
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
METHODS = ("rows", "gather", "switch", "narrow", "pop", "dense", "dense16", "hybrid", "packet",
           "direct32", "directPop", "direct16", "packProof", "packDirect", "blend",
           "directBlend", "packBlend", "packDirectBlend")
SEEDS = range(41120, 41125)
SIZES = (2048, 131072)
CASES = [("even", k) for k in range(9)] + list(product(("blocks", "mixed"), (1, 4, 7)))
ROUNDS = range(9)
FILES = ("small", "large", "check", "assembly")


def listing(text):
    output = io.StringIO()
    w = csv.writer(output, lineterminator="\n")
    ops = ["vpcmpgtd", "vpcmpgtw", "vpgatherdd", "vpmovmskb", "popcnt", "vpblendd"]
    w.writerow(["function", *ops, "ymm_names", "ymm_stack", "ymm_temp_reads"])
    expr = r"(?m)\bPROC\s+;\s+((?:resolve|rowKernel|packetKernel)<[0-9,]+>|plain16|plainBlend|plainPop|convert),"
    for match in re.finditer(expr, text):
        body = text[match.end():].split("ENDP")[0].lower()
        lines = [line.partition(";")[0].strip() for line in body.splitlines()]
        instructions = [line.split()[0] for line in lines if line]
        stack = [line for line in lines if "ymm" in line and "[rsp" in line]
        temp = [line for line in stack if re.search(r"ymm\d+,\s*ymmword ptr tv\d+", line)]
        w.writerow([match[1], *(instructions.count(op) for op in ops),
                    len(set(re.findall(r"\bymm\d+\b", body))), len(stack), len(temp)])
    return output.getvalue()


def table(records):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(records)
    return out.getvalue()


def acquire(args):
    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["cl.exe", "/arch:AVX2", "/O2", "/EHsc", "/nologo", "/std:c++17", "/FA",
                        f"/I{sdk/'Include'}", HERE/"simd.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}",
                        "vulkan-1.lib"], cwd=tmp, check=True)
        asm = listing((Path(tmp)/"simd.asm").read_text(errors="replace"))

        def batch(mode):
            for s in SEEDS:
                text = subprocess.check_output([Path(tmp)/"simd.exe", mode, str(s)], cwd=tmp, text=True)
                yield from csv.DictReader(io.StringIO(text))

        logs = {"check": table(list(batch("check"))), "assembly": asm}
        check(logs)
        if args.check_only:
            return None
        records = list(batch("run"))
        for filename, n in zip(FILES[:2], SIZES):
            logs[filename] = table([r for r in records if int(r["tiles"]) == n])
        return logs


def key(r):
    return int(r["tiles"]), (r["distribution"], int(r["hard"])), int(r["seed"])


def check(logs):
    hist = {}
    for r in csv.DictReader(io.StringIO(logs["check"])):
        k = key(r)
        _, (pattern, hard), _ = k
        counts = [int(r[f"g{i}"]) for i in range(9)]
        if (k in hist or min(counts) < 0 or sum(counts) != 16384 or
                sum(i*c for i, c in enumerate(counts)) != 16384*hard or
                (pattern == "even" and counts[hard] != 16384) or
                (pattern == "blocks" and counts[0]+counts[8] != 16384)):
            raise ValueError(("bad histogram", k))
        hist[k] = counts
    if set(hist) != set(product(SIZES, CASES, SEEDS)):
        raise ValueError("missing verification row")
    asm = {r["function"]: r for r in csv.DictReader(io.StringIO(logs["assembly"]))}
    expected = {f"resolve<{i}>" for i in range(8)} | {
        "plain16", "plainBlend", "plainPop", "rowKernel<1,0>", "packetKernel<2,0>", "packetKernel<2,1>", "convert"}
    if set(asm) != expected:
        raise ValueError(("check assembly function names for your compiler", set(asm)^expected))
    print("Assembly functions", len(asm), "verification rows", len(hist))
    print("Gather instruction sites", asm["resolve<1>"]["vpgatherdd"], "narrow comparisons",
          asm["resolve<3>"]["vpcmpgtw"], "YMM stack references (narrow/blend)",
          asm["resolve<3>"]["ymm_stack"], asm["resolve<7>"]["ymm_stack"])
    return hist


def report(logs, detail):
    hist = check(logs)
    data = {}
    offsets = {m: set() for m in ("row_offset", "narrow_offset", "packet_offset")}
    for f, n in zip(FILES[:2], SIZES):
        for r in csv.DictReader(io.StringIO(logs[f])):
            k = (*key(r), int(r["round"]))
            values = {m: float(r[m]) for m in METHODS}
            if k[0] != n or k in data or any(not isfinite(v) or v <= 0 for v in values.values()):
                raise ValueError(k)
            for name, positions in offsets.items():
                offset = int(r[name])
                if offset < 0 or offset >= 64:
                    raise ValueError("invalid offset")
                positions.add(offset)
            data[k] = values
    if set(data) != set(product(SIZES, CASES, SEEDS, ROUNDS)):
        raise ValueError("missing measurement")
    print("Byte offsets modulo 64", offsets)
    print(len(data)*len(METHODS), "timed batches, median microseconds")
    print("tiles, pattern, hard/8, %active groups,", *METHODS)
    for n, case in product(SIZES, CASES):
        def launches(m):
            return [median(data[n, case, s, r][m] for r in ROUNDS) for s in SEEDS]
        runs = {m: launches(m) for m in METHODS}
        times = {m: median(v) for m, v in runs.items()}
        active = 1-median(hist[n, case, s][0] for s in SEEDS)/16384
        print(n, *case, f"{100*active:.2f}", *(f"{times[m]:.1f}" for m in METHODS))
        if detail:
            for m in METHODS:
                pooled = sorted(data[n, case, s, r][m] for s, r in product(SEEDS, ROUNDS))
                print(" ", m, "p95", pooled[ceil(.95*len(pooled))-1],
                      "launch medians", *runs[m])
            for a, b in (("rows", "gather"), ("blend", "narrow"), ("blend", "rows"),
                         ("direct16", "directPop"), ("packDirect", "directPop"),
                         ("directBlend", "direct16"), ("blend", "directBlend"),
                         ("packBlend", "pop")):
                wins = sum(x < y for x, y in zip(runs[a], runs[b]))
                print(f"  {a} vs {b}: {100*(1-times[a]/times[b]):+.2f}%, {wins}/5")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--read", type=Path, default=HERE/"results")
    p.add_argument("--save", type=Path)
    p.add_argument("--detail", action="store_true")
    args = p.parse_args()
    if args.save and (args.save.exists() or not args.run):
        p.error("use --save with --run and a fresh directory")
    if args.run or args.check_only:
        if not args.sdk or os.name != "nt":
            p.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        logs = acquire(args)
        if logs is None:
            raise SystemExit(0)
    else:
        logs = {f: (args.read/(f+".csv")).read_text(encoding="utf8") for f in FILES}
    report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for name, content in logs.items():
            (args.save/(name+".csv")).write_text(content, encoding="utf-8", newline="\n")
