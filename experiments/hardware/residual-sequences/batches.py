"""Measure simultaneous depth receivers and select a partition on training timings."""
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
TRAIN = ("half",)
HELD = ("repeat", "groups", "all", "wide")
LAUNCHES = range(1, 6)
LENGTHS = range(2, 17)
POLICIES = ("singles", "greedy", "whole", "balanced", "selected")
FILES = ("check", "stats", "train", "selection", "held")
# Width, threads assigned to each tile, consecutive tile count.
SHADERS = {"direct": (1, 1, 0), "doubleQ": (2, 1, 0), "quadQ": (4, 1, 0)}
for w in range(1, 17):
    SHADERS[f"reg{w}"] = (w, 1, 32)
for w in (4, 8, 16):
    for threads in (2, 4, 8, 16):
        if threads <= w:
            for run in (32//threads, 32):
                SHADERS[f"w{w}g{threads}r{run}"] = (w, threads, run)


def require(x, label):
    if not x:
        raise ValueError(label)


def build(tmp, sdk):
    def run(*args):
        subprocess.run(args, cwd=tmp, check=True)

    def compile_shader(source, name, entry, **options):
        binary = name+".spv"
        flags = [f"-D{k}={v}" for k, v in options.items()]
        run(sdk/"Bin/slangc.exe", HERE/source, "-entry", entry, "-target", "spirv",
            "-profile", "sm_6_6", "-O3", *flags, "-o", binary)
        run(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", binary)

    with (tmp/"kernels.txt").open("w", encoding="ascii") as f:
        for name, (w, g, r) in SHADERS.items():
            print(name, w, g, int(not r), file=f)
            if r:
                compile_shader("share.slang", name, "share", P=w//g, G=g, R=r)
            elif w == 1:
                compile_shader("../residual-packets/filter.slang", name, "filter", SEQUENCE=1, PROOF=0,
                               ORDER=0, PAD=0, BLOCK=32, BITS=16, CHUNK=16)
            else:
                compile_shader("produce.slang", name, "directGroup", LANES=w)
    run("cl.exe", "/nologo", "/O2", "/arch:AVX2", "/std:c++17", "/EHsc",
        f"/I{sdk/'Include'}", HERE/"batches.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")


def rows(raw):
    reader = csv.DictReader(io.StringIO(raw), strict=True)
    require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), "header")
    for r in reader:
        require(None not in r and None not in r.values(), "column count")
        yield r


def encode(records):
    stream = io.StringIO()
    csv.writer(stream, lineterminator="\n").writerows(records)
    return stream.getvalue()


def audit(logs):
    ref = {r["scene"]: r for r in rows((HERE/"results"/"check.csv").read_text(encoding="utf8"))}
    count = sum(w for w, _, _ in SHADERS.values())*131072
    seen = set()
    for r in rows(logs["check"]):
        s = r["scene"]
        require(s not in seen and s in TRAIN+HELD, s)
        require(all(r[k] == ref[s][k] for k in ("seed", "first_sum", "sum", "changes")), s)
        require(int(r["kernels"]) == len(SHADERS) and int(r["answers"]) == count, s)
        seen.add(s)
    require(seen == set(TRAIN+HELD), "missing fixtures")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    return count*len(seen), regs


def pack(streams):
    table = [["scene", "launch", "round", "method", "batches", "us"]]
    for i, raw in enumerate(streams, 1):
        for r in rows(raw):
            table.append([r["scene"], i, r["round"], r["method"], r["batches"], r["us"]])
    return encode(table)


def analyze(raw, train):
    values = {}
    for r in rows(raw):
        k = r["scene"], int(r["batches"]), r["method"], int(r["launch"]), int(r["round"])
        t = float(r["us"])
        require(k not in values and isfinite(t) and t > 0, k)
        values[k] = t
    if train:
        jobs = [(TRAIN[0], w, m) for m, (w, _, _) in SHADERS.items()]
    else:
        jobs = list(product(HELD, LENGTHS, POLICIES))
    rounds = range(7 if train else 5)
    require(set(values) == {(*k, i, r) for k in jobs for i in LAUNCHES for r in rounds}, "time grid")
    result = {}
    for k in jobs:
        samples = [median(values[k+(i, r)] for r in rounds) for i in LAUNCHES]
        pool = sorted(values[k+(i, r)] for i, r in product(LAUNCHES, rounds))
        result[k] = median(samples), pool[ceil(.95*len(pool))-1], samples
    return result


def schedule(raw):
    # The optimizer can see only single-dispatch measurements from Half.
    train = analyze(raw, True)
    costs = {m: train[TRAIN[0], w, m][0] for m, (w, _, _) in SHADERS.items()}
    best = [(0., ())]
    plans = {}
    for n in range(1, 17):
        candidates = []
        for m, (w, _, _) in SHADERS.items():
            if w <= n:
                before, sequence = best[n-w]
                names = tuple(sorted(sequence+(m,), key=lambda x: (-SHADERS[x][0], x)))
                candidates.append((before+costs[m], len(names), names))
        score, _, chosen = min(candidates)
        best.append((score, chosen))
        if n == 1:
            continue
        plans[n, "singles"] = ("direct",)*n
        plans[n, "greedy"] = ("quadQ",)*(n//4)+("doubleQ",)*((n%4)//2)+("direct",)*(n%2)
        plans[n, "whole"] = (f"reg{n}",)
        groups = (n+5)//6
        small, extra = divmod(n, groups)
        plans[n, "balanced"] = (f"reg{small+1}",)*extra+(f"reg{small}",)*(groups-extra)
        plans[n, "selected"] = chosen
    decision = [["batches", "policy", "shaders", "prediction_us"]]
    for (n, policy), sequence in plans.items():
        require(sum(SHADERS[m][0] for m in sequence) == n, "incomplete schedule")
        decision.append([n, policy, " ".join(sequence), f"{sum(costs[m] for m in sequence):.6f}"])
    return plans, encode(decision)


def freeze(raw, tmp):
    plans, decision = schedule(raw)
    with (tmp/"schedule.txt").open("w", encoding="ascii") as f:
        for (n, policy), sequence in plans.items():
            print(policy, n, len(sequence), *sequence, file=f)
    return decision


def acquire(tmp, check_only):
    def run(*args):
        return subprocess.check_output([tmp/"batches.exe", *args], cwd=tmp, text=True)

    logs = {task: run(task) for task in ("check", "stats")}
    count, regs = audit(logs)
    print("verified", count, "suffix answers")
    if check_only:
        return
    logs["train"] = pack(run("train", str(i)) for i in LAUNCHES)
    logs["selection"] = freeze(logs["train"], tmp)
    print("fixed before held measurements")
    for r in rows(logs["selection"]):
        if r["policy"] == "selected":
            print(r["batches"], r["shaders"], r["prediction_us"], flush=True)
    logs["held"] = pack(run("held", str(i)) for i in LAUNCHES)
    return logs


def report(logs, detail):
    count, regs = audit(logs)
    train = analyze(logs["train"], True)
    plans, decision = schedule(logs["train"])
    require(decision == logs["selection"], "changed partition")
    t = analyze(logs["held"], False)
    print("checked", count, "answers in a separate run")
    print("training dispatch, width, registers, median us, p95")
    for key, (x, tail, samples) in train.items():
        _, w, m = key
        print(m, w, regs.get(m, "-"), x, tail)
        if detail:
            print("  launch medians", *samples)
    for s in HELD:
        print(s, *POLICIES, "best")
        for n in LENGTHS:
            best = min(POLICIES, key=lambda m: t[s, n, m][0])
            print(n, *(t[s, n, m][0] for m in POLICIES), best)
            if detail:
                for m in POLICIES:
                    x, tail, samples = t[s, n, m]
                    ref, _, launches = t[s, n, "greedy"]
                    wins = sum(a < b for a, b in zip(samples, launches))
                    print(f"  {m} {100*(1-x/ref):+.2f}% vs greedy, {wins}/5, p95 {tail:.3f}",
                          plans[n, m], *samples)
    print("sum of medians", *[round(sum(t[s, n, m][0] for s, n in product(HELD, LENGTHS)), 3)
                             for m in POLICIES])


def save(logs, folder):
    folder.mkdir(parents=True)
    for key, content in logs.items():
        (folder/(key+".csv")).write_text(content, encoding="utf8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--read", type=Path, default=HERE/"batches")
    args = parser.parse_args()
    if args.save and (args.save.exists() or not args.run):
        parser.error("use --save with --run and a fresh directory")
    if args.run or args.check_only:
        if not args.sdk or os.name != "nt":
            parser.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        with tempfile.TemporaryDirectory() as folder:
            tmp = Path(folder)
            build(tmp, args.sdk.resolve())
            logs = acquire(tmp, args.check_only)
        if logs is None:
            return
    else:
        logs = {key: (args.read/(key+".csv")).read_text(encoding="utf8") for key in FILES}
    report(logs, args.detail)
    if args.save:
        save(logs, args.save)


if __name__ == "__main__":
    main()
