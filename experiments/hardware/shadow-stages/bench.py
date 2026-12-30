"""Verify the timing decomposition and Vulkan buffer allocation measurements."""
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
BASE = HERE.parent/"shadow-reuse"
METHODS = "full wide reuse nativeProof convertDirect convertProof fusedProof".split()
SCENES = ("scattered", "grouped", "rough")
LENGTHS = (1, 2, 3, 4, 5, 6, 7, 8, 16)
LAUNCHES, ROUNDS = range(1, 6), range(7)
MARKS = "total_us first_us gap1_us second_us gap2_us queries_us".split()
ALL = ("check", "memory", "stats", "whole", "extra", "stages")
ROLES = "original receivers summary results staging packed".split()
N = 131072


def require(value, message):
    if not value:
        raise ValueError(message)


def rows(log):
    return csv.DictReader(io.StringIO(log), strict=True)


def check(logs):
    tests = set()
    for r in rows(logs["check"]):
        name = r["scene"]
        require(name not in tests and int(r["answers"]) == 76*len(METHODS)*N and
                int(r["configurations"]) == 13*len(METHODS) and int(r["conversions"]) == 39, r)
        require(int(r["uniform"]) == (0 if name == "rough" else N*14), r)
        tests.add(name)
    require(tests == set(SCENES), "missing validation")
    plans = set(product(METHODS, (1, 4, 8, 16))) | {("shared", 16)}
    allocations = {key: {} for key in plans}
    for row in rows(logs["memory"]):
        m, n, role = row["path"], int(row["batches"]), row["role"]
        actual, requested, flags = (int(row[k]) for k in ("allocated", "requested", "flags"))
        dest = allocations[m, n]
        require(role in ROLES and role not in dest and actual >= requested > 0, row)
        require(int(row["heap"]) >= 0 and int(row["type"]) >= 0, row)
        require((flags & 6) == 6 if role == "staging" else flags & 1, "wrong memory properties")
        expected = dict(original=64, receivers=3*n, summary=4, results=n,
                        staging=128+3*n if m == "shared" else 64, packed=64)
        if m in ("wide", "reuse"):
            expected["original"] = 0
        if m in ("full", "nativeProof"):
            expected["packed"] = 0
        if m in ("full", "wide", "convertDirect"):
            expected["summary"] = 0
        require(requested == max(16, expected[role]*4*N), "reservation size")
        dest[role] = actual
    for (m, n), entries in sorted(allocations.items()):
        require(set(entries) == set(ROLES), "missing buffer")
        if n in (4, 16):
            total, host = sum(entries.values()), entries["staging"]
            print(f"{n:2} {m:14} non-staging {total-host} B, staging {host} B, sum {total} B")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("Registers", regs or "unavailable")


def pack(streams):
    groups = {"total": {}, "extra": {}, "stages": {}}
    for launch, raw in enumerate(streams, 1):
        for row in rows(raw):
            key = row["scene"], int(row["batches"]), launch, int(row["round"])
            mode, method = row["mode"], row["method"]
            cell = groups[mode].setdefault(key, {})
            require(method in METHODS and method not in cell, key)
            cell[method] = [row[k] for k in MARKS]
    out = {}
    for mode, entries in groups.items():
        stream = io.StringIO()
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["scene", "batches", "launch", "round"] +
                   (["method", *MARKS] if mode == "stages" else METHODS))
        for key, cell in sorted(entries.items()):
            if mode == "stages":
                for method in METHODS:
                    w.writerow([*key, method, *cell[method]])
            else:
                w.writerow([*key, *(cell[m][0] for m in METHODS)])
        out["whole" if mode == "total" else mode] = stream.getvalue()
    return out


def acquire(args):
    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)

        def build(*cmd):
            subprocess.run(cmd, cwd=tmp, check=True)

        entries = ((BASE.parent/"shadow-packets/packets.slang", "full wide widePlane fullPlane buildPlane buildWide"),
                   (BASE/"prepare.slang", "packOnly packBuild"))
        for source, names in entries:
            for name in names.split():
                build(sdk/"Bin/slangc.exe", source, "-entry", name, "-target", "spirv", "-profile", "sm_6_6",
                      "-O3", "-o", name+".spv")
                build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", name+".spv")
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk/'Include'}", HERE/"stages.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")

        def run(*cmd):
            data = subprocess.check_output([tmp/"stages.exe", *cmd], cwd=tmp, text=True)
            if any(s in data for s in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(data[:1800])
            return data

        logs = {key: run(key) for key in ("check", "memory", "stats")}
        check(logs)
        if args.check_only:
            return None
        logs.update(pack(run("run", str(85601+i)) for i in LAUNCHES))
    return logs


def read(logs):
    data = {}
    for mode in ("whole", "extra", "stages"):
        table = {}
        for row in rows(logs[mode]):
            key = row["scene"], int(row["batches"]), int(row["launch"]), int(row["round"])
            for m in ([row["method"]] if mode == "stages" else METHODS):
                v = [float(row[k]) for k in MARKS] if mode == "stages" else [float(row[m])]
                require((*key, m) not in table and v[0] > 0 and all(isfinite(x) and x >= 0 for x in v), row)
                if len(v) > 1:
                    require(abs(v[0]-sum(v[1:])) < .001 and v[-1] > 0, "timestamps do not add up")
                table[*key, m] = v
        lengths = LENGTHS if mode == "whole" else (4, 8)
        require(set(table) == set(product(SCENES, lengths, LAUNCHES, ROUNDS, METHODS)), mode)
        data[mode] = table
    return data


def series(data, scene, n, m, mode="whole", mark=0):
    return [[data[mode][scene, n, i, j, m][mark] for j in ROUNDS] for i in LAUNCHES]


def report(logs, detail):
    check(logs)
    times = read(logs)
    deltas = []
    ratios = []
    for s, n, m in product(SCENES, (4, 8), METHODS):
        plain, marked, extra = [list(map(median, series(times, s, n, m, mode)))
                                for mode in ("whole", "stages", "extra")]
        ratios.append(abs(median(marked)/median(plain)-1))
        deltas.extend((a-b)/16 for a, b in zip(extra, plain))
    print(f"Largest marked shift {100*max(ratios):.3f}%, median extra barrier delta {median(deltas):+.3f} us")
    print(sum(map(len, times.values())), "intervals, complete sequence us", *METHODS)
    for s in SCENES:
        for n in LENGTHS:
            runs = {m: series(times, s, n, m) for m in METHODS}
            launch = {m: list(map(median, runs[m])) for m in METHODS}
            totals = {m: median(launch[m]) for m in METHODS}
            print(s, n, *(f"{t:.3f}" for t in totals.values()))
            for m in METHODS:
                if detail:
                    pooled = sorted(x for group in runs[m] for x in group)
                    ref = "wide" if m in ("wide", "reuse") else "full"
                    wins = sum(x < y for x, y in zip(launch[m], launch[ref]))
                    print(f"  {m} {wins}/5 vs {ref} {100*(1-totals[m]/totals[ref]):+.2f}% "
                          f"[{min(launch[m]):.3f}, {max(launch[m]):.3f}] p95 {pooled[ceil(.95*len(pooled))-1]:.3f}")
                if n in (4, 8):
                    parts = [median(map(median, series(times, s, n, m, "stages", k))) for k in range(6)]
                    extra = list(map(median, series(times, s, n, m, "extra")))
                    penalty = [(x-y)/16 for x, y in zip(extra, launch[m])]
                    print("  ", m, "marked total/first/sync/second/sync/queries",
                          *(f"{x:.3f}" for x in parts), f"extra/16 {median(penalty):+.3f} us",
                          f"[{min(penalty):+.3f}, {max(penalty):+.3f}]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--read", type=Path, default=HERE/"results")
    p.add_argument("--detail", action="store_true")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    if a.save and (a.save.exists() or not a.run):
        p.error("--save requires --run and a fresh directory")
    if a.run or a.check_only:
        if not a.sdk or os.name != "nt":
            p.error("use a Windows x64 MSVC developer prompt with VULKAN_SDK")
        logs = acquire(a)
        if logs is None:
            raise SystemExit(0)
    else:
        logs = {k: (a.read/(k+".csv")).read_text(encoding="utf8") for k in ALL}
    report(logs, a.detail)
    if a.save:
        a.save.mkdir(parents=True)
        for name, content in logs.items():
            (a.save/(name+".csv")).write_text(content, encoding="utf8", newline="\n")
