"""Replay recorded depth texture results, or explicitly build, verify and time fresh ones."""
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

from build import compile_study, paths, SCENES, LENGTHS, WIDTHS

ROOT = Path(__file__).resolve().parent
N = 131072
LAUNCHES, ROUNDS = range(1, 6), range(5)
FILES = ["check", "stats", *("k"+str(k) for k in WIDTHS)]
METHODS = {k: [name for name, _, _ in paths(k)] for k in WIDTHS}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(raw):
    for r in csv.DictReader(io.StringIO(raw), strict=True):
        require(None not in r and None not in r.values(), "malformed CSV")
        yield r


def pack(streams):
    tables = {k: {} for k in WIDTHS}
    for launch, raw in enumerate(streams, 1):
        for r in rows(raw):
            k, m = int(r["k"]), r["method"]
            key = r["scene"], int(r["batches"]), launch, int(r["round"])
            values = tables[k].setdefault(key, {})
            require(m in METHODS[k] and m not in values, key)
            values[m] = r["total_us"]
    logs = {}
    for k, data in tables.items():
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["scene", "batches", "launch", "round", *METHODS[k]])
        for key, values in sorted(data.items()):
            writer.writerow([*key, *(values[m] for m in METHODS[k])])
        logs["k"+str(k)] = stream.getvalue()
    return logs


def audit(logs):
    seen = {}
    for r in rows(logs["check"]):
        scene, k, b = key = r["scene"], int(r["k"]), int(r["batches"])
        require(key not in seen and int(r["seed"]) == (109337 if scene == "repeat" else 40361), key)
        require(int(r["exact_methods"]) == len(METHODS[k]) - (k != 1), key)
        peak, mae = float(r["quick_max"]), float(r["quick_mae"])
        diff, over = int(r["quick_diff"]), int(r["quick_over"])
        n = b*N
        require(0 <= over <= diff <= n and 0 <= mae <= peak <= 1 and
                (diff > 0) == (peak > 0) and (k > 1 or diff == 0), key)
        if b == 8:
            mixed, border, bleed, unsafe, equal, near, far, solved, wide, busy, more = (
                int(r[name]) for name in "mixed border bleed unsafe equal near far test_solved "
                "wide_solved test_busy wide_busy".split())
            require(0 <= mixed <= n and 0 <= bleed <= border <= n and 0 <= unsafe <= n and
                    0 <= equal <= n and 0 <= near <= near+far <= n and
                    0 <= wide <= solved <= n-mixed and 0 <= busy <= more <= n//32 and
                    busy <= n-solved <= busy*32 and more <= n-wide <= more*32, key)
            if scene == "seam":
                require(min(near, far, equal, bleed) > 0, "missing seam checks")
        else:
            require(not r["mixed"], "unexpected partial census")
        seen[key] = r
    require(set(seen) == set(product(SCENES, WIDTHS, LENGTHS)), "incomplete checks")
    for k, b in product(WIDTHS, LENGTHS):
        a, z = (seen[s,k,b] for s in ("open","shuffle"))
        for name in a.keys() - {"scene", "test_busy", "wide_busy"}:
            require(a[name] == z[name], (k, b, name))
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("registers", regs or "unavailable")
    return seen


def read(logs):
    data = {}
    for k in WIDTHS:
        for r in rows(logs["k"+str(k)]):
            key = r["scene"], k, int(r["batches"]), int(r["launch"]), int(r["round"])
            cell = {m: float(r[m]) for m in METHODS[k]}
            require(key not in data and all(isfinite(v) and v > 0 for v in cell.values()), key)
            data[key] = cell
    require(set(data) == set(product(SCENES, WIDTHS, LENGTHS, LAUNCHES, ROUNDS)), "missing trials")
    return data


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        compile_study(tmp, args.sdk.resolve())

        def run(*cmd):
            text = subprocess.check_output([tmp/"depth.exe", *cmd], cwd=tmp, text=True)
            if any(s in text for s in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(text[:1200])
            return text

        logs = {k: run(k) for k in ("check", "stats")}
        audit(logs)
        if args.check_only:
            return None
        logs.update(pack(run("run", str(13873+i)) for i in LAUNCHES))
        return logs


def summary(data):
    results = {}
    for s, k, b in product(SCENES, WIDTHS, LENGTHS):
        for m in METHODS[k]:
            groups = [[data[s,k,b,i,r][m] for r in ROUNDS] for i in LAUNCHES]
            launches = list(map(median, groups))
            flat = sorted(t for times in groups for t in times)
            results[s,k,b,m] = median(launches), flat[ceil(.95*len(flat))-1], launches
    return results


def report(logs, detail):
    checks = audit(logs)
    stats = summary(read(logs))
    for k, s in product(WIDTHS, SCENES):
        marks = checks[s,k,8]
        print(s, k, "solved", marks["test_solved"], "quick max", marks["quick_max"])
        for b in LENGTHS:
            def value(m):
                return stats[s,k,b,m][0]
            direct = min((m for m, p, proof in paths(k) if not proof and p != 5), key=value)
            bound = min((m for m, _, proof in paths(k) if proof), key=value)
            wins = sum(x < y for x, y in zip(stats[s,k,b,bound][2], stats[s,k,b,direct][2], strict=True))
            print(f"  {b} {direct} {value(direct):.3f} vs {bound} {value(bound):.3f} us "
                  f"{100*(1-value(bound)/value(direct)):+.2f}% {wins}/5")
            if detail:
                for m in METHODS[k]:
                    center, p95, launches = stats[s,k,b,m]
                    print(f"    {m:14} {center:.3f} p95 {p95:.3f}", launches)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--read", type=Path, default=ROOT/"results")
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
        logs = {k: (a.read/(k+".csv")).read_text(encoding="utf8") for k in FILES}
    report(logs, a.detail)
    if a.save:
        a.save.mkdir(parents=True)
        for name, content in logs.items():
            (a.save/(name+".csv")).write_text(content, encoding="utf8", newline="\n")
