"""Check varying fallback density and placement, or explicitly record a new CPU/GPU suite."""
import argparse
import csv
import io
from itertools import product
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import tempfile

from build import compile_study

ROOT = Path(__file__).resolve().parent
N = 131072
SIZES = (2048, N)
PRIMARY, SECONDARY = 714323, 908327
CASES = [(PRIMARY, "block", k) for k in (0, 32)]
for k in (1, 4, 8, 16):
    CASES.extend((PRIMARY, shape, k) for shape in ("block", "even", "chunk", "random"))
    CASES.append((SECONDARY, "random", k))
METHODS = {"gpu": "full native fused4 wide branch hybrid fused8 fusedHybrid".split(),
           "cpu": "row pop guard convert prepared".split()}
LENGTHS, LAUNCHES, ROUNDS = (1, 2, 4, 8), range(1, 6), range(5)
FILES = ["check", "stats"] + [dev+str(n) for dev, n in product(METHODS, SIZES)]
GROUPS = {"cpu": ("row", "pop", "guard", "convert"),
          "gpu": ("full", "native", "fused4", "fused8", "fusedHybrid"),
          "ready": ("wide", "branch", "hybrid")}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def rows(raw):
    return csv.DictReader(io.StringIO(raw), strict=True)


def case(row):
    return int(row["seed"]), row["shape"], int(row["per32"])


def pack(streams):
    tables = {(dev, n): {} for dev, n in product(METHODS, SIZES)}
    for launch, raw in enumerate(streams, 1):
        for r in rows(raw):
            dev, n = r["device"], int(r["tiles"])
            key = (*case(r), int(r["batches"]), launch, int(r["round"]))
            cell = tables[dev, n].setdefault(key, {})
            m = r["method"]
            require(m in METHODS[dev] and m not in cell, key)
            cell[m] = r["total_us"]
    out = {}
    for (dev, n), data in tables.items():
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "shape", "per32", "batches", "launch", "round", *METHODS[dev]])
        for key, cell in sorted(data.items()):
            writer.writerow([*key, *(cell[m] for m in METHODS[dev])])
        out[dev+str(n)] = stream.getvalue()
    return out


def audit(logs):
    evidence = {}
    for r in rows(logs["check"]):
        n, c, batch = int(r["tiles"]), case(r), int(r["batch"])
        hits = c[2]*N//32
        v = tuple(int(r[k]) for k in ("busy8", "busy32", "one", "few", "heavy"))
        eight, waves, one, few, heavy = v
        require((n, c, batch) not in evidence and min(v) >= 0 and waves == one+few+heavy and
                waves <= N//32 and waves <= eight <= 4*waves and eight <= hits <= 8*eight and
                one+2*few+5*heavy <= hits <= one+4*few+32*heavy, r)
        if c[1] == "block":
            require(waves == hits//32 and eight == hits//8 and heavy == waves, r)
        if c[1] == "chunk":
            require(eight == hits//8 and heavy == waves, r)
        if c[1] == "even":
            require(waves == N//32 and (one if c[2] == 1 else few if c[2] <= 4 else heavy) == waves, r)
        evidence[n, c, batch] = v
    require(set(evidence) == set(product(SIZES, CASES, range(8))), "missing census")
    for c, batch in product(CASES, range(8)):
        require(evidence[2048, c, batch] == evidence[N, c, batch], "mask changed with depth size")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"]) if r["statistic"] == "Register Count"}
    print("registers", regs or "unavailable")
    return evidence


def read(logs):
    data = {}
    for dev, n in product(METHODS, SIZES):
        for r in rows(logs[dev+str(n)]):
            key = (dev, n, case(r), int(r["batches"]), int(r["launch"]), int(r["round"]))
            cell = {m: float(r[m]) for m in METHODS[dev]}
            require(key not in data and all(isfinite(t) and t > 0 for t in cell.values()), key)
            data[key] = cell
    require(set(data) == set(product(METHODS, SIZES, CASES, LENGTHS, LAUNCHES, ROUNDS)), "incomplete study")
    return data


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        compile_study(tmp, args.sdk.resolve())

        def run(*cmd):
            text = subprocess.check_output([tmp/"sequences.exe", *cmd], cwd=tmp, text=True)
            if any(s in text for s in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(text[:1200])
            return text

        logs = {k: run(k) for k in ("check", "stats")}
        audit(logs)
        if args.check_only:
            return None
        logs.update(pack(run("run", str(36671+i)) for i in LAUNCHES))
        return logs


def fit(x, y):
    """Small least-squares problem. Solve the normal equations with pivoting."""
    cols = list(zip(*x))
    dot = lambda a, b: sum(u*v for u, v in zip(a, b, strict=True))
    a = [[dot(row, col) for col in cols]+[dot(row, y)] for row in cols]
    for i in range(len(a)):
        pivot = max(range(i, len(a)), key=lambda j: abs(a[j][i]))
        a[i], a[pivot] = a[pivot], a[i]
        require(abs(a[i][i]) > 1e-9, "singular fit")
        a[i] = [v/a[i][i] for v in a[i]]
        for j in range(len(a)):
            if j != i:
                a[j] = [v-a[j][i]*w for v, w in zip(a[j], a[i])]
    return [row[-1] for row in a]


def replay(results, evidence, family, n, model):
    """Fit only on equal-per-wave and whole-wave fixtures. Score irregular masks."""
    methods = GROUPS[family]
    training = [c for c in CASES if c[1] in ("block", "even")]
    held = [c for c in CASES if c[1] in ("random", "chunk")]
    require(len(training) == 10 and len(held) == 12, "split")
    device = "cpu" if family == "cpu" else "gpu"
    predictions = {}
    for batches in LENGTHS:
        def features(c):
            x = [1, c[2]/32]
            if model in ("busy", "bins"):
                counts = [evidence[n, c, b] for b in range(batches)]
                mask = lambda k: mean(v[k] for v in counts)
                x.append(mask(0)/(N//8) if device == "cpu" else mask(1)/(N//32))
                if model == "bins" and device == "gpu":
                    x.extend([mask(2)/(N//32), mask(3)/(N//32)])
            return x

        for m in methods:
            y = [results[device, n, c, batches, m] for c in training]
            coefs = fit([features(c) for c in training], y)
            for c in held:
                pred = sum(u*v for u, v in zip(features(c), coefs, strict=True))
                predictions[c, batches, m] = mean(y) if model == "fixed" else pred
    selected = best = 0
    errors = {m: [] for m in methods}
    misses = 0
    for c, batches in product(held, LENGTHS):
        measured = {m: results[device, n, c, batches, m] for m in methods}
        pick = min(methods, key=lambda m: predictions[c, batches, m])
        selected += measured[pick]
        best += min(measured.values())
        for m in methods:
            errors[m].append(abs(predictions[c, batches, m]/measured[m]-1))
        misses += int(measured[pick] > min(measured.values()))
    return selected, best, misses, {m: 100*mean(v) for m, v in errors.items()}


def report(logs, detail):
    evidence, data = audit(logs), read(logs)
    results = {}
    print(sum(len(v) for v in data.values()), "complete sequence timings")
    for dev, n in product(METHODS, SIZES):
        print(dev, n, "seed shape hard-per-32 batches", *METHODS[dev])
        for c, batches in product(CASES, LENGTHS):
            times = {}
            for m in METHODS[dev]:
                runs = [[data[dev, n, c, batches, i, r][m] for r in ROUNDS] for i in LAUNCHES]
                value = median(map(median, runs))
                results[dev, n, c, batches, m] = times[m] = value
                if detail:
                    pool = sorted(t for run in runs for t in run)
                    print(f"   {m} {value:.3f} us, p95 {pool[ceil(.95*len(pool))-1]:.3f}")
            if detail or (batches == 8 and c[0] == PRIMARY):
                print(*c, batches, *(f"{t:.3f}" for t in times.values()))
    for family, n in product(GROUPS, SIZES):
        for model in ("fixed", "density", "busy", "bins"):
            if family == "cpu" and model == "bins":
                continue
            selected, best, misses, errors = replay(results, evidence, family, n, model)
            print(f"{family} {n} {model} replay total {selected:.2f} vs {best:.2f} us, "
                  f"{100*(selected/best-1):.3f}% above hindsight, {misses}/48 misses")
            if detail:
                print("   mean absolute percent errors", {m: round(x, 3) for m, x in errors.items()})
    return results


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
