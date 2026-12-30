"""Compare analytic integration strategies and inspect the overlap graphs."""
import argparse
import csv
import io
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median, mean
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
METHODS = "clip contour subsets inside prune parts tight cycle refine".split()
CASES = "scattered overlap mesh crowd texture sliver chain islands mixed needles outside paint dense".split()
VIEWS = range(24)
ROUNDS, LAUNCHES = range(13), range(1,6)
BATCH = 192


def require(value, reason):
    if not value:
        raise ValueError(reason)


def rows(raw):
    for row in csv.DictReader(io.StringIO(raw), strict=True):
        require(None not in row and None not in row.values(), "columns")
        yield row


def audit(raw):
    evidence = {}
    errors = []
    for r in rows(raw):
        key = r["scene"], int(r["view"])
        n = int(r["n"])
        require(1 <= n <= 7 and key not in evidence and
                -1e-10 <= float(r["truth"]) <= float(r["full"])+1e-10, key)
        graph = {}
        for p in ("box","sat"):
            values = tuple(int(r[p+"_"+k]) for k in ("edges","false","parts","large","triples"))
            edges, loose, parts, large, triples = graph[p] = values
            require(0 <= loose <= edges <= n*(n-1)//2 and 0 <= triples <= large <= parts <= n, key)
        a,b = graph["box"],graph["sat"]
        require(a[0]-b[0] == a[1]-b[1] >= 0 and b[2] >= a[2], "refinement")
        errors.extend(float(r[m]) for m in METHODS)
        evidence[key] = graph
    require(set(evidence) == set(product(CASES,VIEWS)), "incomplete checks")
    require(all(0 <= e < 1e-9 for e in errors), "numeric error")
    print("Maximum absolute error", max(errors))
    return evidence


def acquire(folder, check):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        subprocess.run(["cl.exe","/nologo","/std:c++17","/O2","/arch:AVX2","/EHsc","/fp:precise",
                        "/W4", ROOT/"groups.cpp"], cwd=tmp, check=True)
        def run(arg):
            return subprocess.check_output([tmp/"groups.exe",str(arg)],cwd=tmp,text=True)
        raw = run("check")
        audit(raw)
        if check:
            return
        archive = io.StringIO()
        out = csv.writer(archive,lineterminator="\n")
        out.writerow(["scene","round","launch",*METHODS])
        for launch in LAUNCHES:
            times = {}
            for r in rows(run(49001+launch)):
                key = r["scene"],int(r["round"])
                t = times.setdefault(key,{})
                method = r["method"]
                require(method in METHODS and method not in t, "method")
                t[method] = int(r["batch_ns"])
            for key,t in sorted(times.items()):
                out.writerow([*key,launch,*(t[m] for m in METHODS)])
        read(archive.getvalue())
        folder.mkdir(parents=True)
        for name,s in (("check",raw),("timings",archive.getvalue())):
            (folder/(name+".csv")).write_text(s,encoding="utf8",newline="\n")


def read(raw):
    times = {}
    for r in rows(raw):
        key = r["scene"],int(r["round"]),int(r["launch"])
        t = [int(r[m])/BATCH for m in METHODS]
        require(key not in times and all(isfinite(v) and v > 0 for v in t), key)
        times[key] = t
    require(set(times) == set(product(CASES,ROUNDS,LAUNCHES)), "missing samples")
    data = {}
    for s in CASES:
        for i,m in enumerate(METHODS):
            launches = [median(times[s,r,l][i] for r in ROUNDS) for l in LAUNCHES]
            p95 = sorted(times[s,r,l][i] for r,l in product(ROUNDS,LAUNCHES))[61]
            data[s,m] = median(launches), p95, launches
    return data


def report(path,detail):
    graphs = audit((path/"check.csv").read_text(encoding="utf8"))
    times = read((path/"timings.csv").read_text(encoding="utf8"))
    print("Per view: edges, false edges, components, large components, components with a 3-cycle")
    print("Median ns", *METHODS)
    for s in CASES:
        print(s,*(round(times[s,m][0],2) for m in METHODS))
        for p in ("box","sat"):
            print(" ",p,*(round(mean(graphs[s,i][p][k] for i in VIEWS),3) for k in range(5)))
        if detail:
            for m in METHODS:
                t,tail,values = times[s,m]
                print(f"  {m:8} {t:.3f} p95 {tail:.3f} ns", values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", type=Path, help="new results directory")
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    if args.run and args.run.exists():
        parser.error("choose a fresh directory")
    if args.run or args.check_only:
        acquire(args.run,args.check_only)
    if not args.check_only:
        report(args.run or ROOT/"results",args.detail)
