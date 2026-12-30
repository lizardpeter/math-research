"""Replay fixed and adaptive exception policies on unequal moving boxes."""
import argparse
import csv
import io
from itertools import product
from pathlib import Path
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = "equal steady few many rotate burst dense all large repeat storm".split()
METHODS = "grid zero scan32 scan96 scanAuto local32 local96 quarter unlimited localAuto".split()
METRICS = "ns p95_ns peak_ns builds exceptions largest visits budget_sum priced".split()
LAUNCHES, ROUNDS = range(1,6), range(5)
FILES = ("checks","timings")


def require(ok,why):
    if not ok:
        raise ValueError(why)


def rows(raw):
    for r in csv.DictReader(io.StringIO(raw),strict=True):
        require(None not in r and None not in r.values(),"columns")
        yield r


def size(s):
    return 640 if s=="equal" else 4096 if s in ("large","repeat","storm") else 2048


def audit(checks):
    seen = set()
    for r in rows(checks):
        s,t = key = r["scene"],int(r["tick"])
        n,c,lo,hi = (int(r[k]) for k in ("n","contacts","smallest","largest"))
        require(key not in seen and n==size(s) and 0<=c<=n*(n-1)//2 and
                (c>0 or (t and t%13!=6)) and 4<=lo<=hi<=20 and (lo==hi)==(s=="equal"),key)
        seen.add(key)
    require(seen == set(product(CASES,range(64))),"missing reference tick")


def read(logs):
    audit(logs["checks"])
    data = {}
    deterministic = {}
    for r in rows(logs["timings"]):
        s,m,i,j = key = r["scene"],r["method"],int(r["launch"]),int(r["round"])
        ns,tail,peak,builds,exceptions,largest,visits,budget,priced = v = tuple(int(r[k]) for k in METRICS)
        n = size(s)
        require(key not in data and 0<tail<=peak<=ns and 1<=builds<=64 and visits>=0 and
                0<=largest<=min(n,exceptions) and exceptions<=largest*(64-builds) and
                0<=budget<=64*n and 0<=priced<=64-builds,key)
        if not m.endswith("Auto"):
            cap = {"grid":0,"zero":0,"scan32":32,"scan96":96,"local32":32,
                   "local96":96,"quarter":n//4,"unlimited":n}[m]
            require(largest<=cap and budget==64*cap and priced==0 and
                    deterministic.setdefault((s,m),v[3:])==v[3:],key)
            if m == "unlimited":
                require(builds==1,"unlimited rebuild")
            if m == "grid":
                require(builds==64,"direct builds")
        data[key] = v
    require(set(data)==set(product(CASES,METHODS,LAUNCHES,ROUNDS)),"incomplete timing data")
    for s,cap in product(CASES,(32,96)):
        a,z=(deterministic[s,name+str(cap)] for name in ("scan","local"))
        require(a[:3]==z[:3], "same budget, different exceptions")
    summary = {}
    for s,m in product(CASES,METHODS):
        series = [[data[s,m,i,j] for j in ROUNDS] for i in LAUNCHES]
        values = [[median(v[k] for v in group) for group in series] for k in range(len(METRICS))]
        summary[s,m] = [median(x) for x in values],values[0]
    return summary


def acquire(check):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        subprocess.run(["cl.exe","/nologo","/std:c++17","/O2","/arch:AVX2","/W4","/EHsc",
                        ROOT/"adaptive.cpp"],cwd=tmp,check=True)
        def run(arg):
            return subprocess.check_output([tmp/"adaptive.exe",str(arg)],cwd=tmp,text=True)
        checks = run("check")
        audit(checks)
        if check:
            return
        stream = io.StringIO()
        w = csv.writer(stream,lineterminator="\n")
        w.writerow(["scene","method","launch","round",*METRICS])
        for i in LAUNCHES:
            for r in rows(run(82391+i)):
                w.writerow([r["scene"],r["method"],i,r["round"],*(r[k] for k in METRICS)])
        return {"checks":checks,"timings":stream.getvalue()}


def report(logs,detail):
    t = read(logs)
    print("64 ticks in us",*METHODS)
    for s in CASES:
        print(s,*(round(t[s,m][0][0]/1000,1) for m in METHODS))
        if detail:
            for m in METHODS:
                v,y = t[s,m]
                print(f"  {m:10} p95 tick {v[1]/1000:.2f} peak tick {v[2]/1000:.2f} us "
                      f"builds {v[3]} exceptions {v[4]} largest {v[5]} visits {v[6]} "
                      f"average budget {v[7]/64:.2f} timed ticks {v[8]}",y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run",type=Path,help="a new directory for measurements")
    group.add_argument("--check-only",action="store_true")
    parser.add_argument("--detail",action="store_true")
    args = parser.parse_args()
    if args.run and args.run.exists():
        parser.error("use a fresh output directory")
    if args.run or args.check_only:
        logs = acquire(args.check_only)
        if args.check_only:
            raise SystemExit(0)
    else:
        logs = {k:(ROOT/"results"/(k+".csv")).read_text(encoding="utf8") for k in FILES}
    report(logs,args.detail)
    if args.run:
        args.run.mkdir(parents=True)
        for k,text in logs.items():
            (args.run/(k+".csv")).write_text(text,encoding="utf8",newline="\n")
