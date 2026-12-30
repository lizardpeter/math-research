"""Inspect archived CPU experiments or collect a verified run with MSVC."""
import argparse
import csv
import io
from itertools import product
from math import ceil
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
CASES = "empty still one repeat few rotate half all background switch pile singleTap".split()
METHODS = "depth lists fused dense slice cached promote".split()
FILES = ("check", "assembly", "timings")
LAUNCHES, ROUNDS = range(1,6), range(5)
OPS = "vpminsw vpcmpgtw vpacksswb vpmovmskb popcnt vptest".split()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def rows(raw):
    for r in csv.DictReader(io.StringIO(raw), strict=True):
        require(None not in r and None not in r.values(), "bad row")
        yield r


def assembly(path):
    # Count static sites within specific named procedures. Out-of-line
    # callees, lambdas and the number of dynamic executions are separate.
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["function", *OPS, "ymm_names", "ymm_stack_operands"])
    asm = path.read_text(errors="replace")
    for name, body in re.findall(r"^\S+ PROC\s*; (.*?)\n(.*?)^\S+\s+ENDP", asm, re.S|re.M):
        name = name.split(", COMDAT")[0]
        m = re.fullmatch(r"Scratch::frame<(\d)>", name)
        if m:
            label = "frame_"+METHODS[int(m[1])]
        elif name in ("Scratch::bins","baseMask","blocks","weight","stamp<1,1>","stamp<0,1>"):
            label = name
        else:
            continue
        code = "\n".join(s.split(";")[0] for s in body.lower().splitlines())
        ops = [len(re.findall(r"^\s*"+op+r"\b",code,re.M)) for op in OPS]
        registers = set(re.findall(r"\bymm\d+\b",code))
        stack = len(re.findall(r"ymmword ptr [^\n]*\[(?:rsp|rbp)[^]]*\]",code))
        w.writerow([label,*ops,len(registers),stack])
    return out.getvalue()


def audit(logs):
    checks = {}
    for r in rows(logs["check"]):
        s = r["case"]
        values = {k:int(v) for k,v in r.items() if k != "case"}
        require(s not in checks and min(values.values()) >= 0, s)
        require(values["added"]+values["removed"] <= values["changes"] <= 11*1536 and
                values["base_edits"] <= 11*2048 and values["ties"] <= values["coverage"] and
                values["peak"] <= 1536, s)
        checks[s] = values
    require(set(checks) == set(CASES), "cases")
    require(checks["pile"]["peak"] > 255 and checks["few"]["clear_errors"] > 0 and
            checks["singleTap"]["stale_errors"] > 0 and checks["all"]["added"] > 0 and
            not any(checks["empty"].values()), "stress cases")
    for s in CASES:
        c = checks[s]
        require(c["base_edits"] or not c["stale_errors"], "stale diagnostic")
        require(c["changes"] or not c["clear_errors"], "coverage diagnostic")
    sites = {r["function"]: r for r in rows(logs["assembly"])}
    if not sites:
        print("Named assembly sites unavailable in this build")
    for label,r in sites.items():
        require(all(int(v) >= 0 for k,v in r.items() if k != "function"),label)
    return checks


def read(logs):
    data = {}
    for r in rows(logs["timings"]):
        key = r["case"],int(r["launch"]),int(r["round"])
        cell = {m:int(r[m]) for m in METHODS}
        require(key not in data and min(cell.values()) > 0,key)
        data[key] = cell
    require(set(data) == set(product(CASES,LAUNCHES,ROUNDS)),"missing times")
    out = {}
    for s,m in product(CASES,METHODS):
        launches = [[data[s,i,r][m]/1000 for r in ROUNDS] for i in LAUNCHES]
        medians = list(map(median,launches))
        flat = sorted(x for l in launches for x in l)
        out[s,m] = median(medians),flat[ceil(.95*len(flat))-1],medians
    return out


def acquire(check):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        subprocess.run(["cl.exe","/nologo","/std:c++17","/O2","/arch:AVX2","/W4","/EHsc","/FAs",
                        ROOT/"layers.cpp"], cwd=tmp,check=True)

        def run(arg):
            return subprocess.check_output([tmp/"layers.exe",str(arg)],cwd=tmp,text=True)

        logs = {"check":run("check"), "assembly":assembly(tmp/"layers.asm")}
        audit(logs)
        if check:
            return None
        out = io.StringIO()
        w = csv.writer(out,lineterminator="\n")
        w.writerow(["case","launch","round",*METHODS])
        for launch in LAUNCHES:
            table = {}
            for r in rows(run(33195+launch)):
                key = r["case"],int(r["round"])
                v = table.setdefault(key,{})
                m = r["method"]
                require(m in METHODS and m not in v,key)
                v[m] = int(r["ns"])
            for (s,r),v in sorted(table.items()):
                w.writerow([s,launch,r,*(v[m] for m in METHODS)])
        logs["timings"] = out.getvalue()
        return logs


def report(logs,detail):
    checks = audit(logs)
    t = read(logs)
    print("12 frames in us",*METHODS)
    for s in CASES:
        print(s,*(round(t[s,m][0],1) for m in METHODS))
        if detail:
            print(checks[s])
            for m in METHODS:
                v,tail,series = t[s,m]
                ctrl,_,x = t[s,"fused"]
                wins = sum(a<b for a,b in zip(series,x,strict=True))
                print(f"  {m:8} {v:.3f} p95 {tail:.3f} us {100*(1-v/ctrl):+.2f}% vs fused {wins}/5")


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
