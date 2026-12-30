"""Replay recorded irregular spatial bin results, or explicitly build, verify and time fresh ones."""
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
import sys

ROOT = Path(__file__).resolve().parent
FILES = ("check","stats","timings")
FIELDS = ("ordered","shuffled","contact","repeat","patches","skew","hot")
FINE = "--fine" in sys.argv
WIDTHS = (8,16,32) if FINE else (32,64,128)
METHODS = ["direct","wide"]+[f"{alg}{w}{ext}" for w,alg,ext in
                                product(WIDTHS,("twice","rank","wave"),("","Wide"))]
LAUNCHES, ROUNDS = range(1,6), range(7)
N = 131072


def compile_study(tmp, sdk):
    src = ROOT.parent/"depth-textures"/"filter.slang"

    def run(*args):
        subprocess.run(args, check=True, cwd=tmp)

    def shader(name,entry,file,*flags):
        dst = name+".spv"
        run(sdk/"Bin/slangc.exe",file,"-target","spirv","-entry",entry,"-profile","sm_6_6",
            "-O3",*flags,"-o",dst)
        run(sdk/"Bin/spirv-val.exe","--target-env","vulkan1.2",dst)

    for stage in ("build","extend","direct","wide","index","indexWide"):
        proof = 2 if stage in ("wide","indexWide") else 0
        repack = 2 if stage.startswith("index") else 0
        shader(stage,stage if stage in ("build","extend") else "filterDepth",src,
               "-DK=7","-DPATH=2",f"-DPROOF={proof}",f"-DREPACK={repack}")
    for shift in (w.bit_length()-1 for w in WIDTHS):
        file = ROOT/"bins.slang"
        if FINE:
            shader(f"offset{shift}","scanBlocks",file,f"-DSHIFT={shift}","-DKEEP=0")
            shader(f"upper{shift}","scanBlocks",file,f"-DSHIFT={shift}","-DKEEP=0","-DSECOND=1")
        else:
            shader(f"offset{shift}","offsets",file,f"-DSHIFT={shift}","-DKEEP=0")
        for keep,suffix in enumerate(("A","R","W")):
            flags = (f"-DKEEP={keep}",f"-DSHIFT={shift}",f"-DFINE={int(FINE)}")
            shader(f"count{shift}{suffix}","countCells",file,*flags)
            shader(f"place{shift}{suffix}","place",file,*flags)
    run("cl.exe","/O2","/EHsc","/arch:AVX2","/std:c++17","/nologo",f"/I{sdk/'Include'}",
        *(["/DFINE"] if FINE else []),ROOT/"bins.cpp","/link",f"/LIBPATH:{sdk/'Lib'}","vulkan-1.lib")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(text):
    reader = csv.DictReader(io.StringIO(text), strict=True)
    for r in reader:
        require(None not in r and None not in r.values(), "malformed CSV")
        yield r


def audit(logs):
    data = {}
    for r in rows(logs["check"]):
        s,w = r["scene"],int(r["width"])
        bins = (2048//w)**2
        duplicates,mixed,unresolved,empty,peak,atomics = v = tuple(int(r[k]) for k in
                                      ("duplicates","mixed","unresolved","empty","peak","model_atomics"))
        require((s,w) not in data and N//4 <= duplicates < N and
                0 <= mixed <= unresolved <= N and 0 <= empty < bins and
                N//32 <= atomics <= N and N <= (bins-empty)*peak and peak+bins-empty-1 <= N, (s,w))
        if s == "hot" and w >= 16:
            require(peak == N and empty+1 == bins and atomics == N//32, w)
        if s == "hot" and w == 8:
            require(empty+4 == bins and N//4 <= peak < N, w)
        data[s,w] = v
    require(set(data) == set(product(FIELDS,WIDTHS)), "missing census")
    for w in WIDTHS:
        require(data["ordered",w][:5] == data["shuffled",w][:5], "different inputs")
    for s in FIELDS:
        require(len({data[s,w][:3] for w in WIDTHS}) == 1, "different queries")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("registers", regs or "unavailable")
    return data


def pack(streams):
    data = {}
    for launch,stream in enumerate(streams,1):
        for r in rows(stream):
            key = r["scene"],launch,int(r["round"])
            cell = data.setdefault(key,{})
            m = r["method"]
            require(m in METHODS and m not in cell, key)
            cell[m] = r["us"]
    out = io.StringIO()
    w = csv.writer(out,lineterminator="\n")
    w.writerow(["scene","launch","round",*METHODS])
    for key,cell in sorted(data.items()):
        w.writerow([*key,*(cell[m] for m in METHODS)])
    return out.getvalue()


def summary(logs):
    data = {}
    for r in rows(logs["timings"]):
        key = r["scene"],int(r["launch"]),int(r["round"])
        v = {m:float(r[m]) for m in METHODS}
        require(key not in data and all(isfinite(t) and t > 0 for t in v.values()),key)
        data[key] = v
    require(set(data) == set(product(FIELDS,LAUNCHES,ROUNDS)), "incomplete timings")
    times = {}
    for s,m in product(FIELDS,METHODS):
        blocks = [[data[s,i,r][m] for r in ROUNDS] for i in LAUNCHES]
        launches = list(map(median,blocks))
        flat = sorted(t for group in blocks for t in group)
        times[s,m] = median(launches),flat[ceil(.95*len(flat))-1],launches
    return times


def report(logs,detail):
    counts = audit(logs)
    stats = summary(logs)
    print("Total us", *METHODS)
    for s in FIELDS:
        print(s,*(stats[s,m][0] for m in METHODS))
        for w in WIDTHS:
            print("  width",w,"duplicates, mixed, unresolved, empty, peak, modeled atomics",*counts[s,w])
        if detail:
            base = min(("direct","wide"),key=lambda m:stats[s,m][0])
            cost,_,y = stats[s,base]
            for m in METHODS:
                t,p95,x = stats[s,m]
                wins = sum(a<b for a,b in zip(x,y,strict=True))
                print(f"  {m:13} {t:.3f} p95 {p95:.3f} vs {base} {100*(1-t/cost):+.2f}% {wins}/5",x)


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        compile_study(tmp, args.sdk.resolve())

        def run(*cmd):
            text = subprocess.check_output([tmp/"bins.exe", *cmd], cwd=tmp, text=True)
            if any(s in text for s in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(text[:1200])
            return text

        logs = {k: run(k) for k in ("check", "stats")}
        audit(logs)
        if args.check_only:
            return None
        logs["timings"] = pack(run("run", str(78205+i)) for i in LAUNCHES)
        return logs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--fine", action="store_true", help="use the two-pass scan and finer bins")
    p.add_argument("--read", type=Path, default=ROOT/("fine" if FINE else "results"))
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
