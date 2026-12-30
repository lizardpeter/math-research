"""Replay recorded texture order results, or explicitly build, verify and time fresh ones."""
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

ROOT = Path(__file__).resolve().parent
FILES = ("check","stats","timings")
METHODS = "direct wide record recordWide index indexWide".split()
FIELDS = ("open", "repeat", "contact")
STRIDES = (1,2,4,8,16,32,64,256,1024,4096)
LAYOUTS = list(product(("stride","groups"), STRIDES))
LAYOUTS += [("random", n) for n in (32,128,512,1024,4096,16384,131072)]
CASES = [(s,t,w) for s in FIELDS for t,w in LAYOUTS]
LAUNCHES, ROUNDS = range(1,6), range(7)
N = 131072


def compile_study(tmp, sdk):
    src = ROOT.parent/"depth-textures"/"filter.slang"

    def run(*args):
        subprocess.run(args, check=True, cwd=tmp)

    def shader(name, entry, source=src, *flags):
        dst = name+".spv"
        run(sdk/"Bin/slangc.exe", source, "-target", "spirv", "-entry", entry, "-profile", "sm_6_6",
            "-O3", "-DK=7", "-DPATH=2", *flags, "-o", dst)
        run(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", dst)

    for stage in ("build", "extend"):
        shader(stage, stage, src, "-DPROOF=0")
    for i, name in enumerate(METHODS):
        shader(name, "filterDepth", src, f"-DPROOF={2*(i%2)}", f"-DREPACK={i//2}")
    for mode, flag in (("placeIndex", 0), ("placeRecord", 1)):
        shader(mode,"place",ROOT/"repack.slang",f"-DRECORD={flag}")
    run("cl.exe", "/O2", "/EHsc", "/arch:AVX2", "/std:c++17", "/nologo", f"/I{sdk/'Include'}",
        ROOT/"order.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(text):
    reader = csv.DictReader(io.StringIO(text), strict=True)
    for r in reader:
        require(None not in r and None not in r.values(), "malformed CSV")
        yield r


def case(r):
    return r["scene"],r["kind"],int(r["width"])


def audit(logs):
    counts = {}
    for r in rows(logs["check"]):
        key = case(r)
        unresolved, busy, tiles, regions = v = tuple(int(r[x]) for x in
                                                    ("unresolved","busy","blocks32","blocks256"))
        require(key not in counts and 0 <= busy <= N//32 and busy <= unresolved <= 32*busy and
                N//32 <= tiles <= 4*N and N//256 <= regions <= tiles <= 8*regions, key)
        counts[key] = v
    require(set(counts) == set(CASES), "missing coverage data")
    for s in FIELDS:
        require(len({counts[s,t,w][0] for t,w in LAYOUTS}) == 1, "fallback total changed")
        require(counts[s,"stride",1] == counts[s,"random",32], "in-group shuffle")
        for w in STRIDES:
            require(counts[s,"stride",w][:3] == counts[s,"groups",w][:3], "group content")
    regs = {r["pipeline"]: int(r["value"]) for r in rows(logs["stats"])
            if r["statistic"] == "Register Count"}
    print("registers", regs or "unavailable")
    return counts


def pack(streams):
    data = {}
    for launch, stream in enumerate(streams,1):
        for r in rows(stream):
            key = *case(r),launch,int(r["round"])
            cell = data.setdefault(key,{})
            m = r["method"]
            require(m in METHODS and m not in cell, key)
            cell[m] = r["us"]
    out = io.StringIO()
    w = csv.writer(out,lineterminator="\n")
    w.writerow(["scene","kind","width","launch","round",*METHODS])
    for key, cell in sorted(data.items()):
        w.writerow([*key,*(cell[m] for m in METHODS)])
    return out.getvalue()


def summary(logs):
    data = {}
    for r in rows(logs["timings"]):
        key = case(r),int(r["launch"]),int(r["round"])
        v = {m:float(r[m]) for m in METHODS}
        require(key not in data and all(isfinite(t) and t > 0 for t in v.values()), key)
        data[key] = v
    require(set(data) == set(product(CASES, LAUNCHES, ROUNDS)), "incomplete timings")
    times = {}
    for key,m in product(CASES,METHODS):
        blocks = [[data[key,i,r][m] for r in ROUNDS] for i in LAUNCHES]
        launches = list(map(median,blocks))
        flat = sorted(t for group in blocks for t in group)
        times[*key,m] = median(launches),flat[ceil(.95*len(flat))-1],launches
    return times


def report(logs,detail):
    counts = audit(logs)
    results = summary(logs)
    print("scene kind width unresolved busy mean blocks per 32 and 256 queries", *METHODS)
    for key in CASES:
        unresolved, busy, blocks, regions = counts[key]
        print(*key,unresolved,busy,round(blocks/4096,2),round(regions/512,2),
              *(results[*key,m][0] for m in METHODS))
        if detail:
            for m in METHODS:
                t,p95,x = results[*key,m]
                base,_,y = results[*key,"direct"]
                wins = sum(a < b for a,b in zip(x,y,strict=True))
                print(f"  {m:10} {t:.3f} p95 {p95:.3f} us {100*(1-t/base):+.2f}% {wins}/5",x)


def acquire(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        compile_study(tmp, args.sdk.resolve())

        def run(*cmd):
            text = subprocess.check_output([tmp/"order.exe", *cmd], cwd=tmp, text=True)
            if any(s in text for s in ("VUID-", "Validation Error", "SYNC-HAZARD")):
                raise ValueError(text[:1200])
            return text

        logs = {k: run(k) for k in ("check", "stats")}
        audit(logs)
        if args.check_only:
            return None
        logs["timings"] = pack(run("run", str(89107+i)) for i in LAUNCHES)
        return logs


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
