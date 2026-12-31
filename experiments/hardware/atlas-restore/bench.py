"""Partial D32 shadow atlas restores. Runs offline on Windows or replays CSVs."""
import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import statistics as st
import subprocess
import sys
import tempfile
from itertools import product

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import compile_study, require, rows, table

HOLDOUT = "--holdout" in sys.argv
CASES = "small walk rush wide pair crowd overlap depart edge near unknown reassign many tiny".split()
METHODS = "full both previous split aligned".split()
NEGATIVE = {("rush", "current"), ("depart", "current"), ("reassign", "noreset")}
if HOLDOUT:
    CASES = "h64 h128 h256 h512 h1024 packed sparse scatter offaxis handoff clipped crowded".split()
    METHODS = ["full","previous","split","cost"]
    NEGATIVE = {("handoff", "current"), ("handoff", "noreset")}
SHADERS = [(k, "atlas.slang", k, []) for k in ("caster", "compare")]


def check(raw):
    expected = set(product(CASES, METHODS)) | NEGATIVE
    seen = set()
    for r in rows(raw):
        key = r["case"], r["method"]
        require(key in expected and key not in seen, key)
        seen.add(key)
        frames, pixels, rects, wrong, peak = (
            int(r[k]) for k in ("frames", "pixels", "rects", "wrong", "peak")
        )
        require(frames == 8 and 0 < rects <= pixels <= 4096**2 * frames, key)
        require(0 <= peak <= wrong <= peak * frames and peak <= 4096**2, key)
        require((wrong > 0) == (key in NEGATIVE), key)
    require(seen == expected, "depth coverage")


def analyze(raw):
    vals = defaultdict(list)
    unique = set()
    for r in rows(raw):
        key = (r["case"], r["method"], int(r["launch"]), int(r["round"]))
        require(key not in unique, key)
        unique.add(key)
        data = [float(r[k]) for k in ("us", "plan_us", "record_us", "pixels", "rects")]
        require(all(math.isfinite(v) and v > 0 for v in data), key)
        vals[key[:3]].append(data)
    require(unique == set(product(CASES, METHODS, range(5), range(9))), "timing coverage")
    output = [["case","method","gpu_us","p95_us","saved_pct","wins","plan_us","record_us",
               "copy_pct","rectangles_per_frame"]]
    for label in CASES:
        for method in METHODS:
            groups = [vals[label,method,i] for i in range(5)]
            for i, group in enumerate(groups):
                require(len({tuple(row[3:]) for row in group}) == 1, label)
                require(group[0][3] <= vals[label,"full",i][0][3], "repeated area")
            medians = [[st.median(col) for col in zip(*g)] for g in groups]
            gpu,plan,rec,pixels,rects = (st.median(c) for c in zip(*medians))
            times = sorted(r[0] for g in groups for r in g)
            if method == "full":
                control = gpu
                centers = medians
                area = pixels
            wins = sum(r[0]<b[0] for r,b in zip(medians,centers))
            output.append([label, method, f"{gpu:.4f}", f"{times[42]:.4f}",
                           f"{100*(1-gpu/control):.2f}", wins, f"{plan:.4f}", f"{rec:.4f}",
                           f"{100*pixels/area:.3f}", f"{rects/8:.3f}"])
    return table(output)


def pack(streams):
    header = ["case","launch","round","method","us","plan_us","record_us","pixels","rects"]
    records = [header]
    for i, stream in enumerate(streams):
        for row in rows(stream):
            records.append([i if key == "launch" else row[key] for key in header])
    return table(records)


def save(folder, proof, timing):
    check(proof)
    report = analyze(timing)
    folder.mkdir(parents=True)
    for f, text in (("check",proof),("timing",timing),("summary",report)):
        (folder/(f+".csv")).write_text(text,encoding="utf-8",newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout",action="store_true",help="test area plus rectangle count, one submission per frame")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run",action="store_true")
    group.add_argument("--check-only",action="store_true")
    parser.add_argument("--save",type=Path)
    parser.add_argument("--read",type=Path,default=ROOT/("holdout" if HOLDOUT else "results"))
    args = parser.parse_args()
    if args.save and (not args.run or args.save.exists()):
        parser.error("use --save with --run and a fresh directory")
    if args.run or args.check_only:
        if os.environ.get("VK_INSTANCE_LAYERS"):
            parser.error("launch without forced layers. Validation runs separately.")
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            compile_study(ROOT,work,Path(os.environ["VULKAN_SDK"]),SHADERS, flags=["/DHOLDOUT"] if HOLDOUT else [])
            def invoke(*argv,validate=False):
                env = dict(os.environ)
                if validate:
                    env.update(VK_INSTANCE_LAYERS="VK_LAYER_KHRONOS_validation",
                               VK_LAYER_VALIDATE_SYNC="1")
                p = subprocess.run([work/"study.exe",*argv],cwd=work,env=env,
                                   text=True,capture_output=True,check=True)
                print(p.stderr.strip(),file=sys.stderr)
                require(not any(s in p.stdout+p.stderr for s in ("Validation Error","VUID-","Validation Warning")),
                        "Vulkan validation")
                return p.stdout
            proof=invoke("check",validate=True)
            check(proof)
            if args.check_only:
                print("Depth checks passed.")
                return
            timing=pack(invoke("run",str(i)) for i in range(5))
            if args.save:
                save(args.save,proof,timing)
    else:
        def read(name):
            return (args.read/(name+".csv")).read_text(encoding="utf-8")
        proof,timing=read("check"),read("timing")
        check(proof)
        require(analyze(timing)==read("summary"),"summary mismatch")
    print(analyze(timing),end="")


if __name__=="__main__":
    main()
