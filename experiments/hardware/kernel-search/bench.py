"""Choose a compiled 4x4 panel shader using three calibration workloads."""
from itertools import product
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows, summary

TRAIN = ["flat","moving","scatter"]
HOLD = ["near","offset","sparse","ragged","noise"]
CASES = TRAIN + HOLD
SHADERS = [("grid","../differential-tiles/tiles.slang","measure",["MODE=7"])]
for w,f,a,r in product(range(3),range(3),range(2),range(2)):
    SHADERS.append((f"v{w}{f}{a}{r}","search.slang","candidate",
                    [f"WALK={w}",f"FORMULA={f}",f"AXIS={a}",f"REDUCE={r}"]))
METHODS = [row[0] for row in SHADERS]


def prepare(tmp):
    (tmp/"names.txt").write_text("\n".join(METHODS)+"\n",encoding="ascii")


def audit(logs):
    raw = list(rows(logs["check"]))
    by = {(r["case"],r["method"]): r for r in raw}
    require(len(raw)==len(by)==len(CASES)*len(METHODS),"coverage")
    keys = "diffuse_peak highlight_peak highlight_delta reference_change".split()
    for c,m in product(CASES,METHODS):
        r = by[c,m]
        require(int(r["count"])==131072 and int(r["taps"])==16 and int(r["over"])==0,"fixture")
        errors = [float(r[k]) for k in keys]
        require(all(math.isfinite(e) and 0<=e<=limit
                    for e,limit in zip(errors,[1e-5,2e-5,2e-5,2e-5])),(c,m))
        if m=="grid":
            require(errors[2:]==[0,0],"reference changed")
    print("Validated",len(by),"case and pipeline combinations.")
    if "timing" not in logs:
        return
    t = summary(logs["timing"],CASES,METHODS,5,5)

    def cost(m,scenes):
        return sum(t[c,m][0] for c in scenes)

    def select(options):
        # The original kernel participates. Never look at holdout timings to select.
        return min(options,key=lambda m: (cost(m,TRAIN),m))

    winner = select(METHODS)
    print("Calibration winner",winner)
    regs = {r["pipeline"]:r["value"] for r in rows(logs["stats"])
            if r["statistic"]=="Register Count"}
    for m in dict.fromkeys(["grid","v0000",winner]+
                           [select([m for m in METHODS[1:] if m[i]==str(j)])
                            for i in (1,2) for j in range(3)]):
        print(m,"registers",regs.get(m,"unknown"),"train us",round(cost(m,TRAIN),3),
              "holdout us",round(cost(m,HOLD),3))
    for c in HOLD:
        x,p95,a = t[c,winner]
        base,_,b = t[c,"grid"]
        print(c,winner,f"{100*(1-x/base):+.2f}% vs grid",sum(x<y for x,y in zip(a,b)),
              "of 5 wins, p95",p95)


if __name__ == "__main__":
    main(ROOT,__doc__,audit,CASES,METHODS,5,5,SHADERS,prepare=prepare)
