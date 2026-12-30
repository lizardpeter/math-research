"""Can a depth interval fix the width of a soft shadow before searching for blockers?"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

SCENES = "open shuffle contact bands thin wide steps rough seam".split()
CASES = [c+str(b) for b in (1,8) for c in SCENES]
METHODS = "full wide tight late empty near pinned hybrid".split()
SHADERS = [(m,"contact.slang",m,["TEST=0"]) for m in ("build","grow")]
SHADERS += [(m,"contact.slang","query",[f"TEST={i}"]) for i,m in enumerate(METHODS)]


def audit(logs):
    raw = list(rows(logs["check"]))
    by = {(r["case"],r["method"]): r for r in raw}
    require(len(raw) == len(by) == len(CASES)*len(METHODS), "coverage")
    for c in CASES:
        for m in METHODS:
            r = by[c,m]
            keys = "count broad extra fixed r7 mixed".split()
            require(all(r[k] == by[c,"full"][k] for k in keys), "input mismatch")
            n,broad,extra,fixed,r7,mixed = [int(r[k]) for k in keys]
            require(n==int(c[-1])*131072 and min(broad,extra,fixed,r7,mixed)>=0,"counts")
            require(max(broad+extra+mixed,broad+fixed,r7+fixed)<=n,"bounds")
            wrong,peak = int(r["wrong"]),float(r["peak"])
            require(0<=wrong<=n and 0<=peak<=1 and (peak>0)==(wrong>0),"error")
            if m!="empty":
                require(wrong==0,(c,m))
            if c=="thin8":
                require(fixed==n and (m!="empty" or wrong>0),"missed blockers")
            if c=="wide8":
                require(r7>0,"radius saturation")
        print(c,"early",broad,"further",extra,"mixed bounds with radius one",fixed,
              "misses",by[c,"empty"]["wrong"])


if __name__ == "__main__":
    main(ROOT,__doc__,audit,CASES,METHODS,5,5,SHADERS)
