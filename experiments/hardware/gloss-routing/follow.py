"""After the routing study, test a bound on the energy of the entire list."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from trials import main, require, rows

CASES = "ring random stripe fresh dark outlier rise mix".split()
METHODS = "full cone budget stageVote whole".split()
SHADERS = [(m,"../gloss-bounds/bounds.slang","measure",[f"MODE={i}"])
           for m,i in zip(METHODS,[0,3,4])]
SHADERS += [(m,"route.slang","route",[f"ROUTE={i}"]) for m,i in zip(METHODS[3:],[5,6])]


def audit(logs):
    raw = list(rows(logs["check"]))
    by = {(r["case"],r["method"]): r for r in raw}
    require(len(raw)==len(by)==len(CASES)*len(METHODS),"coverage")
    for c in CASES:
        for m in METHODS:
            r=by[c,m]
            n,panels,taps,skipped,bad = (int(r[k]) for k in ("count","panels","taps","skipped","over"))
            require(n==131072 and panels==8*n and taps==16 and 0<=skipped<=panels and bad==0,"counts")
            require(0<=float(r["mean_omitted"])<=float(r["peak_omitted"])<=1e-4,"loss")
            require(0<=float(r["fp_peak"])<2e-4 and 0<=float(r["total_peak"])<1,"rounding")
            if m=="full":
                require(skipped==0,"baseline")
        whole=int(by[c,"whole"]["skipped"])
        if c=="dark":
            require(whole==8*131072 and int(by[c,"stageVote"]["skipped"])==0,"dim list")
        if c=="outlier":
            require(whole==0,"bright last light")
        if c in {"ring","random","stripe","fresh"}:
            require(whole==int(by[c,"stageVote"]["skipped"]),"bright list")
        print(c,"skipped",whole)


if __name__=="__main__":
    if "--read" not in sys.argv and not any(a.startswith("--read=") for a in sys.argv):
        sys.argv.extend(["--read",str(ROOT/"followup")])
    main(ROOT,__doc__,audit,CASES,METHODS,5,5,SHADERS,flags=["/DEXTENDED"])
