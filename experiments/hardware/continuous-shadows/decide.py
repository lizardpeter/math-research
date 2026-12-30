"""Use a small GPU sample to choose between two exact shadow programs."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from trials import main,rows,require
from bench import SCENES
from refresh import PROGRAMS

METHODS="full hybrid sample scaled".split()
CASES=[c+str(n) for c in SCENES+["patch","strip"] for n in (1,8)]
KERNELS=PROGRAMS+[("pilot","pilot.slang","pilot",[])]


def audit(logs):
    raw=list(rows(logs["check"]))
    by={(r["case"],r["method"]):r for r in raw}
    require(len(raw)==len(by)==len(CASES)*len(METHODS),"coverage")
    for c in CASES:
        for m in METHODS:
            r=by[c,m]
            n,side,votes,used,bad=(int(r[k]) for k in ("count","side","votes","used","wrong"))
            require(n==int(c[-1])*131072 and side=={"small":512,"mixed":1024}.get(c[:-1],2048),"fixture")
            require(0<=votes<=128 and bad==0,"output")
            active=m=="hybrid" or (m in METHODS[2:] and votes>=72 and (m=="sample" or 8*n>=side*side))
            require(used==int(active),"decision")
        require(by[c,"sample"]["votes"]==by[c,"scaled"]["votes"],"different samples")
        print(c,votes,"of 128","hybrid" if used else "direct")
    require({int(by[c,"scaled"]["used"]) for c in CASES}=={0,1},"selection")


if __name__=="__main__":
    if "--read" not in sys.argv and not any(a.startswith("--read=") for a in sys.argv):
        sys.argv.extend(["--read",str(ROOT/"decision")])
    main(ROOT,__doc__,audit,CASES,METHODS,5,5,KERNELS,flags=["/DDECIDE"])
