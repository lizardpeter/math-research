"""Measure the break-even point for refreshing a previous perspective-depth summary."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]))
from trials import main,rows,require
from bench import SHADERS

METHODS="full reuse one two four".split()
CASES=[c+str(n) for c in ("contact","bands","broad","rough") for n in (1,2,4,8)]
PROGRAMS=[s for s in SHADERS if s[0] in ("full","hybrid","reduce32","reduce128")]


def audit(logs):
    raw=list(rows(logs["check"]))
    by={(r["case"],r["method"]):r for r in raw}
    require(len(raw)==len(by)==len(CASES)*len(METHODS),"coverage")
    for c in CASES:
        for m,d in zip(METHODS,[0,0,1,2,4]):
            r=by[c,m]
            n,bad,stale,tile_count=[int(r[k]) for k in ("count","wrong","stale","changed")]
            require(n==int(c[-1])*131072 and bad==0 and tile_count==d,"refresh")
            peak=float(r["stale_peak"])
            require(0<=stale<=n and 0<=peak<=1 and (peak>0)==(stale>0),"stale")
            if d==0:
                require(stale==0,"static")
            if d and c.endswith("8"):
                require(stale>0,"unchallenged invalidation")
        print(c,"using outdated bounds",*(by[c,m]["stale"] for m in METHODS[2:]))


if __name__=="__main__":
    if "--read" not in sys.argv and not any(a.startswith("--read=") for a in sys.argv):
        sys.argv.extend(["--read",str(ROOT/"refresh")])
    main(ROOT,__doc__,audit,CASES,METHODS,5,5,PROGRAMS,flags=["/DREFRESH"])
