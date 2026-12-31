"""Charge GPU grouping and scatter to the continuous shadow filter."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

SCENES = "row packet patch shuffle mix mixShuffle contactShuffle repeat".split()
CASES = [s+str(b) for b in (1,8) for s in SCENES]
METHODS = "full cached light cost tile128 tile64 tile32 joint".split()
OLD = "../continuous-shadows/"
SHADERS = [(m,OLD+"levels.slang",m,[]) for m in ("reduce32","reduce128")]
SHADERS += [(m,OLD+"penumbra.slang","query",[f"MODE={i}"])
            for m,i in (("full",0),("hybrid",2))]
SHADERS += [(m,"order.slang",entry,["KEY=0"]) for m,entry in
            (("scan","scanKeys"),("sorted","shadeIDs"))]
for i,m in enumerate(METHODS[2:],1):
    SHADERS += [(prefix+m,"order.slang",entry,[f"KEY={i}"]) for prefix,entry in
                (("count","countKeys"),("write","writeIDs"))]


PROBE = "--probe" in sys.argv
if PROBE:
    sys.argv.remove("--probe")
    METHODS = "full cached tile128 tile32 auto".split()
    SCENES = "linear block64 block512 one64 one16 one4 random varied fineDepth clutter".split()
    CASES = [s+str(b) for b in (1,8) for s in SCENES]
    SHADERS += [(m,"order.slang",entry,["KEY=7"]) for m,entry in
                (("probe","chooseOrder"),("countauto","countKeys"),("writeauto","writeIDs"),
                 ("scanAuto","scanKeys"),("sortedAuto","shadeIDs"))]
    if "--read" not in sys.argv:
        sys.argv.extend(["--read",str(ROOT/"probe")])


def audit_probe(by):
    shifts = set()
    for c in CASES:
        base = by[c,"auto"]
        n,s,a,b = (int(base[k]) for k in ("count","shift","near","far"))
        require(n==int(c[-1])*131072 and 0<=a<=256 and 0<=b<=256,c)
        require(s==(5 if a>=16 else (7 if b>=96 else 0)),c)
        shifts.add(s)
        chosen = {5:"tile32",7:"tile128",0:"full"}[s]
        for m,max_bins in zip(METHODS,(0,0,256,4096,{0:0,7:256,5:4096}[s])):
            row = by[c,m]
            require(all(base[k]==row[k] for k in ("count","shift","near","far")),c)
            g,u,v,w = (int(row[k]) for k in ("groups","cells","mixed","wrong"))
            require(w==0 and int(max_bins>0)<=g<=max_bins,(c,m))
            require(n//32<=u<=n and 0<=v<=n//32,(c,m))
        require(base["groups"]==by[c,chosen]["groups"],c)
        print(c,chosen,a,b)
    require(shifts=={0,5,7},"selector coverage")


def audit(logs):
    data = list(rows(logs["check"]))
    by = {(r["case"],r["method"]):r for r in data}
    expect = {(c,m) for c in CASES for m in METHODS}
    require(len(by)==len(data) and set(by)==expect,"check grid")
    if PROBE:
        return audit_probe(by)
    for c in CASES:
        for m,maximum in zip(METHODS,(0,0,4,2,256,1024,4096,2048)):
            row = by[c,m]
            n,g,distinct,mixed,bad = [int(row[s]) for s in "count groups cells mixed wrong".split()]
            require(n==131072*int(c[-1]) and bad==0,(c,m))
            require(int(maximum>0)<=g<=maximum and n//32<=distinct<=n,(c,m))
            require(0<=mixed<=n//32,(c,m))
            if m=="cost":
                require(mixed<=1,c)
            if m=="joint":
                require(mixed<=g,c)
            if m=="tile64":
                require(distinct<=n//32+g-1,c)
        print(c,"64-pixel cells per 32 queries",
              *(round(32*int(by[c,m]["cells"])/n,3) for m in ("full","tile64")))
    for b in ("1","8"):
        for group in [("row","packet","patch","shuffle"),("mix","mixShuffle")]:
            for m in METHODS:
                require(len({by[s+b,m]["groups"] for s in group})==1,(b,m))
    for r in rows(logs["stats"]):
        if r["statistic"]=="Register Count":
            require(int(r["value"])>0,r["pipeline"])
            print(r["pipeline"],r["value"],"registers")


if __name__=="__main__":
    main(ROOT,__doc__,audit,CASES,METHODS,5,5,SHADERS,flags=['/DPROBE'] if PROBE else [])
