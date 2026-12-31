"""Which groups of wide comparison-filter taps can disappear?"""
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

SCENES = "contact medium broad large rough edges wall cut strips shuffle".split()
CASES = [s+str(b) for b in (1,8) for s in SCENES]
METHODS = "full cached square sector hybrid squareBuild sectorBuild".split()
OLD = "../continuous-shadows/"
SHADERS = [(m,OLD+"levels.slang",m,[]) for m in ("reduce32","reduce128")]
SHADERS += [(m,OLD+"penumbra.slang","query",[f"MODE={i}"])
            for m,i in (("full",0),("hybrid",2),("width",4))]
SHADERS += [(m,"groups.slang","query",[f"ROUTE={i}"]) for i,m in
            enumerate(("square","sector","audit","unsafe","auditSquare"),1)]


CONTROLS = "--controls" in sys.argv
if CONTROLS:
    sys.argv.remove("--controls")
    METHODS = "full sector loops four".split()
    SHADERS += [(m,"groups.slang","query",[f"ROUTE={i}"])
                for i,m in ((6,"loops"),(7,"four"))]
    if "--read" not in sys.argv:
        sys.argv.extend(["--read",str(ROOT/"controls")])


def audit(logs):
    data = list(rows(logs["check"]))
    by = {(r["case"],r["method"]):r for r in data}
    expected = {(c,m) for c in CASES for m in METHODS+["unsafe"]}
    require(len(by)==len(data) and set(by)==expected,"depth check grid")
    fields = "count wide partial square all some extra lit dark".split()
    for c in CASES:
        base = by[c,"full"]
        n,wide,partial,square,each,subset,extra,lit,dark = [int(base[k]) for k in fields]
        require(n==int(c[-1])*131072 and 0<=partial<=wide<=n,c)
        require(0<=square<=wide and 0<=each<=each+subset<=wide,c)
        require(0<=extra<=min(wide-square,each+subset) and min(lit,dark)>=0,c)
        require(4*each+subset<=lit+dark<=4*each+3*subset,c)
        for m in METHODS+["unsafe"]:
            r = by[c,m]
            require(all(r[k]==base[k] for k in fields),(c,m))
            wrong,peak = int(r["wrong"]),float(r["peak"])
            require(0<=wrong<=wide and math.isfinite(peak) and 0<=peak<=1,(c,m))
            require((wrong>0)==(peak>0) and (m=="unsafe" or wrong==0),(c,m))
        print(c,"wide",wide,"whole",square,"sectors",lit+dark,"extra receivers",extra)
    for c in ("cut8","broad8","large8","strips8"):
        require(int(by[c,"unsafe"]["wrong"])>0 and int(by[c,"full"]["extra"])>0,c)
    require(by["wall8","full"]["dark"]==str(4*1048576),"uniform depth")
    for k in fields+["wrong","peak"]:
        require(by["broad8","unsafe"][k]==by["shuffle8","unsafe"][k],"permutation")
    for r in rows(logs["stats"]):
        if r["statistic"]=="Register Count":
            require(int(r["value"])>0,r["pipeline"])
            print(r["pipeline"],r["value"],"registers")


if __name__=="__main__":
    main(ROOT,__doc__,audit,CASES,METHODS,5,5,SHADERS,flags=["/DCONTROLS"] if CONTROLS else [])
