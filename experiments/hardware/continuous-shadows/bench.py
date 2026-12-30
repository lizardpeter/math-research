"""Can a perspective depth interval fix a continuous penumbra radius?"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

SCENES = "contact thin bands medium broad rough edges threshold small mixed large".split()
CASES = [c+str(b) for b in (1,8) for c in SCENES]
METHODS = "full pin hybrid cached local force".split()
MODES = "full pin hybrid local width actions force".split()
SHADERS = [(m,"levels.slang",m,[]) for m in ("reduce32","reduce128")]
SHADERS += [(m,"penumbra.slang","query",[f"MODE={i}"]) for i,m in enumerate(MODES)]


def audit(logs):
    raw = list(rows(logs["check"]))
    by = {(r["case"],r["method"]):r for r in raw}
    require(len(raw)==len(by)==len(CASES)*len(METHODS),"coverage")
    for c in CASES:
        for m in METHODS:
            r = by[c,m]
            fields = "count tile five sixteen thirtytwo pinned lit shadow both partial".split()
            require(all(r[k]==by[c,"full"][k] for k in fields),"fixture mismatch")
            n,tile,a,b,d,p,l,h,i,mix = [int(r[k]) for k in fields]
            require(tile=={"small":256,"mixed":512}.get(c[:-1],1024),"tile")
            require(n==int(c[-1])*131072 and a+b+d==n and min(a,b,d,p,l,h,i,mix)>=0,"counts")
            require(i<=min(p,l+h) and p<=a and l+h+mix<=n and p+l+h-i<=n,"certificates")
            bad,peak,avg = int(r["wrong"]),float(r["peak"]),float(r["mae"])
            require(0<=bad<=n and 0<=avg<=peak<=1 and (bad>0)==(peak>0),"errors")
            if m not in ("force","local"):
                require(bad==0,(c,m,"unexpected change"))
        print(c,"pinned",p,"uniform",l+h,"5/16/32",a,b,d,"local errors",by[c,"local"]["wrong"])
    for m in ("local","force"):
        require(any(int(by[c,m]["wrong"])>0 for c in CASES),"missing negative control")
    for k in ("five","sixteen","thirtytwo","pinned","lit","shadow","partial"):
        require(any(int(by[c,"full"][k])>0 for c in CASES),k)


if __name__=="__main__":
    main(ROOT,__doc__,audit,CASES,METHODS,5,5,SHADERS)
