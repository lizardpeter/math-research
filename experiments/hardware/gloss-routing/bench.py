"""Can sorting inside the workgroup pay for itself?"""
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

CASES = "ring center random rough stripe sorted point four half wide fresh dark".split()
METHODS = "full cone budget lane vote order orderVote stage stageVote".split()
SHADERS = [(m, "../gloss-bounds/bounds.slang", "measure", [f"MODE={i}"])
           for m,i in zip(METHODS,[0,3,4])]
SHADERS += [(m,"route.slang","route",[f"ROUTE={i}"]) for i,m in enumerate(METHODS[3:])]


def audit(logs):
    raw = list(rows(logs["check"]))
    by = {(r["case"],r["method"]): r for r in raw}
    require(len(raw) == len(by) == len(CASES)*len(METHODS), "coverage")
    for c in CASES:
        for m in METHODS:
            r = by[c,m]
            peak, avg, fp, total = (float(r[k]) for k in ("peak_omitted","mean_omitted","fp_peak","total_peak"))
            n, panels, taps, skipped, bad = (int(r[k]) for k in ("count","panels","taps","skipped","over"))
            require(n==131072 and panels==8*n and 0<=skipped<=panels, "counts")
            require(taps=={"point":1,"four":4}.get(c,16), "cost")
            require(0<=avg<=peak and math.isfinite(peak) and 0<=fp<2e-4 and
                    math.isfinite(total) and total>=0, "errors")
            require((peak>1e-4)==bool(bad) and 0<=bad<=n, "threshold")
            if m=="full":
                require(skipped==0 and peak==0, "baseline")
            require(bad==0, (c,m))
            if c=="sorted" and m in ("full","cone","budget","lane","order","stage"):
                require(r["skipped"]==by["stripe",m]["skipped"] and
                        r["peak_omitted"]==by["stripe",m]["peak_omitted"], "permutation")
    for c in CASES:
        for m in ("order","stage"):
            require(by[c,m]["skipped"] == by[c,"lane"]["skipped"], (c,m,"reordering"))
        require(by[c,"orderVote"]["skipped"] == by[c,"stageVote"]["skipped"], "vote counts")
    for c in CASES:
        print(c, *(f"{100*int(by[c,m]['skipped'])/1048576:.1f}%" for m in METHODS))


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
