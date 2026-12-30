"""Evaluate a 3D light-field derivative at one or two tile anchor points."""
import math
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

CASES = "flat wave steps spikes noise moving four near broken patch offset".split()
METHODS = "direct regular single pair gate hold blind grid split table moment twin literal".split()
SHADERS = [(m, "tiles.slang", "measure", [f"MODE={i}"]) for i,m in enumerate(METHODS)]


def audit(logs):
    raw = list(rows(logs["check"]))
    by = {(r["case"],r["method"]): r for r in raw}
    require(len(raw) == len(by) == len(CASES)*len(METHODS), "coverage")
    for c in CASES:
        for m in METHODS:
            r = by[c,m]
            n, taps, reused, mis, bad = (int(r[k]) for k in ("count","taps","reused","mismatch","over"))
            peak, spec, diff, change = (float(r[k]) for k in ("diffuse_peak","highlight_peak","highlight_delta","reference_change"))
            require(n==131072 and taps==(4 if c=="four" else 16) and 0<=reused<=n, "counts")
            require(math.isfinite(peak) and math.isfinite(change) and 0<=spec<2e-5 and 0<=diff<2e-5, "errors")
            require(0<=mis<=n and 0<=bad<=n and (peak>1e-5)==bool(bad), "threshold")
            require(mis==0, ("tile decision",c,m,mis))
            if m!="blind":
                require(not bad, (c,m))
            if m in ("direct","regular","grid","table","literal"):
                require(reused==0 and mis==0, "baseline")
        print(c, *(by[c,m]["reused"] for m in METHODS))
    require(int(by["steps","blind"]["over"])>0, "missing depth counterexample")
    require(int(by["steps","pair"]["reused"])>int(by["steps","single"]["reused"]), "two heights")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
