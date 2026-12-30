"""When does one distance bound amortize across eight aperture samples?"""
from pathlib import Path
import math
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

CASES = "far middle near cross mixed sorted limits slant".split()
METHODS = "phase four sample box2 box4 both ends wave project together".split()
SHADERS = [(m, "aperture.slang", "measure", [f"MODE={i}"]) for i, m in enumerate(METHODS)]


def bound(k, n):
    # First omitted even degree n. The next ratio decreases thereafter.
    first = (n+1)*(n+2)/2
    ratio = (n+3)*(n+4)/(2*first*k*k)
    return (24/13)*first/(k**(n+2))/(1-ratio)


def audit(logs):
    require(bound(13, 4)<1e-5 and bound(8, 6)<1e-5, "bounds")
    raw = list(rows(logs["check"]))
    info = {(r["case"], r["method"]): r for r in raw}
    n = 131072
    require(len(raw) == len(info) == len(CASES)*len(METHODS), "coverage")
    for c in CASES:
        for m in METHODS:
            r = info[c, m]
            peak, avg, bad = float(r["peak"]), float(r["mean"]), int(r["bad"])
            a, b = int(r["box2"]), int(r["box4"])
            require(int(r["count"]) == 8*n and 0 <= a <= b <= n, "counts")
            require(math.isfinite(peak) and 0 <= avg <= peak, "errors")
            if c == "cross" and m == "ends":
                require(0 < bad <= 8*n and peak>1e-5, "missed interior")
            else:
                require(bad == 0 and peak<=1e-5, (c,m,peak))
            if c == "limits":
                require(0 < a < b < n, "both thresholds")
            else:
                expected = {"far": (n,n), "middle": (0,n), "mixed": (3*n//4,)*2,
                            "sorted": (3*n//4,)*2}.get(c, (0,0))
                require((a,b) == expected, c)
            if c == "sorted" and m not in ("wave", "together"):
                require(peak == float(info["mixed",m]["peak"]), "permutation")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
