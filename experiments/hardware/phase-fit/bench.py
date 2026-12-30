"""Test a relative Remez fit against direct GPU evaluation of a phase function."""
import math
from pathlib import Path
import sys
from fit import expressions

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

CASES = "one forward eight long varied".split()
METHODS = "divide cube power poly5 poly7 poly9 poly11 split9".split()
SHADERS = [(m, "phase.slang", "measure", [f"MODE={i}"]) for i,m in enumerate(METHODS)]


def audit(logs):
    raw = list(rows(logs["check"]))
    info = {(r["case"],r["method"]): r for r in raw}
    require(len(info) == len(raw) == len(CASES)*len(METHODS), "coverage")
    for c in CASES:
        for m in METHODS:
            r = info[c,m]
            peak, avg, bad = float(r["peak"]), float(r["mean"]), int(r["bad"])
            terms = int(r["terms"])
            n = int(r["count"])
            require(n == 131072 and n <= terms <= 32*n, "size")
            if c!="varied":
                require(terms == n*{"eight":8,"long":32}.get(c,1), "terms")
            require(math.isfinite(peak) and 0 <= avg <= peak, "errors")
            require(0 <= bad <= n and (peak > 1e-4)==bool(bad), "threshold")
            if m in ("poly5","poly7"):
                if c=="one":
                    require(bad > 0, "insufficient fit")
            else:
                require(bad==0,(c,m,peak))


if __name__ == "__main__":
    require(expressions()==(ROOT/"series.slang").read_text(encoding="utf8"), "coefficients")
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
