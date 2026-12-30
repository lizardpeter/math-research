"""Test geometric density sums and summation by parts along shadowed rays."""
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

CASES = "clear block dither soft flat dense mixed border patch tiles".split()
METHODS = "march ratio unroll closed parts wide constant ends fixed fixedRatio all hybrid vote".split()
SHADERS = [(m, "fog.slang", "measure", [f"MODE={i}"]) for i,m in enumerate(METHODS)]


def audit(logs):
    raw = list(rows(logs["check"]))
    info = {(r["case"],r["method"]): r for r in raw}
    require(len(info) == len(raw) == len(CASES)*len(METHODS), "coverage")
    for c in CASES:
        for m in METHODS:
            r = info[c,m]
            peak, avg, bad = float(r["peak"]), float(r["mean"]), int(r["bad"])
            n = int(r["count"])
            require(n == 131072 and int(r["stops"]) == (n if c=="dense" else n//4 if c in ("patch","tiles") else 0), "coverage")
            require(math.isfinite(peak) and 0 <= avg <= peak, "finite errors")
            if c in ("clear", "block", "flat", "border"):
                require(int(r["changes"]) == (0 if c=="clear" else 2*n), "transition count")
            require(r["changes"] == info[c,"march"]["changes"], "input mismatch")
            if c == "tiles":
                require(r["changes"] == info["patch",m]["changes"], "permutation")
                if m != "vote":
                    require(r["peak"] == info["patch",m]["peak"], "order sensitivity")
            if m=="ends" and c in ("block","flat","dither","mixed","border"):
                require(peak > 1e-5 and 0 < bad <= n, "hidden interior")
            else:
                require(bad==0 and peak <= 1e-5, (c,m,peak))


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
