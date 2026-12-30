"""Test sensitivity and GPU time for GGX on smooth and rough surfaces."""
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, require, rows

CASES = "rough satin mirror mixed grazing shift skew".split()
METHODS = "standard fifth merged scalar cross length frame ratio project guard".split()
SHADERS = [(m, "lobe.slang", "measure", [f"MODE={i}"]) for i, m in enumerate(METHODS)]


def audit(logs):
    raw = list(rows(logs["check"]))
    by = {(r["case"],r["method"]): r for r in raw}
    require(len(by) == len(raw) == len(CASES)*len(METHODS), "coverage")
    for c in CASES:
        for m in METHODS:
            r = by[c,m]
            a,b,n = (int(r[k]) for k in ("bad","tight","count"))
            peak, rms = float(r["mixed_peak"]), float(r["rms_mixed"])
            require(n == 1048576 and 0 <= a <= b <= n and int(r["negative"]) == 0, "counts")
            require(math.isfinite(peak) and 0 <= rms <= peak and float(r["ref_peak"]) > 0, "errors")
            require((peak > 1e-3) == bool(a) and (peak > 1e-4) == bool(b), "thresholds")
            require(r["ref_peak"] == by[c,"standard"]["ref_peak"], "reference")
    print("Mirror exceedances", *(by["mirror",m]["bad"] for m in METHODS))


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
