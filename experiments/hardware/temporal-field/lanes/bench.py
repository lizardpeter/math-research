"""Test a four-lane refresh and sweep the number of lights."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
from trials import main, rows, require

COUNTS = (8, 16, 24, 32, 48, 64)
FIXED = dict(one=1, two=2, four=4, eight=8, nine=9, all=32)
CASES = [f"smooth{k}" for k in COUNTS]+["block", *FIXED, "random", "repeat"]
METHODS = ["direct", "packed", "assist"]
SHADERS = [(m+str(n), "assist.slang" if m == "assist" else "../temporal.slang",
            "assist" if m == "assist" else "shade", [f"MODE={1 if m == 'direct' else 4}", f"LIGHTS={n}"])
           for m in METHODS for n in COUNTS]


def audit(logs):
    seen, decisions, controls = set(), {}, {}
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        n = int(s[6:]) if s.startswith("smooth") else 64
        require(int(r["lights"]) == n and int(r["pixels"]) == 524288, s)
        require(0 <= float(r["rgb"]) <= (2e-6 if m == "direct" else 1/1024), (s, m))
        require(0 <= float(r["highlight"]) <= 1e-6, s)
        require(float(r["stale"]) == controls.setdefault(n, float(r["stale"])), s)
        d = tuple(int(r[k]) for k in ("refresh_groups", "reused32", "reused128"))
        if m == "direct":
            require(d == (2097152, 0, 0), s)
        else:
            require(decisions.setdefault(s, d) == d, (s, m))
            if s in FIXED:
                require(d == (262144+7*8192*FIXED[s], 0, 0), s)
            elif s.startswith("smooth"):
                require(d == (262144, 14336, 3584), s)
            elif s == "block":
                require(d == (491520, 12544, 3136), s)
            else:
                require(470000 < d[0] < 510000 and d[2]*4 <= d[1] <= 14336, s)
    require(len(seen) == len(CASES)*len(METHODS), "incomplete grid")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
