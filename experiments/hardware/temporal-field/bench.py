"""Compare full-rate GPU lighting, bounded holds and two tangent cache formats."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["still", "slow", "repeat", "thin", "limit", "fast", "group", "spread", "edit", "mask", "cut"]
METHODS = ["loop", "direct", "hold", "tangent", "packed"]
EXACT = METHODS[:2]
SHADERS = [(m+str(n), "temporal.slang", "shade", [f"MODE={k}", f"LIGHTS={n}"])
           for k, m in enumerate(METHODS) for n in (8, 64)]


def audit(logs):
    seen, stale = set(), {}
    for row in rows(logs["check"]):
        s, m = row["case"], row["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        require(int(row["lights"]) == (8 if s == "thin" else 64), s)
        require(int(row["pixels"]) == 524288, s)
        require(0 <= float(row["highlight"]) <= 1e-6, m)
        require(0 <= float(row["rgb"]) <= (2e-6 if m in EXACT else 1/1024), (s, m))
        e = float(row["stale"])
        require(0 <= e <= 1 and stale.setdefault(s, e) == e, s)
        n, w, b = (int(row[k]) for k in ("refresh_groups", "reused32", "reused128"))
        require(4*65536 <= n <= 4*524288 and 0 <= b*4 <= w <= 14336, (s, m))
        require(128*w <= 4*524288-n, "reuse count")
        if m in ("loop", "direct"):
            require((n, w, b) == (2097152, 0, 0), m)
        else:
            check_route(s, m, n, w, b)
    require(len(seen) == len(CASES)*len(METHODS), "incomplete grid")
    require(all(stale[s] > 1/1024 for s in ("fast", "edit", "mask", "cut")), "no negative control")


def check_route(s, m, n, w, b):
    if s == "fast" or (s == "limit" and m == "hold"):
        require((n, w, b) == (2097152, 0, 0), (s, m))
    if s == "still" or (s in ("slow", "repeat", "thin") and m != "hold"):
        require((n, w, b) == (262144, 14336, 3584), (s, m))
    if s == "limit" and m != "hold":
        require(n == 4*262144, "anchor accumulation")
    if s in ("group", "spread") and m != "hold":
        require(n == 491520 and w == (12544 if s == "group" else 0), s)
    if s == "edit" and m != "hold":
        require(n == 3*262144, "light edit")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
