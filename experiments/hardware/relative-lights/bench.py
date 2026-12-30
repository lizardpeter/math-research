"""Test light-relative reuse under common motion, group changes and rotation."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["still", "ride", "reverse", "drift", "one", "pulse", "outside",
         "split", "coupled", "spin", "mask", "cut", "chaos"]
METHODS = ["loop", "direct", "world", "local", "predict", "parts", "hybrid", "quarter"]
EXACT = [m for m in METHODS if m not in ("predict", "hybrid")]
SHADERS = [(m, "../temporal-field/temporal.slang" if k < 2 else "relative.slang",
            "shade" if k < 2 else "localShade", ["LIGHTS=64", f"MODE={k}"])
           for k, m in enumerate(METHODS)]
SHADERS.append(("detect", "relative.slang", "detect", ["LIGHTS=64", "MODE=2"]))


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
    require(stale["ride"] == stale["reverse"] == stale["spin"] == 0, "rigid invariance")
    require(all(stale[s] > 1/1024 for s in ("one", "pulse", "mask", "cut", "chaos")), "stale")


def check_route(s, m, n, w, b):
    groups = m in ("parts", "hybrid", "quarter")
    if s == "still" or (s in ("ride", "reverse") and m != "world"):
        require((n, w, b) == (262144, 14336, 3584), (s, m))
    if s == "spin" and m == "quarter":
        require((n, w, b) == (262144, 14336, 3584), "quarter turn")
    if s in ("one", "pulse", "outside"):
        require(n == (720896 if groups else 2097152), (s, m))
    if s == "split":
        require(n == (1179648 if groups else 2097152), m)
    if s == "coupled" and m == "hybrid":
        require(n == 720896, "mixed refresh")
    if s == "drift" and m in ("predict", "hybrid"):
        require(n == 262144, "relative displacement")
    if s == "cut" and m != "world":
        require(n == 524288, "reset")
    if m == "world" and s != "still" or s == "chaos":
        require(n == 2097152, (s, m))


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
