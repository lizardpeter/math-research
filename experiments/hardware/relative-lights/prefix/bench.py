"""Test a single cached prefix on ordered and reordered light sets."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))
import clocked
from trials import rows, require

CASES = ["first", "middle", "last", "outside", "split", "ride", "cut", "mask", "chaos"]
METHODS = ["direct", "local", "parts", "head16", "head32", "head48", "adaptive"]
EXACT = METHODS
SHADERS = [
    ("direct", "../../temporal-field/temporal.slang", "shade", ["LIGHTS=64", "MODE=1"]),
    ("detect", "../relative.slang", "detect", ["LIGHTS=64", "MODE=2"]),
    ("local", "../relative.slang", "localShade", ["LIGHTS=64", "MODE=3"]),
    ("parts", "../relative.slang", "localShade", ["LIGHTS=64", "MODE=5"]),
]
SHADERS += [(m, "prefix.slang", "prefixShade", ["LIGHTS=64", "MODE=8", f"PREFIX={n}"])
            for m, n in zip(METHODS[3:], (1, 2, 3, 0))]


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
    require(stale["first"] == stale["middle"] == stale["last"], "same light multiset")


def check_route(s, m, n, w, b):
    if s == "chaos":
        require(n == 2097152, "full refresh")
    if s in ("first", "middle", "last", "outside"):
        length = {"first": 0, "middle": 2, "last": 3, "outside": 3}[s]
        if m == "parts":
            expected = 720896
        elif m == "adaptive":
            expected = (32-6*length)*65536
        else:
            k = {"local": 4, "head16": 1, "head32": 2, "head48": 3}[m]
            expected = (32-7*k*(k <= length))*65536
        require(n == expected, (s, m, n, expected))


if __name__ == "__main__":
    if not any(a == "--read" or a.startswith("--read=") for a in sys.argv):
        sys.argv += ["--read", str(ROOT/"results")]
    clocked.run(sys.modules[__name__])
