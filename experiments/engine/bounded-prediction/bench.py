"""Replay bounded prediction timings or regenerate the controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["still","slow","repeat","fast","group","spread","edit"]
METHODS = ["full","hold","tangent"]
COUNTS = [65536,65536,65536,65536,65536,65536,65536]


def audit(logs):
    seen = set()
    expected = dict(zip(CASES, COUNTS))
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        require(int(r["items"]) == expected[s] and 0 <= float(r["max_error"]) <= 1/1024, (s, m))
    require(len(seen) == len(CASES)*len(METHODS), "incomplete checks")
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        n = int(r["evaluated"])
        require(n+int(r["predicted"]) == 65536 and 4096 <= n <= 65536 and n % 8 == 0, s)
        if m == "full" or s == "fast":
            require(n == 65536, "must refresh")
        elif s == "still":
            require(n == 4096, "static")
        elif s in ("slow", "repeat", "edit"):
            require(n == (32768 if m == "hold" else 16384 if s == "edit" else 4096), "refresh")
        if s in ("group", "spread", "edit", "fast"):
            require(float(r["unsafe_error"]) > 1/1024, "negative control")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, flags=[])
