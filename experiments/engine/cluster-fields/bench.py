"""Replay cluster fields timings or regenerate the controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["tiny","standard","repeat","large","many","missing"]
METHODS = ["records","hot","columns","copies","avx","avxCols"]
COUNTS = [30720,30720,30720,30720,30720,30720]


def audit(logs):
    seen = set()
    expected = dict(zip(CASES, COUNTS))
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        require(int(r["items"]) == expected[s] and 0 <= float(r["max_error"]) <= 0, (s, m))
    require(len(seen) == len(CASES)*len(METHODS), "incomplete checks")

    sizes = {}
    for r in rows(logs["check"]):
        s = r["case"]
        pair = int(r["entries"]), int(r["omitted"])
        require(min(pair) > 0 and sizes.setdefault(s, pair) == pair, s)

if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, flags=[])
