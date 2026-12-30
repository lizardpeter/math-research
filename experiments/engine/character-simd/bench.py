"""Replay character simd timings or regenerate the controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["tail","bones","tree","repeat","chain","dense","crowd"]
METHODS = ["one","pack","resident"]
COUNTS = [7296,12288,196608,196608,196608,1572864,786432]


def audit(logs):
    seen = set()
    expected = dict(zip(CASES, COUNTS))
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        require(int(r["items"]) == expected[s] and 0 <= float(r["max_error"]) <= 1e-4, (s, m))
    require(len(seen) == len(CASES)*len(METHODS), "incomplete checks")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, flags=[])
