"""Replay entity migration timings or regenerate the controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["steady","normal","repeat","dense","sparse","churn","reads"]
METHODS = ["records","list","packed","two","convert"]
COUNTS = [69632,69632,69632,69632,69632,69632,589824]


def audit(logs):
    seen = set()
    expected = dict(zip(CASES, COUNTS))
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        require(int(r["items"]) == expected[s] and 0 <= float(r["max_error"]) <= 0, (s, m))
    require(len(seen) == len(CASES)*len(METHODS), "incomplete checks")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, flags=[])
