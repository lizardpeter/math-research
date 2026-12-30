"""Replay mesh visibility timings or regenerate the controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["open","wall","partial","repeat","holes","ties","ordered"]
METHODS = ["raw","group","resident","built","culled"]
COUNTS = [65536,65536,65536,65536,65536,65536,65536]


def audit(logs):
    seen = set()
    expected = dict(zip(CASES, COUNTS))
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        require(int(r["items"]) == expected[s] and 0 <= float(r["max_error"]) <= 0, (s, m))
    require(len(seen) == len(CASES)*len(METHODS), "incomplete checks")

    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        skip = int(r["skipped"])
        require(0 <= skip <= 512 and (m in ("built", "culled") or not skip), (s, m))
        if s in ("wall", "ties", "holes", "open") and m in ("built", "culled"):
            require(skip == (512 if s == "wall" else 0), s)
        if m != "raw":
            require(int(r["vertices"]) == (512-skip)*25, m)
        require((int(r["tie_errors"]) > 0) == (s == "ties"), s)


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, flags=[])
