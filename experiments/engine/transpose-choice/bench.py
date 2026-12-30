"""Replay transpose choice timings or regenerate the controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["64","128","192","256","384","512","512p","768","1024","1024p","1536","2048","2048p"]
METHODS = ["plain","strip","b16","b32","b64","choose"]
COUNTS = [4096,16384,36864,65536,147456,262144,270336,589824,1048576,1064960,2359296,4194304,4227072]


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
        s = r["case"]
        n = int(s.rstrip("p"))
        size = {"plain": 0, "strip": n, "b16": 16, "b32": 32, "b64": 64, "choose": n if n <= 256 else 32}
        require(int(r["block"]) == size[r["method"]], "decision")
        require(int(r["repeats"]) == max(1, 262144//(n*n)), s)
        require(int(r["stride"]) == n+16*s.endswith("p"), s)


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, flags=[])
