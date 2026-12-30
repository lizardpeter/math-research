"""Replay motion guard timings or regenerate the controls."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["slow","repeat","fast","group","spread","burst","flip","alias","foil","edit"]
METHODS = ["full","tangent","fixed","rotate","scan","confirm","balanced","allConfirm"]
COUNTS = [65536]*len(CASES)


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
        confirm = m in ("confirm", "balanced", "allConfirm")
        expected = {"fast": 15, "spread": 15, "burst": 4+confirm,
                    "flip": 15 if confirm else 8, "alias": 0 if m == "fixed" else 15,
                    "foil": 0 if m == "balanced" else 15,
                    "group": {"fixed": 1, "rotate": 3, "confirm": 6}.get(m, 0)}
        count = 16 if m == "full" else 0 if m == "tangent" else expected.get(s, 0)
        require(int(r["full_frames"]) == count and n >= 4096*count, (s, m))
        if s in ("slow", "repeat", "edit") and m != "full":
            require(n == (16384 if s == "edit" else 4096), "refresh")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, flags=[])
