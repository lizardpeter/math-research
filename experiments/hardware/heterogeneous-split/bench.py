"""Charge the entire host-to-host interval for each CPU and GPU allocation."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["short", "grid", "shuffle", "repeat", "dense", "cheapTail", "hardTail"]
METHODS = ["cpu", "gpu", "p1", "p2", "p4", "p8", "p16", "serial"]
SHADERS = [("escape", "escape.slang", "escape", [])]


def audit(logs):
    seen, totals, suffix = set(), {}, {}
    share = dict(zip(METHODS, [64, 0, 1, 2, 4, 8, 16, 4]))
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        n, part, total = (int(r[k]) for k in ("cpu_points", "cpu_iters", "all_iters"))
        require(n == share[m]*2048 and int(r["errors"]) == 0, (s, m))
        require(n <= part <= min(total, n*96) and 131072 <= total <= 131072*96, (s, m))
        require(totals.setdefault(s, total) == total and suffix.setdefault((s, n), part) == part, s)
    require(len(seen) == len(CASES)*len(METHODS), "incomplete checks")
    require(totals["grid"] == totals["shuffle"] == totals["repeat"], "same jobs")
    require(totals["dense"] == 131072*96, "interior")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
