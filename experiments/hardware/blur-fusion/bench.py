"""Measure complete box filter and detail reconstruction pipelines."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

CASES = ["r1", "r2", "r4", "r4b", "border"]
METHODS = ["three", "two", "reload", "shared"]
KERNELS = ["horizontal", "vertical", "finish", "combine", "reload", "sharedRows"]
SHADERS = [(k, "filter.slang", "filterImage", [f"MODE={i}"]) for i, k in enumerate(KERNELS)]


def audit(logs):
    seen, changed = set(), {}
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        require(int(r["pixels"]) == 131072 and int(r["different"]) == 0, (s, m))
        n = int(r["changed"])
        require(0 < n < 131072 and changed.setdefault(s, n) == n, s)
    require(len(seen) == len(CASES)*len(METHODS), "incomplete checks")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS)
