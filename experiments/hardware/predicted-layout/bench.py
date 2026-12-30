"""Measure prediction, current classification and fixed depth arrangements."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

SCENES = ("scatter", "adjacent", "jump", "flip", "mixed", "random", "repeat", "rough")
CASES = [s+str(n) for s in SCENES for n in (1, 4, 8)]
METHODS = ("four", "rotate", "lag", "current", "eight", "direct", "generate")
SHADERS = [(f"build{i}", "order.slang", "produce", [f"ROUTE={i}", "DIRECT=0"]) for i in range(5)]
SHADERS += [(m, "order.slang", "query", [f"ROUTE={i}", f"DIRECT={int(m == 'direct')}"])
            for i, m in zip((0, 1, 2, 3, 4, 0, 5), METHODS)]


def audit(logs):
    expected = {"scatter": (6, 1), "adjacent": (0, 0), "jump": (3, 2), "flip": (3, 6),
                "mixed": (3, .5), "rough": (0, 0)}
    seen = set()
    for r in rows(logs["check"]):
        s = r["case"]
        require(s in SCENES and s not in seen, s)
        seen.add(s)
        require(int(r["hard"]) == 4096*6*(32 if s == "rough" else 4), s)
        require(0 < int(r["coverage"]) < 6*8*131072*64, s)
        actual = int(r["rotated"]), int(r["stale"])
        require(all(0 <= x <= 6*4096 for x in actual), s)
        if s in expected:
            require(actual == tuple(i*4096 for i in expected[s]), (s, actual))
    require(seen == set(SCENES), "case grid")


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS, ["/openmp"])
