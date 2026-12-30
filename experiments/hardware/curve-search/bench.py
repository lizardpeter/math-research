"""Select a shader from one calibration input and report the other cases."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require
from trials import summary
from search import candidates, shader

CASES = ["train", "fresh", "edges", "single"]
METHODS = ["direct", "hand"]+[f"v{i}" for i in range(2, 14)]
SHADERS = [(m, m+".slang", "applyCurve", []) for m in METHODS]


def prepare(tmp):
    for i, (m, expr) in enumerate(zip(METHODS, candidates(), strict=True)):
        path = tmp/(m+".slang")
        path.write_text(shader(expr), encoding="utf8")
        SHADERS[i] = m, path, "applyCurve", []


def audit(logs):
    require(len(candidates()) == len(METHODS), "search")
    seen = set()
    for r in rows(logs["check"]):
        s, m = r["case"], r["method"]
        require(s in CASES and m in METHODS and (s, m) not in seen, (s, m))
        seen.add((s, m))
        require(int(r["items"]) == 131072 and 0 <= float(r["max_error"]) <= 1e-6, (s, m))
    require(len(seen) == len(CASES)*len(METHODS), "incomplete checks")
    if "timing" in logs:
        t = summary(logs["timing"], CASES, METHODS, 5, 5)
        picked = min(METHODS[2:], key=lambda m: t["train", m][0])
        print("Selected", picked)
        for s in CASES[1:]:
            print(s, *(f"{100*(1-t[s, picked][0]/t[s, m][0]):+.2f}% vs {m}" for m in METHODS[:2]))


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS, prepare=prepare)
