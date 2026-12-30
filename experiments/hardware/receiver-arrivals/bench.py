"""Charge for real host waits, staging, GPU work and restoring request order."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from trials import main, rows, require

import trials as u

CASES = ("aligned", "shuffled", "sparse", "unrelated", "paced", "gaps", "late")
METHODS = ("single", "ready", "four", "share", "place", "budget")
SHADERS = [(f"p{i}", "arrival.slang", "count", [f"P={i}"]) for i in range(1, 5)]
END = {"paced": 2450, "gaps": 560, "late": 1770}


def collect(run, tmp):
    data = [run("run", i) for i in range(5)]
    records = [["launch", *next(u.rows(data[0])).keys()]]
    records.extend([i, *r.values()] for i, raw in enumerate(data) for r in u.rows(raw))
    return {"timing": u.pivot(data, METHODS), "latency": u.table(records)}


def audit(logs):
    refs = {}
    for r in rows(logs["check"]):
        s = r["case"]
        require(s in CASES and s not in refs, s)
        refs[s] = int(r["sum"])
        matched = {"sparse": 8192, "unrelated": 0}.get(s, 32768)
        require(int(r["matches"]) == matched and int(r["ordered"]) ==
                (0 if s in ("sparse", "shuffled", "unrelated") else 32768), s)
    require(set(refs) == set(CASES) and len({refs[s] for s in CASES if s not in ("sparse", "unrelated")}) == 1,
            "equivalent arrivals")
    if "latency" not in logs:
        return
    times = {(r["case"], int(r["launch"]), int(r["round"])): r for r in rows(logs["timing"])}
    samples, seen = {}, set()
    for r in rows(logs["latency"]):
        s, m, i, j = r["case"], r["method"], int(r["launch"]), int(r["round"])
        key = s, m, i, j
        values = [float(r[f"q{k}"]) for k in range(8)]
        require(key not in seen and m in METHODS and all(u.math.isfinite(x) and x > 0 for x in values), key)
        require(abs(values[-1]+END.get(s, 0)-float(times[s, i, j][m])) < .001 and
                r["us"] == times[s, i, j][m] and 2 <= int(r["calls"]) <= 8, key)
        seen.add(key)
        samples.setdefault((s, m), []).extend(values)
    require(seen == set(u.product(CASES, METHODS, range(5), range(5))), "missing arrivals")
    scores = {k: (sorted(v)[189], sum(x > 600 for x in v)) for k, v in samples.items()}
    print("request p95 us and count over 600 us out of 200", *METHODS)
    for s in CASES:
        print(s, *(scores[s, m] for m in METHODS))
    return scores


if __name__ == "__main__":
    main(ROOT, __doc__, audit, CASES, METHODS, 5, 5, SHADERS, acquire=collect, extra=("latency",))
