"""Read recorded lighting errors/times or build the test in an x64 MSVC prompt."""
import argparse
import csv
import io
from itertools import product
from math import sqrt, isfinite
from pathlib import Path
from statistics import mean, median, stdev
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SCENES = "edge steps notch grille reverse clear dark".split()
METHODS = "iid grid pairs clearCV proxyCV fitCV band strips strips4 sweep".split()
KEY = ["scene", "method", "block"]
METRICS = ["rays", "mean", "mse", "max_abs"]
TIMES = ["us_" + str(i + 1) for i in range(5)]
B = range(20)
EXPECTED = set(product(SCENES, METHODS, B))


def parse(f):
    data = {}
    for r in csv.DictReader(f):
        k = (r["scene"], r["method"], int(r["block"]))
        if k in data:
            raise ValueError("duplicate")
        data[k] = r
    if set(data) != EXPECTED:
        raise ValueError("unexpected blocks")
    return data


def save(streams, dest):
    all_runs = [parse(f) for f in streams]
    if len(all_runs) != 5:
        raise ValueError("expected five launches")
    with dest.open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(KEY + METRICS + TIMES)
        for k in sorted(EXPECTED):
            observations = [[d[k][m] for m in METRICS] for d in all_runs]
            if any(v != observations[0] for v in observations):
                raise ValueError("seed replay changed")
            w.writerow([*k, *observations[0], *(d[k]["total_us"] for d in all_runs)])


def audit(stream):
    rows = list(csv.DictReader(stream))
    cases = {"edge": "proxyCV", "notch": "clearCV", "grille": "strips4"}
    if len(rows) != len(cases)*512:
        raise ValueError("incomplete audit")
    for s, m in cases.items():
        vals = {int(r["block"]): float(r["mean"]) for r in rows if r["scene"] == s and r["method"] == m}
        if set(vals) != set(range(512)):
            raise ValueError("missing audit seeds")
        print(s, m, "new bias %, approximate 95% half-width",
              round(100*mean(vals.values()), 4), round(100*1.965*stdev(vals.values())/sqrt(len(vals)), 4))


def collect(dest):
    with tempfile.TemporaryDirectory() as temp:
        exe = Path(temp) / "control.exe"
        subprocess.run(["cl", "/nologo", "/EHsc", "/std:c++17", "/arch:AVX2", "/fp:precise",
                        "/O2", "/FAs", str(HERE / "control.cpp")], cwd=temp, check=True)
        save((io.StringIO(subprocess.check_output([str(exe)], text=True)) for _ in TIMES), dest)
        audit(io.StringIO(subprocess.check_output([str(exe), "--audit"], text=True)))


def report(path):
    with path.open(newline="") as f:
        d = parse(f)
    print("seed statistics over 20 independent blocks, each with 2048 estimates")
    print("scene method tests RMSE% bias% +/-95% variance ns [range] MSE*ns peak% delta-MSE*ns-vs-grid +/-95%")
    for s, m in product(SCENES, METHODS):
        rows = [d[s, m, i] for i in B]
        def vec(col):
            return [float(r[col]) for r in rows]
        for r in rows:
            bias, mse, peak = (float(r[k]) for k in METRICS[1:])
            if not (bias*bias <= mse + 1e-15 and mse <= peak*peak + 1e-15):
                raise ValueError("inconsistent error moments")
            if any(not isfinite(float(r[k])) or float(r[k]) <= 0 for k in TIMES):
                raise ValueError("bad timing")
            if m == "sweep" and peak > 1e-12:
                raise ValueError("rectangle union mismatch")
        tests = {int(r["rays"]) for r in rows}
        if len(tests) != 1 or not 0 <= min(tests) <= 16:
            raise ValueError("visibility test count")
        costs = [median(vec(t)) * 1000 / 2048 for t in TIMES]
        ns = median(costs)
        mse, bias = mean(vec("mse")), mean(vec("mean"))
        ci = 2.093 * stdev(vec("mean")) / sqrt(len(rows))
        grid_ns = median(median(float(d[s, "grid", i][t]) for i in B) for t in TIMES) * 1000 / 2048
        delta = [ns * float(d[s, m, i]["mse"]) - grid_ns * float(d[s, "grid", i]["mse"]) for i in B]
        half = 2.093 * stdev(delta) / sqrt(len(delta))
        print(f"{s:7} {m:8} {min(tests):2} {100*sqrt(mse):6.2f} {100*bias:+6.3f} "
              f"{100*ci:5.3f} {max(0,mse-bias*bias):.6f} {ns:5.1f} "
              f"[{min(costs):5.1f},{max(costs):5.1f}] {mse*ns:6.2f} {100*max(vec('max_abs')):6.1f} "
              f"{mean(delta):+6.2f} {half:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--read", type=Path, default=HERE / "results.csv")
    p.add_argument("--run", type=Path, metavar="NEW_CSV")
    a = p.parse_args()
    if a.run:
        collect(a.run)
    report(a.run or a.read)
