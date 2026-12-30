"""Measure triangle visibility, or verify and summarize archived block statistics."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median, stdev
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SCENES = dict(blade=1, reverse=1, overlap=3, mesh=2, scattered=4,
              sliver=2, crowd=7, texture=3, dark=1)
SIDES = dict(grid=(1, 2, 3, 4, 6, 8, 12, 16, 24), clear=(1, 2, 4, 8, 16),
             one=(1, 2, 4, 8, 16), sum=(1, 2, 4, 8, 16), local=(1, 2, 4, 8, 16),
             clip=(0,), contour=(0,), subsets=(0,))
BLOCKS, LAUNCHES, VIEWS = 20, 5, 24
COLUMNS = ["method", "side", "block", "mse", "bias", "peak"] + [
    f"batch_ns{i+1}" for i in range(LAUNCHES)]
CHECKS = "scene view faces full visible clip_error contour_error fallback support_fraction subsets_error terms".split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def extra_seeds(tmp, output):
    subprocess.run(["cl", "/nologo", "/std:c++17", "/O2", "/arch:AVX2", "/EHsc", "/fp:precise",
                    "/W4", str(ROOT / "bias.cpp")], cwd=tmp, check=True)
    data = subprocess.check_output([Path(tmp) / "bias.exe"], text=True)
    with (output / "bias.csv").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data)


def audit_bias(folder):
    records = {(s, m): {} for s in ("sliver", "crowd") for m in ("sum", "local")}
    for row in rows(folder / "bias.csv", "scene method block mse bias peak".split()):
        series = records[row["scene"], row["method"]]
        block = int(row["block"])
        mse, bias, peak = (float(row[c]) for c in ("mse", "bias", "peak"))
        require(0 <= block < 128 and block not in series and all(map(math.isfinite, (mse, bias, peak)))
                and 0 <= mse <= peak**2 + 1e-12 and bias**2 <= mse + 1e-12 and peak >= 0, "extra seed")
        series[block] = mse, bias, peak
    for key, series in records.items():
        require(len(series) == 128, "missing seed")
        mses, biases, peaks = zip(*series.values())
        print("Extra seeds", *key, f"RMS {100*math.sqrt(mean(mses)):.4f}% "
              f"bias {100*mean(biases):+.4f} +/- {100*1.979*stdev(biases)/math.sqrt(len(biases)):.4f}% "
              f"peak {100*max(peaks):.3f}%")


def collect(output):
    output.mkdir(parents=True, exist_ok=False)
    archive = {s: {} for s in SCENES}
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "bench.exe"
        subprocess.run(["cl", "/nologo", "/std:c++17", "/O2", "/arch:AVX2", "/EHsc", "/fp:precise",
                        "/W4", str(ROOT / "bench.cpp")], cwd=tmp, check=True)
        checks = subprocess.check_output([exe, "check"], text=True)
        (output / "checks.csv").write_text(checks, encoding="utf-8", newline="\n")
        for i in range(LAUNCHES):
            data = subprocess.check_output([exe, str(37021 + 71*i)], text=True)
            seen = set()
            for row in csv.DictReader(data.splitlines()):
                scene = row["scene"]
                key = row["method"], int(row["side"]), int(row["block"])
                require((scene, key) not in seen, "duplicate measurement")
                seen.add((scene, key))
                errors = [row[k] for k in ("mse", "bias", "peak")]
                values = archive[scene].setdefault(key, errors.copy())
                require(len(values) == i+3 and values[:3] == errors, "sampling changed across launches")
                values.append(row["batch_ns"])
            require(len(seen) == len(SCENES)*BLOCKS*sum(map(len, SIDES.values())), "incomplete run")
        extra_seeds(tmp, output)
    for name, records in archive.items():
        with (output / (name+".csv")).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(COLUMNS)
            for key, values in sorted(records.items()):
                writer.writerow([*key, *values])


def rows(path, header):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames == header, "wrong schema")
        for row in reader:
            require(None not in row and all(row.values()), "ragged CSV")
            yield row


def check_geometry(folder):
    seen = set()
    errors, supports = [], {s: [] for s in SCENES}
    terms = {s: [] for s in SCENES}
    fallbacks = 0
    for row in rows(folder / "checks.csv", CHECKS):
        s = row["scene"]
        key = s, int(row["view"])
        require(s in SCENES and 0 <= key[1] < VIEWS and key not in seen, "wrong view")
        seen.add(key)
        full, vis, clip, contour, fallback, support, subsets, count = (float(row[k]) for k in CHECKS[3:])
        require(int(row["faces"]) == SCENES[s] and 0 < full < 6 and -1e-12 <= vis <= full + 1e-10,
                "geometry inconsistency")
        require(0 <= clip <= 1e-9 and 0 <= contour <= 1e-9 and 0 <= support <= 1, "analytic mismatch")
        require(fallback in (0, 1) and (s != "mesh" or fallback == 1), "ownership")
        require((s != "dark" or abs(vis) <= 1e-12) and (s != "scattered" or support == 0), "control")
        cells = 4 if s == "texture" else 1
        require(0 <= subsets <= 1e-9 and cells <= count <= cells*2**SCENES[s], "intersection terms")
        terms[s].append(count)
        errors.extend([clip, contour, subsets])
        supports[s].append(support)
        fallbacks += int(fallback)
    require(len(seen) == len(SCENES)*VIEWS, "missing view")
    print(f"{len(seen)} views, maximum absolute reference error {max(errors):.3g}, {fallbacks} fallbacks")
    return {s: mean(v) for s, v in supports.items()}, {s: mean(v) for s, v in terms.items()}


def read(folder, s):
    data = {(m, n): {} for m in SIDES for n in SIDES[m]}
    for row in rows(folder / (s+".csv"), COLUMNS):
        method, n, block = row["method"], int(row["side"]), int(row["block"])
        series = data[method, n]
        require(0 <= block < BLOCKS and block not in series, "unexpected block")
        values = [float(row[k]) for k in COLUMNS[3:]]
        mse, bias, peak, *times = values
        require(all(map(math.isfinite, values)) and min(times) > 0, "invalid record")
        require(0 <= mse <= peak**2 + 1e-12 and bias**2 <= mse + 1e-12 and peak >= 0, "invalid moment")
        if (n == 0 or (SCENES[s] == 1 and method == "one") or
                (method in ("sum", "local") and (SCENES[s] == 1 or s in ("mesh", "scattered"))) or
                (s == "dark" and method == "grid")):
            require(peak < 1e-9, "exact control")
        series[block] = values
    table = {}
    for key, series in data.items():
        require(len(series) == BLOCKS, "missing seed block")
        mses, biases, peaks, *launches = zip(*series.values())
        latency = [median(x)/(VIEWS*12) for x in launches]
        table[key] = dict(ns=median(latency), times=latency, rms=100*math.sqrt(mean(mses)),
                          bias=100*mean(biases), half=100*2.093*stdev(biases)/math.sqrt(BLOCKS),
                          peak=100*max(peaks))
    return table


def summarize(folder, detail):
    support, terms = check_geometry(folder)
    audit_bias(folder)
    for scene in SCENES:
        data = read(folder, scene)
        best = min(data[m, 0]["ns"] for m in ("clip", "contour", "subsets"))
        print(f"{scene} support {100*support[scene]:.2f}% | clip {data['clip',0]['ns']:.1f}"
              f" | contour {data['contour',0]['ns']:.1f} | subsets {data['subsets',0]['ns']:.1f} ns"
              f" ({terms[scene]:.1f} terms)")
        for budget in (500, 1000, best):
            eligible = []
            for method in SIDES:
                sizes = [n for n in SIDES[method] if data[method, n]["ns"] <= budget]
                if not sizes:
                    continue
                n = max(sizes)
                v = data[method, n]
                eligible.append(f"{method}{n} {v['ns']:.0f}ns {v['rms']:.3f}%")
            print(f"  {budget:.1f} ns | " + " | ".join(eligible))
        if detail:
            for (method, n), v in data.items():
                print(f"  {method:7} {n:2} {v['ns']:7.1f} ns [{min(v['times']):.1f},"
                      f"{max(v['times']):.1f}] RMS {v['rms']:.5f}% bias {v['bias']:+.5f}"
                      f" +/- {v['half']:.5f}% peak {v['peak']:.4f}%")
    print(len(SCENES)*BLOCKS*sum(map(len, SIDES.values()))*LAUNCHES, "timed blocks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="compile with MSVC and write a fresh directory")
    parser.add_argument("--detail", action="store_true")
    options = parser.parse_args()
    if options.run:
        collect(options.run.resolve())
    summarize(options.run or ROOT / "results", options.detail)
