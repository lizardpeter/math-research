"""Measure exact cumulative depth filters at matched integer precision."""
import argparse
import csv
import io
from itertools import product
from math import ceil
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import tempfile

from generate import WIDTHS, generate, listing

HERE = Path(__file__).resolve().parent
CASES = "tiny medium large repeat hot pile single".split()
SCANS = [f"batch{i}" for i in WIDTHS]
METHODS = SCANS + ["hist", "table", "four", "eight"]
FILES = ("assembly", "timings", "devices", "availability")
LAUNCHES, ROUNDS = range(1, 6), range(9)


def rows(raw):
    for r in csv.DictReader(io.StringIO(raw), strict=True):
        if None in r or None in r.values():
            raise ValueError("columns")
        yield r


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inventory():
    # Only export model and version fields. Never collect raw listings in the archive.
    def capture(*args):
        return subprocess.check_output(args, text=True, errors="replace", stderr=subprocess.PIPE)

    models = io.StringIO()
    out = csv.writer(models, lineterminator="\n")
    fields = ["deviceName", "driverVersion", "apiVersion", "deviceType"]
    out.writerow(fields)
    summary = capture("vulkaninfo.exe", "--summary")
    devices = re.split(r"(?m)^\s*GPU\d+:\s*$", summary)[1:]
    require(devices, "missing Vulkan inventory")
    for section in devices:
        found = dict(re.findall(r"(?m)^\s*(\w+)\s*=\s*([^\r\n]+)$", section))
        out.writerow([found[key].strip() for key in fields])
    info = capture("vulkaninfo.exe")
    checks = {}
    for ext in ("VK_KHR_pipeline_executable_properties", "VK_KHR_performance_query",
                "VK_INTEL_performance_query"):
        checks[ext] = int(bool(re.search(r"(?m)^\s*"+ext+r"\s+:", info)))
    for name in ("ncu", "ngfx", "nsys", "pcm", "vtune", "amduprofcli", "wpr"):
        checks[name] = int(bool(shutil.which(name+".exe")))
    if checks["wpr"]:
        try:
            sources = capture("wpr.exe", "-pmcsources")
        except subprocess.CalledProcessError:
            sources = ""
        for name in ("LLCReference", "LLCMisses", "CacheMisses", "UnhaltedCoreCycles"):
            checks[name] = int(bool(re.search(r"(?m)^\s*\d+\s+"+name+r"\s+", sources)))
    return {"devices": models.getvalue(), "availability":
            "name,found\n"+"".join(f"{k},{v}\n" for k, v in checks.items())}


def audit(logs):
    asm = {}
    for row in rows(logs["assembly"]):
        k = int(row.pop("width"))
        x = {a: int(b) for a, b in row.items()}
        require(k not in asm and min(x.values()) >= 0 and x["compare"] == x["subtract"] == k
                and 0 < x["registers"] <= 16, ("listing", k))
        asm[k] = x
    require(set(asm) == set(WIDTHS), "missing vector loop")
    devices = list(rows(logs["devices"]))
    require(devices and all(all(d[k] for k in ("deviceName", "apiVersion", "driverVersion", "deviceType"))
                            for d in devices), "device inventory")
    caps = {}
    for r in rows(logs["availability"]):
        require(r["found"] in {"0", "1"} and r["name"] not in caps, "inventory")
        caps[r["name"]] = int(r["found"])
    require({"VK_KHR_performance_query", "VK_KHR_pipeline_executable_properties", "wpr"} <= caps.keys(),
            "counter availability")
    return asm, devices, caps


def timings(raw, check=False):
    values, totals = {}, {}
    for r in rows(raw):
        name, m = r["scene"], r["method"]
        group = 0 if check else int(r["launch"])
        key = name, m, group, int(r["round"])
        n, total, repeats, ns = (int(r[k]) for k in ("n", "count_sum", "repeats", "ns"))
        expected = 4096 if name in ("tiny", "hot") else 65536 if name == "medium" else 1048576
        require(key not in values and n == expected and repeats == max(1, 262144//n) and ns > 0
                and n <= total <= 24*n and totals.setdefault(name, total) == total, key)
        values[key] = ns/repeats/1000
    require(set(values) == set(product(CASES, METHODS, [0] if check else LAUNCHES,
                                       [0] if check else ROUNDS)), "incomplete timings")
    return values


def measure(check):
    logs = inventory()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        (tmp/"queries.hpp").write_text(generate(), encoding="ascii")
        subprocess.run(["cl.exe", "/nologo", "/O2", "/arch:AVX2", "/EHsc", "/std:c++17",
                        "/W4", "/FA", f"/I{tmp}", HERE/"thresholds.cpp"], cwd=tmp, check=True)
        logs["assembly"] = listing((tmp/"thresholds.asm").read_text(errors="replace"))
        audit(logs)

        def execute(arg):
            return subprocess.check_output([tmp/"thresholds.exe", str(arg)], cwd=tmp, text=True)

        timings(execute("check"), True)
        if check:
            print(logs["assembly"], logs["devices"], logs["availability"])
            return
        stream = io.StringIO()
        writer = csv.writer(stream, lineterminator="\n")
        keys = ["scene", "method", "round", "n", "count_sum", "repeats", "ns"]
        writer.writerow(["launch", *keys])
        for i in LAUNCHES:
            for row in rows(execute(80938+i)):
                writer.writerow([i, *(row[k] for k in keys)])
        logs["timings"] = stream.getvalue()
        return logs


def summarize(raw):
    x = timings(raw)
    result = {}
    for s, m in product(CASES, METHODS):
        times = [[x[s, m, i, r] for r in ROUNDS] for i in LAUNCHES]
        per_launch = [median(v) for v in times]
        pool = sorted(y for v in times for y in v)
        result[s, m] = median(per_launch), pool[ceil(.95*len(pool))-1], per_launch
    return result


def report(logs, detail):
    asm, devices, caps = audit(logs)
    table = summarize(logs["timings"])
    print(logs["assembly"], devices, caps)
    print("Median microseconds per 24 thresholds", *METHODS)
    for s in CASES:
        print(s, *(f"{table[s, m][0]:.3f}" for m in METHODS))
        if detail:
            best = min(SCANS, key=lambda m: table[s, m][0])
            ref, _, trials = table[s, best]
            for m in METHODS:
                t, tail, v = table[s, m]
                print(f"  {m:10} p95 {tail:.3f} us, {100*(1-t/ref):+.2f}% vs {best}, "
                      f"{sum(x<y for x, y in zip(v, trials))}/5", v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--run", type=Path, help="a fresh directory")
    group.add_argument("--check-only", action="store_true")
    parser.add_argument("--detail", action="store_true")
    args = parser.parse_args()
    if args.run and args.run.exists():
        parser.error("use a new output directory")
    if args.run or args.check_only:
        archive = measure(args.check_only)
        if args.check_only:
            raise SystemExit(0)
    else:
        archive = {k: (HERE/"results"/(k+".csv")).read_text(encoding="utf8") for k in FILES}
    report(archive, args.detail)
    if args.run:
        args.run.mkdir(parents=True)
        for k, text in archive.items():
            (args.run/(k+".csv")).write_text(text, encoding="utf8", newline="\n")
