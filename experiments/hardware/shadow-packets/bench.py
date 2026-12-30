"""Check the recorded packet experiment or run a fresh Windows CPU and GPU study."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
ENTRIES = "direct full rangeTest plane fullPlane wide widePlane buildPlane buildRange buildWide census".split()
METHODS = {
    "cpu": "scalar row direct rangeTest plane rowPlane hybrid freshRange freshPlane freshHybrid".split(),
    "gpu": "direct full wide rangeTest plane fullPlane widePlane freshRange freshPlane freshWide".split(),
}
FIXTURES = [(s, n, order) for s in ("flat", "ramp", "rough") for n in (2048, 131072)
            for order in (("mixed",) if s == "rough" else ("grouped", "scattered"))]
FILES = ["cpu", "gpu", "audit", "stats", "assembly"]


def require(ok, text):
    if not ok:
        raise ValueError(text)


def records(text):
    return csv.DictReader(io.StringIO(text))


def fixture(row):
    return row["scene"], int(row["tiles"]), row["layout"]


def wide(device, launches):
    """Pivot timing logs by trial without rounding the native output."""
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    methods = METHODS[device]
    writer.writerow(["launch", "scene", "tiles", "layout", "round", *methods])
    for launch, log in enumerate(launches, 1):
        rows = {}
        for r in records(log):
            key = (*fixture(r), int(r["round"]))
            cell = rows.setdefault(key, {})
            m = r["method"]
            require(m in methods and m not in cell, f"Bad method {m} at {key}")
            cell[m] = r["microseconds"]
        require(rows, "Empty launch")
        for key, cell in rows.items():
            writer.writerow([launch, *key, *(cell[m] for m in methods)])
    return stream.getvalue()


def assembly(listing):
    """MSVC listings include readable template names. Keep counts only."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["function", "packed_compare_instructions", "lines_with_ymm"])
    pattern = r"^.*?\bPROC\s+;\s+((?:rowKernel|packetKernel|build8)<[^>\n]+>|buildRows),"
    for match in re.finditer(pattern, listing, re.M):
        body = listing[match.end():].split("ENDP")[0].lower()
        writer.writerow([match[1], body.count("vpcmp"),
                         sum("ymm" in line for line in body.splitlines())])
    return out.getvalue()


def timings(device, log):
    methods = METHODS[device]
    data = {}
    for row in records(log):
        key = (int(row["launch"]), fixture(row), int(row["round"]))
        require(key not in data, f"Repeated observation {key}")
        values = [float(row[m]) for m in methods]
        require(all(math.isfinite(x) and x > 0 for x in values), f"Invalid timing at {key}")
        data[key] = values
    require(data, f"No {device} data")
    launches = range(1, 1 + max(i for i, _, _ in data))
    rounds = range(1 + max(i for _, _, i in data))
    require(set(data) == {(i, f, k) for i in launches for f in FIXTURES for k in rounds},
            f"Missing or unknown {device} trial")
    print(f"\n{device.upper()} microseconds per 131,072 queries. "
          f"Median of {len(launches)} launch medians, {len(rounds)} rounds each.")
    print("scene   tiles layout    " + "".join(f"{m:>12}" for m in methods))
    for f in FIXTURES:
        times = {m: [median(data[i, f, k][j] for k in rounds) for i in launches]
                 for j, m in enumerate(methods)}
        print(f"{f[0]:<6}{f[1]:7} {f[2]:<10}" +
              "".join(f"{median(times[m]):12.2f}" for m in methods))
        if f[0] == "ramp":
            controls = ("row", "direct") if device == "cpu" else ("direct", "full", "wide")
            control = min(controls, key=lambda m: median(times[m]))
            best = "hybrid" if device == "cpu" else "widePlane"
            fresh = "freshHybrid" if device == "cpu" else "freshWide"
            for m in dict.fromkeys([control, "plane", best, fresh]):
                t = times[m]
                packed = sorted(data[i, f, k][methods.index(m)] for i in launches for k in rounds)
                p95 = packed[math.ceil(0.95 * len(packed)) - 1]
                print(f"  {m:<12} launch medians {min(t):8.2f} to {max(t):8.2f} us"
                      f"    {median(times[control]) / median(t):6.2f}x vs {control}"
                      f"    pooled p95 {p95:.2f} us")
    return len(launches), len(rounds)


def report(logs):
    sizes = set()
    seen = set()
    for row in records(logs["audit"]):
        f = fixture(row)
        require(f not in seen, "Duplicate census")
        seen.add(f)
        n = int(row["queries"])
        width = int(row["subgroup_size"])
        sizes.add(width)
        proven = n * 7 // 8 if f[0] != "rough" else 0
        require(n == 131072 and int(row["plane_proven"]) == proven and
                int(row["minmax_proven"]) == (proven if f[0] == "flat" else 0),
                f"Unexpected coverage {f}")
        grouped = f[2] == "grouped"
        require(int(row["all_proven_packets8"]) == (proven // 8 if grouped else 0),
                f"Packet count {f}")
        all_lanes = int(row["lanes_in_all_proven_subgroups"])
        mixed = int(row["lanes_in_mixed_subgroups"])
        require(width > 0 and 0 <= all_lanes <= proven and 0 <= mixed <= n - all_lanes
                and all_lanes % width == 0 and mixed % width == 0, f"Subgroup counts {f}")
    require(seen == set(FIXTURES), "Missing census rows")
    print(f"Validated {len(seen)} census rows. Reported subgroup sizes {sorted(sizes)}.")
    asm = list(records(logs["assembly"]))
    scalar = [r for r in asm if r["function"] == "rowKernel<0,0>"]
    if scalar:
        require(int(scalar[0]["packed_compare_instructions"]) == 0 and
                int(scalar[0]["lines_with_ymm"]) == 0, "Recheck the scalar baseline in assembly")
    print(f"Recognized {len(asm)} assembly functions. See assembly.csv for static counts.")
    registers = [(r["pipeline"], r["value"]) for r in records(logs["stats"])
                 if r["statistic"] == "Register Count"]
    if registers:
        print("Driver register counts", dict(registers))
    else:
        print("Driver register counts unavailable")
    require(timings("cpu", logs["cpu"]) == timings("gpu", logs["gpu"]),
            "Unmatched CPU and GPU trial counts")


def run(sdk, launches, rounds):
    if os.name != "nt":
        raise SystemExit("Use an x64 Windows MSVC developer prompt for a new run.")
    sdk = sdk.resolve()
    with tempfile.TemporaryDirectory() as temp:
        def build(*args):
            subprocess.run(args, cwd=temp, check=True)

        for name in ENTRIES:
            spv = name + ".spv"
            build(sdk / "Bin/slangc.exe", ROOT / "packets.slang", "-entry", name,
                  "-target", "spirv", "-profile", "sm_6_6", "-O3", "-o", spv)
            build(sdk / "Bin/spirv-val.exe", "--target-env", "vulkan1.2", spv)
        build("cl.exe", "/nologo", "/EHsc", "/O2", "/arch:AVX2", "/FAs", "/std:c++17",
              f"/I{sdk / 'Include'}", ROOT / "packets.cpp", "/link",
              f"/LIBPATH:{sdk / 'Lib'}", "vulkan-1.lib")

        def execute(mode):
            return subprocess.check_output([Path(temp) / "packets.exe", mode, str(rounds)],
                                           cwd=temp, text=True)

        logs = {task: execute(task) for task in ("audit", "stats")}
        logs["assembly"] = assembly((Path(temp) / "packets.asm").read_text(errors="replace"))
        raw = {"cpu": [], "gpu": []}
        for i in range(launches):
            print(f"Running pair {i + 1} of {launches}", flush=True)
            for device in (("gpu", "cpu") if i % 2 else ("cpu", "gpu")):
                raw[device].append(execute(device))
        for device in raw:
            logs[device] = wide(device, raw[device])
        return logs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--sdk", type=Path, default=os.getenv("VULKAN_SDK"))
    parser.add_argument("--launches", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--read", type=Path, default=ROOT / "results")
    parser.add_argument("--save", type=Path, help="new directory to store a fresh run")
    a = parser.parse_args()
    if a.run:
        if min(a.launches, a.rounds) < 1 or not a.sdk:
            parser.error("set VULKAN_SDK or --sdk and positive counts")
        if a.save and a.save.exists():
            parser.error("choose a new directory for --save")
        logs = run(a.sdk, a.launches, a.rounds)
    else:
        if a.save:
            parser.error("--save requires --run")
        logs = {k: (a.read / (k + ".csv")).read_text(encoding="utf-8") for k in FILES}
    report(logs)
    if a.save:
        a.save.mkdir(parents=True)
        for k, log in logs.items():
            (a.save / (k + ".csv")).write_text(log, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
