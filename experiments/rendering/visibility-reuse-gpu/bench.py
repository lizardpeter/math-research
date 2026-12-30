"""Verify the integer projection, check the saved results or run on a Vulkan GPU."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
SCENES = "single pair four broad grille layers slits cycle wipe".split()
METHODS = "division scan direct fused reject repair perLight cached auto regional".split()
ENTRIES = ("generate direct scan anchors reject repair perLight quick choose fused cached "
           "partition regionFused regionQuick regionAnchors regionRepair regionCached").split()
PHASES = 24
FIELDS = [f"{m}_ms" for m in METHODS]
ERRORS = ["peak_vs_direct", "peak_vs_double", "peak_error_change"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_projection():
    code = (ROOT / "visibility.slang").read_text(encoding="utf-8")
    constants = re.search(r"factors\[9\]\s*=\s*\{([^}]+)\}", code)
    require(constants is not None, "Missing Q20 factors")
    gains = [int(x) for x in constants[1].split(",")]
    require(len(gains) == 9, "Expect nine depth levels")
    checks = 0
    for level, gain in enumerate(gains):
        d = 64 - 3 * level
        require(gain == (12 * 2**20 + d // 2) // d, "Incorrect Q20 factor")
        for z in range(-5119, 5120):
            n = z * gain + 8192
            require(-(2**31) <= n < 2**31 and (n >> 20) == (12 * z) // d,
                    f"Failed projection at level {level}, offset {z}")
            checks += 1
    print(f"{checks:,} integer projections match, including both signs.", flush=True)


def check_quality(log):
    rows = {}
    for row in csv.DictReader(io.StringIO(log)):
        key = row["scene"], row["method"]
        require(key not in rows and int(row["frames"]) == PHASES, f"Invalid row {key}")
        rows[key] = row
        for field, limit in zip(ERRORS, (1e-4, 1e-4, 2e-4)):
            require(0 <= float(row[field]) < limit, f"Tolerance exceeded for {key}")
        for field in ("visible_fraction", "changed_mask_fraction", "depth_mismatch_fraction"):
            require(0 <= float(row[field]) <= 1, f"Invalid fraction for {key}")
        picks = [int(row["chose_" + m]) for m in ("fused", "repair", "cached")]
        want = {"auto": 1, "regional": 90}.get(key[1], 0) * PHASES
        require(min(picks) >= 0 and sum(picks) == want, f"Invalid route count for {key}")
        if key[1] in ("direct", "division"):
            require(float(row[ERRORS[0]]) == 0, "Projection changed the reference")
    require(set(rows) == {(s, m) for s in SCENES for m in METHODS}, "Incomplete quality log")
    print("Maximum absolute errors")
    for field in ERRORS:
        peak, key = max((float(row[field]), key) for key, row in rows.items())
        print(f"  {field:<20} {peak:.7g}  {key[0]} / {key[1]}")


def pack(logs):
    """Make the raw GPU times easy to compare by phase without rounding them."""
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["launch", "scene", "phase", *FIELDS])
    for launch, log in enumerate(logs, 1):
        values = {}
        for row in csv.DictReader(io.StringIO(log)):
            key = row["scene"], int(row["phase"]), row["method"]
            require(key not in values, f"Duplicate timing {key}")
            values[key] = row["total_ms"]
        for scene in SCENES:
            for phase in range(PHASES):
                writer.writerow([launch, scene, phase,
                                 *(values.pop((scene, phase, m)) for m in METHODS)])
        require(not values, "Extraneous GPU data")
    return stream.getvalue()


def report(quality, times):
    check_quality(quality)
    data = {}
    for row in csv.DictReader(io.StringIO(times)):
        key = int(row["launch"]), row["scene"], int(row["phase"])
        require(key not in data, f"Duplicate phase {key}")
        data[key] = [float(row[f]) for f in FIELDS]
        require(all(math.isfinite(t) and t > 0 for t in data[key]), f"Invalid times for {key}")
    launches = sorted({k[0] for k in data})
    require(launches and launches == list(range(1, len(launches) + 1)), "Missing launch")
    expected = {(i, s, p) for i in launches for s in SCENES for p in range(PHASES)}
    require(set(data) == expected, "Expected every phase of each scene")
    print(f"\n{len(data)*len(METHODS):,} GPU timings in milliseconds. "
          f"Median of {len(launches)} launch means over {PHASES} phases.")
    print("scene    " + "".join(f"{m:>10}" for m in METHODS))
    rows = []
    for scene in SCENES:
        by_method = {}
        for j, method in enumerate(METHODS):
            by_method[method] = [mean(data[i, scene, p][j] for p in range(PHASES))
                                 for i in launches]
        print(f"{scene:<9}" + "".join(f"{median(t):10.4f}" for t in by_method.values()))
        for m in ("direct", "fused", "repair", "cached", "auto", "regional"):
            times = by_method[m]
            saved = [a - b for a, b in zip(by_method["fused"], times)]
            rows.append(f"{scene:<9} {m:<9} {min(times):8.4f} {max(times):8.4f} "
                        f"{median(saved):+10.4f} {sum(x > 0 for x in saved):5}")
    print("\nLaunch means and paired milliseconds saved against fused direct shading.")
    print("scene     method         min      max   saved_ms  wins")
    print("\n".join(rows))
    print("\nCycle sequence. Median time across launches at each phase, in ms.")
    print("phase    fused     auto    paired_saving")
    peaks = [0.0, 0.0]
    for phase in range(PHASES):
        frame = [data[i, "cycle", phase] for i in launches]
        direct = [v[METHODS.index("fused")] for v in frame]
        auto = [v[METHODS.index("auto")] for v in frame]
        diffs = [a - b for a, b in zip(direct, auto)]
        peaks[0] = max(peaks[0], median(direct))
        peaks[1] = max(peaks[1], median(auto))
        print(f"{phase:5} {median(direct):8.4f} {median(auto):8.4f} {median(diffs):+16.5f}")
    print(f"Peak  {peaks[0]:8.4f} {peaks[1]:8.4f}")


def run_gpu(sdk, launches):
    sdk = sdk.resolve()
    if os.name != "nt":
        raise SystemExit("Use a Windows x64 MSVC developer prompt to build this benchmark.")
    with tempfile.TemporaryDirectory() as tmp:
        def run(*args):
            subprocess.run(args, cwd=tmp, check=True)

        for name in ENTRIES:
            spv = name + ".spv"
            run(sdk / "Bin/slangc.exe", ROOT / "visibility.slang", "-entry", name,
                "-target", "spirv", "-profile", "sm_6_6", "-O3", "-o", spv)
            run(sdk / "Bin/spirv-val.exe", "--target-env", "vulkan1.2", spv)
        run("cl.exe", "/nologo", "/EHsc", "/O2", "/std:c++17", f"/I{sdk / 'Include'}",
            ROOT / "motion.cpp", "/link", f"/LIBPATH:{sdk / 'Lib'}", "vulkan-1.lib")
        binary = Path(tmp) / "motion.exe"
        print("Checking all pixels and sampled analytic values in a separate launch.", flush=True)
        quality = subprocess.check_output([binary, "--check"], cwd=tmp, text=True)
        logs = []
        for i in range(launches):
            print(f"Timing launch {i + 1} of {launches}", flush=True)
            logs.append(subprocess.check_output([binary], cwd=tmp, text=True))
        return quality, pack(logs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="build and use the first discrete GPU")
    parser.add_argument("--sdk", type=Path, default=os.getenv("VULKAN_SDK"))
    parser.add_argument("--launches", type=int, default=5)
    parser.add_argument("--save", type=Path, help="new directory for a fresh GPU run")
    parser.add_argument("--read", type=Path, default=ROOT / "results", help="recorded CSV directory")
    args = parser.parse_args()
    check_projection()
    if args.run:
        if args.launches < 1 or not args.sdk:
            parser.error("supply --sdk or VULKAN_SDK and request at least one launch")
        if args.save and args.save.exists():
            parser.error("choose a new directory for --save")
        quality, times = run_gpu(args.sdk, args.launches)
    else:
        if args.save:
            parser.error("--save requires --run")
        quality = (args.read / "quality.csv").read_text(encoding="utf-8")
        times = (args.read / "timings.csv").read_text(encoding="utf-8")
    report(quality, times)
    if args.save:
        args.save.mkdir(parents=True)
        for name, log in (("quality", quality), ("timings", times)):
            (args.save / f"{name}.csv").write_text(log, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
