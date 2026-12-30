"""Check recorded CPU/GPU sequences. Use --run for a new Windows x64 measurement."""
import argparse
import csv
import io
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "shadow-packets"
SIZES = (1, 2, 3, 4, 8, 16)
SCENES = ("scattered", "grouped", "rough")
METHODS = {
    "cpu": "row packet ready rebuild reuse packedFromRows rowProof".split(),
    "gpu": "full wide ready rebuild reuse nativeProof convertDirect convertProof fusedProof".split(),
}
# A control and candidates in the same input representation.
GROUPS = {
    "cpu": [(("row", "packet"), ("reuse",)), (("row",), ("rowProof", "packedFromRows"))],
    "gpu": [(("wide",), ("reuse",)), (("full", "convertDirect"),
                                      ("nativeProof", "convertProof", "fusedProof"))],
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pack(device, logs):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    methods = METHODS[device]
    writer.writerow(["launch", "scene", "batches", "round", *methods])
    for i, log in enumerate(logs, 1):
        cells = {}
        for row in csv.DictReader(io.StringIO(log)):
            key = row["scene"], int(row["batches"]), int(row["round"])
            cell = cells.setdefault(key, {})
            m = row["method"]
            require(m in methods and m not in cell, f"Unexpected timing {key} {m}")
            cell[m] = row["total_us"]
        require(cells, "Empty launch")
        for key, cell in sorted(cells.items()):
            writer.writerow([i, *key, *(cell[m] for m in methods)])
    return stream.getvalue()


def load(device, log):
    values = {}
    for row in csv.DictReader(io.StringIO(log)):
        key = row["scene"], int(row["batches"]), int(row["launch"]), int(row["round"])
        require(key not in values, "Duplicate trial")
        cell = {m: float(row[m]) for m in METHODS[device]}
        require(all(0 < t and math.isfinite(t) for t in cell.values()), "Invalid time")
        values[key] = cell
    require(values, "No data")
    launches = range(1, max(k[2] for k in values) + 1)
    rounds = range(max(k[3] for k in values) + 1)
    require(set(values) == {(s, n, i, r) for s in SCENES for n in SIZES
                            for i in launches for r in rounds}, "Incomplete experiment")
    return values, launches, rounds


def summarize(device, log, verbose=False):
    data, launches, rounds = load(device, log)
    print(f"\n{device.upper()} total sequence time in us. {len(launches)} launches, "
          f"{len(rounds)} rounds each. Median of launch medians.")
    print("scene      n " + "".join(f"{k:>16}" for k in METHODS[device]))
    for scene in SCENES:
        winners = {}
        for n in SIZES:
            samples = {m: [[data[scene, n, i, r][m] for r in rounds] for i in launches]
                       for m in METHODS[device]}
            per_run = {m: list(map(median, raw)) for m, raw in samples.items()}
            times = {k: median(v) for k, v in per_run.items()}
            print(f"{scene:<10}{n:2} " + "".join(f"{t:16.2f}" for t in times.values()))
            for controls, candidates in GROUPS[device]:
                base = min(controls, key=times.get)
                for m in candidates:
                    wins = sum(x < y for x, y in zip(per_run[m], per_run[base]))
                    if wins == len(launches):
                        winners.setdefault(m, []).append(n)
                    if verbose:
                        series = sorted(x for run in samples[m] for x in run)
                        tail = series[math.ceil(len(series) * 0.95) - 1]
                        print(f"  {m} vs {base} {times[base]/times[m]:.3f}x, "
                              f"{wins}/{len(launches)} launches, p95 {tail:.2f} us, "
                              f"launch medians {min(per_run[m]):.2f} to {max(per_run[m]):.2f}")
        print("  Faster in every launch by batch count", winners)
    return len(launches), len(rounds)


def acquire(args):
    if os.name != "nt":
        raise SystemExit("Build using an x64 Windows MSVC developer prompt.")
    sdk = args.sdk.resolve()
    with tempfile.TemporaryDirectory() as tmp:
        def build(*cmd):
            subprocess.run(cmd, cwd=tmp, check=True)

        for src, names in [(OLD / "packets.slang", "full wide buildWide widePlane fullPlane buildPlane"),
                           (HERE / "prepare.slang", "packOnly packBuild")]:
            for name in names.split():
                build(sdk / "Bin/slangc.exe", src, "-entry", name, "-target", "spirv",
                      "-profile", "sm_6_6", "-O3", "-o", name + ".spv")
                build(sdk / "Bin/spirv-val.exe", "--target-env", "vulkan1.2", name + ".spv")
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
              f"/I{sdk / 'Include'}", HERE / "sequence.cpp", "/link",
              f"/LIBPATH:{sdk / 'Lib'}", "vulkan-1.lib")
        exe = Path(tmp) / "sequence.exe"
        for device in METHODS:
            build(exe, device, "0")
        if args.check_only:
            return None
        runs = {d: [] for d in METHODS}
        for i in range(args.launches):
            print(f"Running pair {i+1} of {args.launches}", flush=True)
            for d in (("cpu", "gpu") if i % 2 else ("gpu", "cpu")):
                runs[d].append(subprocess.check_output([exe, d, str(args.rounds)], cwd=tmp, text=True))
        return {d: pack(d, logs) for d, logs in runs.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="compile and check without timing")
    parser.add_argument("--sdk", type=Path, default=os.getenv("VULKAN_SDK"))
    parser.add_argument("--read", type=Path, default=HERE / "results")
    parser.add_argument("--save", type=Path)
    parser.add_argument("--launches", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--detail", action="store_true")
    a = parser.parse_args()
    if a.save and (a.save.exists() or not a.run or a.check_only):
        parser.error("use --save with --run and a new directory")
    if a.run or a.check_only:
        if not a.sdk or min(a.launches, a.rounds) < 1:
            parser.error("supply the SDK root and positive trial counts")
        logs = acquire(a)
        if logs is None:
            return
    else:
        logs = {d: (a.read / (d + ".csv")).read_text(encoding="utf-8") for d in METHODS}
    require(len({summarize(d, logs[d], a.detail) for d in METHODS}) == 1, "Mismatched trial counts")
    if a.save:
        a.save.mkdir(parents=True)
        for d, text in logs.items():
            (a.save / (d + ".csv")).write_text(text, newline="\n", encoding="utf-8")


if __name__ == "__main__":
    main()
