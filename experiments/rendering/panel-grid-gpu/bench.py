"""Run the optional Windows Vulkan benchmark or summarize the recorded trials."""
import argparse
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
ENTRIES = ("full", "cubic", "grid", "polygrid", "finish", "polyfinish",
           "grid4", "polygrid4", "finish4", "polyfinish4", "grid2", "finish2")


def summarize(logs):
    trials = {}
    for log in logs:
        seen = set()
        for line in log.splitlines():
            if not line.startswith("lights "):
                continue
            tokens = line.split()
            key = (int(tokens[1]), float(tokens[3]), int(tokens[5]), *tokens[6:8])
            if key in seen:
                raise ValueError(f"Duplicate trial row {key}")
            seen.add(key)
            row = {k: float(v) for k, v in zip(tokens[8::2], tokens[9::2])}
            if not (row["max_vs_full"] < 1e-4 and row["max_vs_f64_sample"] < 1e-4):
                raise ValueError(f"Accuracy check failed for {key}")
            trials.setdefault(key, []).append(row["median_ms"])
        if len(seen) != 17 or set(trials) != seen:
            raise ValueError("Expected all 17 methods across three fixtures")
    print(f"GPU milliseconds, median of {len(logs)} launch medians and range across launches")
    print("panels   gap   grid     factor    stride   median    minimum   maximum  speedup")
    medians = {key: statistics.median(times) for key, times in trials.items()}
    for key, times in trials.items():
        lights, gap, step, factor, stride = key
        baseline = medians[lights, gap, 1, "base", "direct"]
        print(f"{lights:6} {gap:5.1f} {step:6} {factor:>10} {stride:>9} "
              f"{medians[key]:8.4f} {min(times):10.4f} {max(times):9.4f} "
              f"{baseline/medians[key]:7.3f}x")


def benchmark(sdk, launches):
    sdk = sdk.resolve()
    if os.name != "nt":
        raise SystemExit("The build helper expects a Windows x64 MSVC developer prompt.")
    with tempfile.TemporaryDirectory() as tmp:
        def run(*args):
            subprocess.run(args, cwd=tmp, check=True)

        for name in ENTRIES:
            binary = name + ".spv"
            run(sdk / "Bin/slangc.exe", ROOT / "wall.slang", "-entry", name,
                "-target", "spirv", "-profile", "sm_6_6", "-O3", "-o", binary)
            run(sdk / "Bin/spirv-val.exe", "--target-env", "vulkan1.2", binary)
        run("cl.exe", "/nologo", "/EHsc", "/O2", "/std:c++17", f"/I{sdk / 'Include'}",
            ROOT / "wall.cpp", "/link", f"/LIBPATH:{sdk / 'Lib'}", "vulkan-1.lib")
        logs = []
        for k in range(launches):
            print(f"Launch {k + 1} / {launches}", flush=True)
            log = subprocess.check_output([Path(tmp) / "wall.exe"], cwd=tmp, text=True)
            print(log, end="")
            logs.append(log)
        summarize(logs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="build and run on a discrete Vulkan GPU")
    parser.add_argument("--sdk", type=Path, default=os.getenv("VULKAN_SDK"))
    parser.add_argument("--launches", type=int, default=5)
    args = parser.parse_args()
    if args.run:
        if args.launches < 1 or not args.sdk:
            parser.error("set --sdk or VULKAN_SDK and select at least one launch")
        benchmark(args.sdk, args.launches)
    else:
        files = sorted((ROOT / "results").glob("run-*.txt"))
        if not files:
            parser.error("no recorded results found")
        summarize([p.read_text(encoding="utf-8") for p in files])
