"""Run numerical studies, validate recorded benchmarks or check the edge shaders."""
import argparse
import csv
from pathlib import Path
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent / "experiments"
EDGE = ROOT / "approximation" / "polygon-edge"
CHECKS = [
    ROOT / "rendering" / "panel-irradiance" / "field_check.py",
    ROOT / "rendering" / "curved-reuse" / "bound.py",
    ROOT / "approximation" / "panel-algebra" / "fit.py",
    ROOT / "linear-algebra" / "moving-shadow" / "rank_check.py",
    ROOT / "geometry" / "depth-bounds" / "depth_check.py",
    ROOT / "geometry" / "slope-chords" / "envelope.py",
    ROOT / "hardware" / "depth-textures" / "weights.py",
    ROOT / "geometry" / "weighted-motion" / "enumerate_rects.py",
]


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def verify_records():
    # Keep the list explicit. Reader mode never passes --run or writes a result.
    readers = [
        "approximation/panel-algebra/bench.py",
        "geometry/layer-updates/bench.py",
        "geometry/masked-depth/bench.py",
        "geometry/motion-expiry/bench.py",
        "geometry/motion-outliers/bench.py",
        "geometry/adaptive-exceptions/bench.py",
        "geometry/paired-bounds/bench.py",
        "geometry/receiver-plane/bench.py",
        "geometry/refresh-on-fallback/bench.py",
        "geometry/slope-chords/bench.py",
        "geometry/weighted-motion/bench.py",
        "hardware/depth-textures/bench.py",
        "hardware/gpu-fallback/bench.py",
        "hardware/reuse-masks/bench.py",
        "hardware/gpu-fallback/transfer.py",
        "hardware/layout-search/bench.py",
        "hardware/lane-permutation/bench.py",
        "hardware/relative-lights/bench.py",
        "hardware/panel-rays/bench.py",
        "hardware/phase-fit/bench.py",
        "hardware/ggx-lobes/bench.py",
        "hardware/fog-runs/bench.py",
        "hardware/gloss-bounds/bench.py",
        "hardware/differential-tiles/bench.py",
        "hardware/gloss-routing/bench.py",
        "hardware/gloss-routing/follow.py",
        "hardware/shadow-intervals/bench.py",
        "hardware/kernel-search/bench.py",
        "hardware/continuous-shadows/bench.py",
        "hardware/continuous-shadows/refresh.py",
        "hardware/continuous-shadows/decide.py",
        "hardware/continuous-shadows/proof.py",
        "hardware/atlas-restore/bench.py",
        "hardware/filter-groups/bench.py",
        "hardware/receiver-order/bench.py",
        "hardware/relative-lights/steady.py",
        "hardware/relative-lights/prefix/bench.py",
        "hardware/temporal-field/steady.py",
        "hardware/temporal-field/lanes/bench.py",
        "hardware/temporal-field/lanes/steady.py",
        "hardware/temporal-field/bench.py",
        "engine/motion-guard/bench.py",
        "hardware/heterogeneous-split/bench.py",
        "hardware/blur-fusion/bench.py",
        "engine/bounded-prediction/bench.py",
        "engine/transpose-choice/bench.py",
        "hardware/curve-search/bench.py",
        "engine/cluster-fields/bench.py",
        "engine/mesh-visibility/bench.py",
        "engine/entity-migration/bench.py",
        "engine/ray-order/bench.py",
        "engine/character-simd/bench.py",
        "hardware/receiver-arrivals/bench.py",
        "hardware/predicted-layout/bench.py",
        "hardware/residual-packets/bench.py",
        "hardware/residual-sequences/bench.py",
        "hardware/residual-sequences/batches.py",
        "hardware/layout-search/offset.py",
        "hardware/shadow-packets/bench.py",
        "hardware/shadow-reuse/bench.py",
        "hardware/shadow-stages/bench.py",
        "hardware/shadow-updates/bench.py",
        "hardware/simd-fallback/bench.py",
        "hardware/texture-order/bench.py",
        "hardware/texture-bins/bench.py",
        "hardware/vector-pressure/bench.py",
        "linear-algebra/crossing-shadows/bench.py",
        "linear-algebra/online-shadows/bench.py",
        "linear-algebra/piecewise-motion/bench.py",
        "linear-algebra/piecewise-motion/gating.py",
        "linear-algebra/piecewise-motion/boundaries.py",
        "rendering/curved-reuse/bench.py",
        "rendering/directional-reuse/bench.py",
        "rendering/panel-control/bench.py",
        "rendering/triangle-light/bench.py",
        "rendering/shadow-groups/bench.py",
        "rendering/shadow-frame/bench.py",
        "rendering/shadow-frame/codes.py",
        "rendering/shadow-frame/terraces.py",
        "rendering/shadow-frame/borders.py",
        "rendering/panel-grid-gpu/bench.py",
        "rendering/repriced-shading/bench.py",
        "rendering/visibility-reuse-gpu/bench.py",
        "scheduling/live-choice/bench.py",
        "scheduling/live-choice/stress.py",
        "scheduling/probe-cost/bench.py",
        "scheduling/probe-cost/hold.py",
        "scheduling/feedback/bench.py",
    ]
    # Reject broken tables even if a particular reader uses only some columns.
    tables = sorted(table for pattern in ("*/*/results/*.csv", "*/*/*/results/*.csv",
                                           "*/*/steady/*.csv", "*/*/*/steady/*.csv", "*/*/fine/*.csv", "*/*/stress/*.csv", "*/*/hold/*.csv",
                                           "*/*/codes/*.csv", "*/*/sustained/*.csv", "*/*/terraces/*.csv", "*/*/borders/*.csv", "*/*/vectors/*.csv", "*/*/batches/*.csv", "*/*/results*.csv", "*/*/boundaries.csv", "*/*/replay.csv")
                    for table in ROOT.glob(pattern))
    for table in tables:
        with table.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            if not header or len(header) != len(set(header)) or not all(header):
                raise ValueError(f"Missing or duplicate column in {table}")
            for row in reader:
                if len(row) != len(header):
                    raise ValueError(f"Bad field count in {table} at line {reader.line_num}")
    print(f"Checked column structure of {len(tables)} CSV files.", flush=True)
    for study in ("temporal-field", "temporal-field/lanes", "relative-lights"):
        folder = ROOT / "hardware" / study
        standard = (folder / "results" / "check.csv").read_text(encoding="utf-8")
        steady = (folder / "steady" / "check.csv").read_text(encoding="utf-8")
        if standard != steady:
            raise ValueError(f"Conditioning changed the archived correctness checks for {study}")
    for name in readers:
        print(f"Checking {name}", flush=True)
        subprocess.run([sys.executable, "-B", str(ROOT / name)], stdout=subprocess.DEVNULL, check=True)
    restore = ROOT / "hardware" / "atlas-restore" / "bench.py"
    print("Checking the partial shadow restore holdout", flush=True)
    subprocess.run([sys.executable, "-B", str(restore), "--holdout"], stdout=subprocess.DEVNULL, check=True)
    groups = ROOT / "hardware" / "filter-groups" / "bench.py"
    print("Checking the grouped filter controls", flush=True)
    subprocess.run([sys.executable, "-B", str(groups), "--controls"], stdout=subprocess.DEVNULL, check=True)
    order = ROOT / "hardware" / "receiver-order" / "bench.py"
    print("Checking the receiver order probe", flush=True)
    subprocess.run([sys.executable, "-B", str(order), "--probe"], stdout=subprocess.DEVNULL, check=True)
    fine = ROOT / "hardware" / "texture-bins" / "bench.py"
    print("Checking the two-level binning results", flush=True)
    subprocess.run([sys.executable, "-B", str(fine), "--fine"], stdout=subprocess.DEVNULL, check=True)
    scheduler = ROOT / "scheduling" / "phase-budget"
    actual = subprocess.check_output([sys.executable, "-B", str(scheduler / "schedule.py")], text=True)
    expected = (scheduler / "replay.csv").read_text(encoding="utf-8")
    if actual != expected:
        raise ValueError("The scheduling replay no longer matches the timing inputs")
    run(sys.executable, "-B", ROOT.parent / "reports" / "comparisons.py")
    print(f"Passed {len(readers)} recorded result readers, the restore holdout, filter controls, receiver probe, fine binning and scheduling replays.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--shaders", action="store_true", help="also compile the Slang edge study")
    group.add_argument("--records-only", action="store_true",
                       help="read archived results and replay the scheduler without compiling")
    parser.add_argument("--bin", type=Path, help="shader SDK binary directory")
    options = parser.parse_args()
    if options.bin and not options.shaders:
        parser.error("--bin requires --shaders")
    if options.records_only:
        verify_records()
        return
    for check in CHECKS:
        print(f"\n{check.parent.name}", flush=True)
        run(sys.executable, "-B", check)
    print("\npolygon-edge", flush=True)
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / ("edge_search.exe" if os.name == "nt" else "edge_search")
        run("rustc", "--edition", "2021", "-O", EDGE / "edge_search.rs", "-o", binary)
        run(binary)
    if options.shaders:
        print("\ncompiled shader checks", flush=True)
        extra = ["--bin", options.bin] if options.bin else []
        run(sys.executable, "-B", EDGE / "check_shader.py", *extra)
    else:
        print("\nOptional shader checks skipped. Use --shaders to include them.")
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
