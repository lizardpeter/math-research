"""Run the numerical studies, with optional Slang compiler checks."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent / "experiments"
EDGE = ROOT / "approximation" / "polygon-edge"
CHECKS = [
    ROOT / "rendering" / "panel-irradiance" / "field_check.py",
    ROOT / "linear-algebra" / "moving-shadow" / "rank_check.py",
    ROOT / "geometry" / "depth-bounds" / "depth_check.py",
]


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shaders", action="store_true", help="also compile the Slang study")
    parser.add_argument("--bin", type=Path, help="shader SDK binary directory")
    options = parser.parse_args()
    if options.bin and not options.shaders:
        parser.error("--bin requires --shaders")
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
