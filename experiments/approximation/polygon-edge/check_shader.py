"""Compile isolated Slang entry points and inspect their intermediate code."""
from pathlib import Path
import argparse
import re
import struct
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, help="Vulkan SDK binary directory, otherwise use PATH")
    opts = parser.parse_args()
    source = Path(__file__).with_name("panel_edge.slang")
    snippet = source.read_text(encoding="utf-8").split("float bounded_factor(float x)")[1].split("}")[0]
    coefficients = re.findall(r"(0\.\d+)f", snippet)[::-1]
    bits = [struct.pack(">f", float(v)).hex() for v in coefficients]
    if bits != ["3e22f983", "3d594f07", "3cad1d69", "3c2704fc"]:
        raise SystemExit(f"Slang coefficient mismatch {bits}")

    def run(program, *args):
        tool = opts.bin / program if opts.bin else program
        p = subprocess.run([str(tool), *map(str, args)], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(p.stderr or p.stdout or f"{program} failed")
        return p.stdout + p.stderr

    print("Slang", run("slangc", "-version").strip())
    print("Entry         SPIR-V div/rsqrt/fma    DXIL div/rsqrt/fmad")
    with tempfile.TemporaryDirectory() as directory:
        for name in ("reference", "positive", "candidate", "guarded"):
            prefix = Path(directory) / name
            spv, dxil = prefix.with_suffix(".spv"), prefix.with_suffix(".dxil")
            flags = [source, "-entry", name, "-profile", "sm_6_6", "-O3"]
            run("slangc", *flags, "-target", "spirv", "-o", spv)
            run("spirv-val", "--target-env", "vulkan1.3", spv)
            run("slangc", *flags, "-target", "dxil", "-o", dxil)
            s = run("spirv-dis", spv)
            d = run("dxc", "-dumpbin", dxil)
            sc = [s.count(t) for t in ("OpFDiv", "InverseSqrt", " Fma ")]
            dc = [d.count(t) for t in (" fdiv ", " Rsqrt(", " FMad(")]
            print(f"{name:<14}{str(sc):<24}{dc}")
            if name == "candidate":
                if not re.search(r"OpDot\b", s) or "dx.op.dot3" not in d:
                    raise SystemExit("No dot product found. Inspect the current disassembler format.")
                if sc != [0, 0, 3] or dc != [0, 0, 3]:
                    raise SystemExit("The candidate IR differs from the recorded pattern. Inspect the output.")
    print("All four SPIR-V modules validated. DXIL binaries compiled and disassembled.")
    print("Static occurrences only. These counts say nothing about final ISA or elapsed time.")


if __name__ == "__main__":
    main()
