"""Build the same panel formula at full and adaptive shading rates."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
AXIS = ROOT.parent/"directional-reuse"
ALGEBRA = ROOT.parents[1]/"approximation"/"panel-algebra"
# Entry, axis mode, unroll the field, replace the field and fallback arithmetic.
SPECS = {
    "directUnroll": ("direct", 0, 1, 0),
    "tight": ("share", 0, 0, 0),
    "local": ("lines", 2, 0, 0),
    "directFast": ("search", 0, 1, 0),
    "cornerLoop": ("share", 0, 0, 1),
    "cornerUnroll": ("share", 0, 1, 1),
    "rows": ("lines", 0, 0, 1),
    "cols": ("lines", 1, 0, 1),
    "axisLoop": ("lines", 2, 0, 1),
    "axisUnroll": ("lines", 2, 1, 1),
}


def prepare(tmp, sdk):
    def run(*cmd):
        subprocess.run(cmd, cwd=tmp, check=True)

    for name, (entry, mode, unroll, fast) in SPECS.items():
        spv = name+"8.spv"
        source = ALGEBRA/"algebra.slang" if entry == "search" else AXIS/"direction.slang"
        flags = ["-DFACTORED=1"] if fast else []
        run(sdk/"Bin/slangc.exe", source, "-entry", entry, "-target", "spirv",
            "-profile", "sm_6_6", "-O3", "-DLIGHTS=8", "-DAUDIT=0", "-DTIGHT=1",
            "-DFORM=2", "-DPROJECT=1", "-DFIT=2", f"-DMODE={mode}", f"-DEXPAND={unroll}",
            *flags, "-o", spv)
        run(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", spv)
    run("cl.exe", "/O2", "/openmp", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
        "/DFACTORED_RUN=1", f"/I{sdk/'Include'}", AXIS/"lines.cpp",
        "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")
