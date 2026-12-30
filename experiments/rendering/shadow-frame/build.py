"""Build the common producer, summary kernels and complete screen paths."""
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
TRAIN = ("court", "near", "grating")
HELD = ("turn", "zoom", "mesh", "lift", "drums")
# Depth order (linear, blocked, fused), bounds (none, four reads, expanded),
# filter (native, gather, paired, coded corners, interior), tiled screen.
PLAN = {
    "native": (0, 0, 0, 1),
    "gather": (0, 0, 2, 1),
    "pairs": (0, 0, 3, 1),
    "coded": (0, 0, 7, 1),
    "row": (0, 0, 8, 0),
    "tile": (0, 0, 8, 1),
    "block": (1, 0, 8, 1),
    "post": (0, 1, 8, 1),
    "wide": (0, 2, 8, 1),
    "fused": (2, 1, 8, 1),
    "expanded": (2, 2, 8, 1),
    "line": (2, 2, 8, 0),
}


def compile_study(tmp, sdk):
    def run(*args):
        subprocess.run(args, cwd=tmp, check=True)

    def compile_one(name, entry, producer=0, proof=0, path=8, tiled=1, diagnostic=0):
        file = name+".spv"
        run(sdk/"Bin/slangc.exe", HERE/"frame.slang", "-entry", entry, "-target", "spirv",
            "-profile", "sm_6_6", "-O3", "-DK=7", f"-DPRODUCER={producer}", f"-DPROOF={proof}",
            f"-DPATH={path}", f"-DTILED={tiled}", f"-DDIAGNOSTIC={diagnostic}", "-o", file)
        run(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", file)

    for i in range(3):
        compile_one("raster"+str(i), "raster", i)
    for name in ("build", "widen"):
        compile_one(name, name)
    with (tmp/"plan.txt").open("w", encoding="ascii") as f:
        for name, config in PLAN.items():
            print(name, *config[:2], file=f)
            for diag in (0, 1):
                compile_one(("audit_" if diag else "")+name, "screen", *config, diag)
    run("cl.exe", "/nologo", "/O2", "/arch:AVX2", "/EHsc", "/std:c++17", "/openmp",
        f"/I{sdk/'Include'}", HERE/"frame.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")
