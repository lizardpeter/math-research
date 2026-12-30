"""Build the routing, probe, counted and uncounted shading pipelines."""
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
AXIS = HERE.parents[1] / "rendering" / "directional-reuse"
ALGEBRA = HERE.parents[1] / "approximation" / "panel-algebra"


def compile_study(tmp, sdk):
    def build(*cmd):
        subprocess.run(cmd, cwd=tmp, check=True)

    for name, entry in (("direct", "search"), ("corners", "share"), ("meter", "share"),
                        ("probe2", "probe"), ("pick2", "pick"), ("route", "route")):
        source = HERE / "feedback.slang"
        flags = ["-DFACTORED=1", "-DCORNER_ONLY=1"]
        if entry == "search":
            source = ALGEBRA / "algebra.slang"
            flags = []
        elif name == "corners":
            source = AXIS / "direction.slang"
        elif name == "meter":
            flags.append("-DCOUNT_REJECTS=1")
        mode = 0 if entry in ("search", "share") else 2
        file = name+".spv"
        build(sdk/"Bin/slangc.exe", source, "-entry", entry, "-target", "spirv", "-profile", "sm_6_6",
              "-O3", "-DLIGHTS=8", "-DAUDIT=0", "-DTIGHT=1", "-DFORM=2", "-DPROJECT=1", "-DFIT=2",
              f"-DMODE={mode}", "-DEXPAND=1", *flags, "-o", file)
        build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", file)
    build("cl.exe", "/O2", "/openmp", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
          f"/I{sdk/'Include'}", HERE/"feedback.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")
