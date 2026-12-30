"""Compile the CPU and Vulkan controls used in the irregular fallback study."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def compile_study(tmp, sdk):
    def build(*cmd):
        subprocess.run(cmd, cwd=tmp, check=True)

    def shader(path, entry, name, *flags):
        filename = name+".spv"
        build(sdk/"Bin/slangc.exe", path, "-entry", entry, "-target", "spirv", "-profile", "sm_6_6",
              "-O3", *flags, "-o", filename)
        build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", filename)

    for entry in ("full", "fullPlane", "buildPlane", "widePlane"):
        shader(ROOT.parent/"shadow-packets/packets.slang", entry, entry)
    shader(ROOT.parent/"shadow-reuse/prepare.slang", "packBuild", "packBuild")
    for name, path in (("wide", 0), ("branch", 1), ("hybrid", 8), ("inspect", 9)):
        shader(ROOT.parent/"gpu-fallback/lanes.slang", "mainPass", name,
               f"-DPATH={path}", "-DGROUP=128", "-DLANES=1")
    for name in ("convert8", "build8"):
        shader(ROOT/"build.slang", "construct", name, f"-DCONVERT={int(name=='convert8')}")
    build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/std:c++17", "/nologo", f"/I{sdk/'Include'}",
          ROOT/"sequences.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")
