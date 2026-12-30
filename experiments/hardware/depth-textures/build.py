"""Compile and validate the exact, approximate and diagnostic paths."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
WIDTHS = (1, 3, 7)
LENGTHS = (1, 4, 8)
SCENES = ("open", "shuffle", "contact", "steps", "rough", "seam", "repeat")
PATHS = {"native": 0, "load": 1, "gather": 2, "pairs": 3, "snap": 4, "quick": 5, "coded": 6, "corners": 7}


def paths(k):
    for name, path in PATHS.items():
        if k == 1 and path > 2 or k == 3 and path in (4, 7):
            continue
        yield name, path, 0
        if path not in (1, 5):
            yield name+"Test", path, 1
            yield name+"Wide", path, 2


def compile_study(tmp, sdk, shader_only=False):
    def build(*cmd):
        subprocess.run(cmd, cwd=tmp, check=True)

    def shader(name, entry, k, path=0, proof=0):
        filename = name+".spv"
        build(sdk/"Bin/slangc.exe", ROOT/"filter.slang", "-entry", entry,
              "-target", "spirv", "-profile", "sm_6_6", "-O3", f"-DK={k}",
              f"-DPATH={path}", f"-DPROOF={proof}", "-o", filename)
        build(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", filename)

    for entry in ("build", "extend"):
        shader(entry, entry, 1)
    with (tmp/"methods.txt").open("w", encoding="ascii") as methods:
        for k in WIDTHS:
            for name, path, proof in paths(k):
                shader(name+str(k), "filterDepth", k, path, proof)
                print(k, name, proof, file=methods)
            for proof in (3, 4):
                shader("decision"+str(proof)+"_"+str(k), "filterDepth", k, 0, proof)
    if not shader_only:
        build("cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/std:c++17", "/nologo", f"/I{sdk/'Include'}",
              ROOT/"depth.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")
