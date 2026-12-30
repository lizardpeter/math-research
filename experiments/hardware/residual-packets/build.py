"""Compile fixed exact integer filters and a diagnostic with subgroup votes."""
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
# Number of bits per depth, depths per run, tiles per block,
# padding per strip in 16-byte units, descriptor shift in bytes.
LAYOUTS = {
    "u32": (32, 8, 32, 0, 0),
    "u16": (16, 16, 32, 0, 0),
    "linear": (16, 16, 1, 0, 0),
    "block8": (16, 16, 8, 0, 0),
    "block128": (16, 16, 128, 0, 0),
    "row": (16, 8, 32, 0, 0),
    "shift16": (16, 16, 32, 0, 16),
    "shift32": (16, 16, 32, 0, 32),
    "pad16": (16, 16, 32, 1, 0),
    "pad32": (16, 16, 32, 2, 0),
    "r8": (8, 32, 32, 0, 0),
    "r4": (4, 64, 32, 0, 0)
}
# Layout, proof, traversal. All start at the same receiver array.
PLAN = {k: (k, 1, 0) for k in LAYOUTS}
PLAN.update(direct32=("u32", 0, 0), direct16=("u16", 0, 0), directRow=("row", 0, 0),
            reverse=("u16", 1, 1), evenOdd=("u16", 1, 2))


def build(tmp, sdk):
    def run(*args):
        subprocess.run(args, cwd=tmp, check=True)

    with (tmp/"plan.txt").open("w", encoding="ascii") as output:
        print(len(LAYOUTS), file=output)
        for layout in LAYOUTS.values():
            print(*layout, file=output)
        for method, (name, proof, order) in {**PLAN, "audit": ("u32", 1, 0)}.items():
            if method != "audit":
                print(method, list(LAYOUTS).index(name), file=output)
            bits, chunk, block, pad, _ = LAYOUTS[name]
            flags = ["-DAUDIT=1"] if method == "audit" else []
            binary = method+".spv"
            run(sdk/"Bin/slangc.exe", HERE/"filter.slang", "-entry", "filter", "-target", "spirv",
                "-profile", "sm_6_6", "-O3", f"-DBITS={bits}", f"-DCHUNK={chunk}", f"-DBLOCK={block}",
                f"-DPAD={pad}", f"-DPROOF={proof}", f"-DORDER={order}", *flags, "-o", binary)
            run(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", binary)
    if len({(tmp/(k+".spv")).read_bytes() for k in ("u16", "shift16", "shift32")}) != 1:
        raise ValueError("offset controls must be byte-identical")
    run("cl.exe", "/nologo", "/O2", "/arch:AVX2", "/std:c++17", "/EHsc",
        f"/I{sdk/'Include'}", HERE/"pack.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")
