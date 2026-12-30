"""Build exact GPU producers, query paths and direct controls."""
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def build(tmp, sdk):
    def run(*args):
        subprocess.run(args, cwd=tmp, check=True)

    def compile_shader(source, name, entry, **options):
        binary = name+".spv"
        flags = [f"-D{k}={v}" for k, v in options.items()]
        run(sdk/"Bin/slangc.exe", HERE/source, "-entry", entry, "-target", "spirv",
            "-profile", "sm_6_6", "-O3", *flags, "-o", binary)
        run(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", binary)

    for name, width in (("doubleQ", 2), ("quadQ", 4)):
        compile_shader("produce.slang", name, "directGroup", LANES=width)
    for bits in (16, 8, 4):
        for fused, name in enumerate(("build", "fuse")):
            compile_shader("produce.slang", name+str(bits), "produce", FUSED=fused, BITS=bits)
        for proof in ([0, 1] if bits == 16 else [1]):
            compile_shader("../residual-packets/filter.slang", "query"+str(bits) if proof else "direct",
                           "filter", SEQUENCE=1, PROOF=proof, ORDER=0, PAD=0, BLOCK=32, BITS=bits,
                           CHUNK=256//bits)

    run("cl.exe", "/nologo", "/O2", "/arch:AVX2", "/std:c++17", "/EHsc",
        f"/I{sdk/'Include'}", HERE/"sequence.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")
