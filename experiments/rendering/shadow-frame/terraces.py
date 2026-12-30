"""Compare exact threshold ranks with 16-bit heights and D32 on terraces."""
import subprocess
from pathlib import Path

import bench

ROOT = Path(__file__).resolve().parent
# Direct, depth attachment, packed integer heights, or threshold ranks.
CODES = {
    "copy": (0, 0, 8, 1),
    "tile": (3, 0, 8, 1),
    "scan": (3, 0, 8, 0),
    "corners": (3, 0, 7, 1),
    "ranges": (3, 2, 8, 1),
    "raw": (4, 0, 0, 1),
    "rank": (5, 0, 0, 1),
    "rankRow": (5, 0, 0, 0),
    "split": (6, 0, 0, 1),
    "splitRow": (6, 0, 0, 0),
    "height": (7, 0, 0, 1),
    "heightRow": (7, 0, 0, 0)
}


def compile_terraces(tmp, sdk, methods=CODES, borders=False):
    def run(*args):
        subprocess.run(args, cwd=tmp, check=True)

    def build(file, name, entry, **options):
        flags = ["-DTERRACES=1"] + [f"-D{k}={v}" for k, v in options.items()]
        binary = name+".spv"
        run(sdk/"Bin/slangc.exe", ROOT/(file+".slang"), "-entry", entry, "-target", "spirv",
            "-profile", "sm_6_6", "-O3", *flags, "-o", binary)
        run(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", binary)

    def original(name, entry, source=0, proof=0, path=8, tiled=1, diag=0):
        build("frame", name, entry, K=7, PRODUCER=source, PROOF=proof, PATH=path,
              TILED=tiled, DIAGNOSTIC=diag)

    for i in range(3):
        original("raster"+str(i), "raster", i)
    for entry in ("build", "widen"):
        original(entry, entry)
    for entry in ("vertex", "caster", "inspect"):
        build("attachment", entry, entry)
    def packer(index):
        return "borders" if borders and index >= 2 else "ranked"

    for i in range(4):
        build(packer(i), "pack"+str(i), "pack", FORMAT=i, TILED=1, DIAGNOSTIC=0)
    with (tmp/"plan.txt").open("w", encoding="ascii") as f:
        for name, (source, proof, path, tiled) in methods.items():
            print(name, source, proof, file=f)
            for diag in (0, 1):
                label = ("audit_" if diag else "")+name
                if source < 4:
                    original(label, "screen", 0, proof, path, tiled, diag)
                else:
                    build(packer(source-4), label, "filterCode", FORMAT=source-4, TILED=tiled, DIAGNOSTIC=diag)
    run("cl.exe", "/nologo", "/O2", "/arch:AVX2", "/EHsc", "/std:c++17", "/openmp", "/DTERRACES=1",
        *(["/DBORDERS=1"] if borders else []), f"/I{sdk/'Include'}", ROOT/"frame.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")


LEVELS = ((0, 256, 512), (0, 20, 40), tuple(range(0, 1536, 256)), tuple(range(0, 120, 20)),
          (0, 256, 512), tuple(range(0, 1536, 256)), tuple(range(0, 240, 40)), (0, 12, 60, 85, 500, 2000))


def thresholds(levels):
    return sorted({level+i for level in levels for i in range(45, 85)})


def prove():
    from bisect import bisect_left
    for levels in LEVELS:
        values = thresholds(levels)
        bench.require(len(values) <= 255, "code budget")
        for t in values:
            rank = bisect_left(values, t)
            for h in (0, t-1, t, t+1, 65535):
                bench.require((bisect_left(values, h) <= rank) == (h <= t), "rank")
    bench.require(len(thresholds(range(0, 7*256, 256))) > 255, "capacity negative control")
    # Position the same comparison beside three distinct adversarial byte pairs.
    for a in range(256):
        for b in range(256):
            t, h = (a << 8) | 0x8000007f, (b << 8) | 0x7fff0080
            high = 0x80808080
            low = ((t | high)-(h & ~high)) & high
            differ = (t ^ h) & high
            answer = (t & differ) | (low & ~differ)
            bench.require(answer == 0x80000000 + ((a >= b) << 15), "parallel byte compare")


original_audit = bench.audit


def audit(logs):
    checks, regs = original_audit(logs)
    for (name, t), r in checks.items():
        levels = LEVELS[bench.PATHS.index(name)]
        count = len(thresholds(levels))
        bench.require(r["thresholds"] == count and 0 <= r["wrong_seven"] <= bench.PIXELS
                      and (count > 127 or not r["wrong_seven"]), (name, t))
    bench.require(sum(r["wrong_seven"] for r in checks.values()) > 0, "no overflow control")
    return checks, regs


def configure():
    prove()
    bench.METHODS = tuple(CODES)
    bench.DIRECT = ("copy", "tile", "scan", "corners", "raw", "height", "heightRow")
    bench.PROOFS = tuple(m for m in CODES if m not in bench.DIRECT)
    bench.compile_study = compile_terraces
    bench.audit = audit


if __name__ == "__main__":
    configure()
    bench.main("terraces", __doc__)
