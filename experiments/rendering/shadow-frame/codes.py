"""Compare a direct D32 attachment to lossless visibility words and bounded heights."""
import subprocess
from pathlib import Path

import bench

ROOT = Path(__file__).resolve().parent
# Source, proof, filter, tiled. Source 3 draws D32. Sources 4..7 are
# storage buffers with raw, byte, horizontal or vertical-group payloads.
CODES = {
    "copy": (0, 0, 8, 1),
    "tile": (3, 0, 8, 1),
    "scan": (3, 0, 8, 0),
    "corners": (3, 0, 7, 1),
    "ranges": (3, 2, 8, 1),
    "raw": (4, 0, 0, 1),
    "byte": (5, 0, 0, 1),
    "byteRow": (5, 0, 0, 0),
    "mask": (6, 0, 0, 1),
    "maskRow": (6, 0, 0, 0),
    "vertical": (7, 0, 0, 1),
    "verticalRow": (7, 0, 0, 0)
}


def compile_codes(tmp, sdk):
    def run(*args):
        subprocess.run(args, cwd=tmp, check=True)

    def build(file, name, entry, **options):
        flags = [f"-D{k}={v}" for k, v in options.items()]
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
    for i in range(4):
        build("packed", "pack"+str(i), "pack", FORMAT=i, TILED=1, DIAGNOSTIC=0)
    with (tmp/"plan.txt").open("w", encoding="ascii") as f:
        for name, (source, proof, path, tiled) in CODES.items():
            print(name, source, proof, file=f)
            for diag in (0, 1):
                label = ("audit_" if diag else "")+name
                if source < 4:
                    original(label, "screen", 0, proof, path, tiled, diag)
                else:
                    build("packed", label, "filterCode", FORMAT=source-4, TILED=tiled, DIAGNOSTIC=diag)
    run("cl.exe", "/nologo", "/O2", "/arch:AVX2", "/EHsc", "/std:c++17", "/openmp",
        f"/I{sdk/'Include'}", ROOT/"frame.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")


def prove():
    # Exhaust the relative position and all possible heights around both
    # clipping boundaries. Larger heights also map to 40.
    limits = set()
    for u in range(16):
        for v in range(16):
            for i in range(-3, 5):
                for j in range(-3, 5):
                    t = 64+3*i+2*j-(3*u+2*v)//16
                    limits.add(t)
    bench.require(limits == set(range(45, 85)), "threshold extrema")
    for t in limits:
        for h in (*range(90), 65535):
            e = min(40, max(0, h-45))
            bench.require((h <= t) == (e <= t-45) == bool((128+t-45-e) & 128), "byte invariant")
    # Check every eight-bit word against all horizontal phases.
    for m in range(256):
        for fx in range(16):
            slow = sum((16-fx)*((m >> j) & 1)+fx*((m >> (j+1)) & 1) for j in range(7))
            fast = 16*(m & 127).bit_count()+fx*((m >> 7)-(m & 1))
            bench.require(slow == fast, "horizontal weights")


def audit(logs):
    checks, regs = original_audit(logs)
    old = {(r["path"], int(r["phase"])): r for r in bench.rows(
        (ROOT/"results"/"check.csv").read_text(encoding="utf8"))}
    for (n, t), r in checks.items():
        for k in ("partial", "visibility_sum", "wrong_center", "box_solved", "wide_solved", "changed", "ties"):
            bench.require(r[k] == int(old[n, t][k]), "reference changed")
        ok = n != "near" and (n != "lift" or t in (0, 6, 7))
        bench.require(r["certified"] == int(ok) and r["wrong_binary"] <= bench.PIXELS
                      and (not ok or r["wrong_binary"] == 0), (n, t))
    bench.require(sum(r["wrong_binary"] for r in checks.values()) > 0, "failed negative control")
    return checks, regs


original_audit = bench.audit


def configure():
    prove()
    bench.METHODS = tuple(CODES)
    bench.DIRECT = ("copy", "tile", "scan", "corners", "raw")
    bench.PROOFS = tuple(m for m in CODES if m not in bench.DIRECT)
    bench.compile_study = compile_codes
    bench.audit = audit


if __name__ == "__main__":
    configure()
    bench.main("codes", __doc__)
