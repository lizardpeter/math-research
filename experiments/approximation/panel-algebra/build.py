"""Compile the full-frame shader menu with the SDK in a scratch directory."""
import csv
import hashlib
import io
from itertools import product
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parent
VARIANTS = {f"directA{f}{p}{t}{u}": (f, p, t, u)
            for f, p, t, u in product(range(3), range(2), range(4), range(2))}
CONTROLS = {"directUnroll": (0, 0, 0, 1), "directLoop": (0, 0, 0, 0)}
MENU = {**CONTROLS, **VARIANTS}


def table(columns, values):
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(values)
    return stream.getvalue()


def prepare(tmp, sdk):
    start = time.perf_counter()

    def command(*args):
        return subprocess.check_output(args, cwd=tmp, text=True)

    def module(name, knobs, audit=False):
        f, p, t, u = knobs
        binary = name+"8.spv"
        entry = "direct" if name in CONTROLS else "search"
        command(sdk/"Bin/slangc.exe", ROOT/"algebra.slang", "-profile", "sm_6_6",
                "-entry", entry, "-target", "spirv", "-O3", "-DLIGHTS=8", f"-DEXPAND={u}",
                f"-DFORM={f}", f"-DPROJECT={p}", f"-DFIT={t}", f"-DAUDIT={int(audit)}",
                "-o", binary)
        command(sdk/"Bin/spirv-val.exe", "--target-env", "vulkan1.2", binary)
        if audit:
            return
        command(sdk/"Bin/spirv-opt.exe", "--strip-debug", "--compact-ids", binary, "-o", "norm.spv")
        digest = hashlib.sha256((tmp/"norm.spv").read_bytes()).hexdigest()
        listing = command(sdk/"Bin/spirv-dis.exe", binary)
        return [name, entry, *knobs, (tmp/binary).stat().st_size,
                listing.count("OpLoopMerge"), listing.count("InverseSqrt"), listing.count("OpDot"),
                listing.count("OpFDiv"), digest]

    compiled = [module(name, knobs) for name, knobs in MENU.items()]
    seconds = time.perf_counter()-start
    for f, u in product(range(3), range(2)):
        module(f"directAudit{f}{u}", (f, 0, 0, u), audit=True)
    unique = {}
    for row in compiled:
        unique.setdefault(row[-1], row[0])
    (tmp/"manifest.txt").write_text("\n".join(unique.values())+"\n")
    command("cl.exe", "/O2", "/openmp", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
            f"/I{sdk/'Include'}", ROOT/"test.cpp", "/link", f"/LIBPATH:{sdk/'Lib'}", "vulkan-1.lib")
    return table(["shader", "entry", "form", "project", "fit", "expand", "bytes", "loops",
                  "rsqrt_sites", "dot_sites", "div_sites", "normalized_sha256"], compiled), seconds
