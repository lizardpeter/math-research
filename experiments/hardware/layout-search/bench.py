"""Search a prepacked integer filter on Vulkan. Default mode reads recorded results."""
import argparse
import csv
import hashlib
import io
from itertools import product
from math import ceil, isfinite
import os
from pathlib import Path
import re
from statistics import mean, median
import subprocess
import tempfile
from time import perf_counter

HERE = Path(__file__).resolve().parent
PACKETS = HERE.parent / "shadow-packets"
TRAIN = "grouped scattered rough".split()
HELD = "thin random cluster dense denseBlocks all small smallDense".split()
BASES = {"plane": 1, "fullPlane": 1, "widePlane": 4, "full": 1, "wide": 4}
DIMS = ["width", "load", "rows", "acc", "group", "proof"]
LAUNCHES = range(1, 6)
ROUNDS = range(7)


def variants():
    for w, load, rows, acc in product((1, 2, 4, 8), (1, 2, 4), (1, 2, 8), (1, 4)):
        if load > w:
            continue
        groups = (64, 128, 256) if load == min(4, w) and rows != 2 and acc == 4 else (128,)
        for group in groups:
            yield f"w{w}l{load}r{rows}a{acc}g{group}", (w, load, rows, acc, group, 1)
    for w in (1, 2, 4, 8):
        yield f"direct{w}", (w, min(w, 4), 1, 4, 128, 0)


GENERATED = dict(variants())
SEARCH = [name for name, spec in GENERATED.items() if spec[-1]]
DIRECT = ["wide", "full", *(m for m, spec in GENERATED.items() if not spec[-1])]
METHODS = [*BASES, *GENERATED]


def table(keys, rows):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(keys)
    w.writerows(rows)
    return out.getvalue()


def compile_all(tmp, sdk, alignment=False):
    def build(*args, text=False):
        return subprocess.check_output(args, cwd=tmp, text=text)

    def compile_shader(name):
        flags = []
        if name in GENERATED:
            flags = [f"-D{k.upper()}={v}" for k, v in zip(DIMS, GENERATED[name])]
            src, entry = HERE / "search.slang", "candidate"
        else:
            src, entry = PACKETS / "packets.slang", name
        fn = name + ".spv"
        build(sdk / "Bin/slangc.exe", src, "-entry", entry, "-target", "spirv",
              "-profile", "sm_6_6", "-O3", *flags, "-o", fn)
        build(sdk / "Bin/spirv-val.exe", "--target-env", "vulkan1.2", fn)
        # Normalize only for duplicate detection, never for execution.
        build(sdk / "Bin/spirv-opt.exe", "--strip-debug", "--compact-ids", fn, "-o", "norm.spv")
        h = hashlib.sha256((tmp / "norm.spv").read_bytes()).hexdigest()
        text = build(sdk / "Bin/spirv-dis.exe", fn, text=True)
        current = GENERATED.get(name, [""] * len(DIMS))
        return [name, *current, (tmp / fn).stat().st_size, text.count("OpLoopMerge"),
                len(re.findall(r"OpLoad %v2int ", text)), len(re.findall(r"OpLoad %v4int ", text)), h]

    entries = ["w4l4r2a1g128", "w8l4r2a1g128"] if alignment else ["census", *METHODS]
    log = [compile_shader(name) for name in entries]
    plan = []
    for m in METHODS:
        w, wg = (BASES[m], 128) if m in BASES else (GENERATED[m][0], GENERATED[m][4])
        plan.append(f"{m} {w.bit_length()-1} {wg}\n")
    (tmp / "plan.txt").write_text("".join(plan))
    subprocess.run(["cl.exe", "/O2", "/arch:AVX2", "/EHsc", "/nologo", "/std:c++17",
                    f"/I{sdk / 'Include'}", HERE / "tune.cpp", "/link",
                    f"/LIBPATH:{sdk / 'Lib'}", "vulkan-1.lib"], cwd=tmp, check=True)
    return table(["shader", *DIMS, "bytes", "loops", "int2_loads", "int4_loads", "normalized_sha256"], log)


def measure(tmp, mode):
    samples = []
    for i in LAUNCHES:
        print(f"{mode} launch {i}", flush=True)
        log = subprocess.check_output([tmp / "tune.exe", mode, str(len(ROUNDS)), str(8950+i)],
                                      cwd=tmp, text=True)
        data = {}
        for r in csv.DictReader(io.StringIO(log)):
            scene, j, m = r["scene"], int(r["round"]), r["shader"]
            cell = data.setdefault((scene, j), {})
            if m not in METHODS or m in cell:
                raise ValueError("unexpected shader or duplicate timing")
            cell[m] = round(1000*float(r["us"]))
        for (s, j), cell in sorted(data.items()):
            samples.append([s, i, j, *(cell[m] for m in METHODS)])
    return table(["scene", "launch", "round", *METHODS], samples)


def read_times(data, scenes):
    rows = {}
    for r in csv.DictReader(io.StringIO(data)):
        key = r["scene"], int(r["launch"]), int(r["round"])
        if key in rows or list(r)[3:] != METHODS:
            raise ValueError("duplicate timing or changed shader plan")
        rows[key] = {m: int(r[m])/1000 for m in METHODS}
        if not all(v > 0 and isfinite(v) for v in rows[key].values()):
            raise ValueError("invalid timing")
    if set(rows) != set(product(scenes, LAUNCHES, ROUNDS)):
        raise ValueError("missing timing cells")
    return rows


def distribution(data, s, m):
    groups = [[data[s, i, j][m] for j in ROUNDS] for i in LAUNCHES]
    return list(map(median, groups)), sorted(v for group in groups for v in group)


def times(data, scenes):
    return {s: {m: median(distribution(data, s, m)[0]) for m in METHODS} for s in scenes}


def choose(training):
    # All three training scenes get equal time weight. Only the generated proof
    # shaders compete here. Handwritten and direct alternatives are separate.
    def avg(m):
        return mean(training[s][m] for s in TRAIN)
    return min(SEARCH, key=avg)


def acquire(args, tmp):
    logs = {}
    durations = []

    def stage(label, fn):
        start = perf_counter()
        value = fn()
        durations.append((label, round(perf_counter()-start, 4)))
        return value

    logs["code"] = stage("build", lambda: compile_all(tmp, args.sdk.resolve()))
    for task in ("check", "stats"):
        logs[task] = stage(task, lambda: subprocess.check_output([tmp / "tune.exe", task],
                                                               cwd=tmp, text=True))
    if args.check_only:
        print(logs["check"])
        return
    logs["train"] = stage("training", lambda: measure(tmp, "train"))
    selected = stage("select", lambda: choose(times(read_times(logs["train"], TRAIN), TRAIN)))
    print("Frozen shader before evaluating held-out cases", selected, flush=True)
    logs["held"] = stage("evaluation", lambda: measure(tmp, "held"))
    logs["search"] = table(["shader", "stage", "wall_seconds"],
                           [[selected, stage_name, dt] for stage_name, dt in durations])
    return logs



def read_metrics(logs):
    def rows(name):
        return list(csv.DictReader(io.StringIO(logs[name])))
    compiled = rows("code")
    if [v["shader"] for v in compiled] != ["census", *METHODS]:
        raise ValueError("incorrect shader list")
    for r in compiled:
        m = r["shader"]
        if m in GENERATED and tuple(int(r[k]) for k in DIMS) != GENERATED[m]:
            raise ValueError("changed search plan")
    audit = rows("check")
    if [r["scene"] for r in audit] != TRAIN + HELD:
        raise ValueError("missing subgroup report")
    for r, n in zip(audit, (4, 4, 32, 1, 4, 4, 16, 16, 32, 4, 16)):
        if int(r["unresolved"]) != 4096*n or sum(int(r[k+"_lanes"]) for k in ("empty", "full", "mixed")) != 131072:
            raise ValueError("bad subgroup counts")
    counters = {(r["pipeline"], r["statistic"]): r["value"]
                for r in rows("stats") if r["executable"] == "0"}
    unique = len({r["normalized_sha256"] for r in compiled})
    print(f"{len(compiled)} modules, {unique} unique normalized SPIR-V hashes")
    print("Wall seconds", {r["stage"]: r["wall_seconds"] for r in rows("search")})
    return counters


def report(logs, detail):
    counters = read_metrics(logs)
    data = {**read_times(logs["train"], TRAIN), **read_times(logs["held"], HELD)}
    all_times = times(data, TRAIN + HELD)
    pick = choose(all_times)
    if {r["shader"] for r in csv.DictReader(io.StringIO(logs["search"]))} != {pick}:
        raise ValueError("training result changed")
    print(f"Training chose {pick} out of {len(SEARCH)} proof variants")
    print("us, scene, plane widePlane selected fastest-direct best-proof best-name selected-wins-vs-widePlane")
    for s in TRAIN + HELD:
        t = all_times[s]
        best = min(SEARCH, key=t.get)
        d = min(DIRECT, key=t.get)
        paired = zip(distribution(data, s, pick)[0], distribution(data, s, "widePlane")[0])
        print(f"{s:12}", *(f"{t[m]:8.3f}" for m in ("plane", "widePlane", pick, d, best)),
              best, sum(a < b for a, b in paired), "direct", d)
    for scenes in (TRAIN, HELD):
        def avg(m):
            return mean(all_times[s][m] for s in scenes)
        name = min(SEARCH, key=avg)
        print("Equal-weight mean", scenes[0], "through", scenes[-1], "us",
              {m: round(avg(m), 3) for m in (pick, "widePlane", "wide", name)})
    if detail:
        print("shader registers binary-bytes, then for each scene median [launch range] p95 in us")
        for m in METHODS:
            line = [m, counters.get((m, "Register Count"), "-"), counters.get((m, "Binary Size"), "-")]
            for s in TRAIN + HELD:
                x, y = distribution(data, s, m)
                line.append(f"{s} {median(x):.3f} [{min(x):.3f},{max(x):.3f}] {y[ceil(.95*len(y))-1]:.3f}")
            print(*line)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    p.add_argument("--sdk", type=Path, default=os.environ.get("VULKAN_SDK"))
    p.add_argument("--save", type=Path)
    p.add_argument("--read", type=Path, default=HERE / "results")
    p.add_argument("--detail", action="store_true")
    args = p.parse_args()
    if args.save and (args.save.exists() or not args.run):
        p.error("--save requires --run and a new directory")
    if args.run or args.check_only:
        if os.name != "nt" or not args.sdk:
            p.error("use an x64 MSVC developer prompt with VULKAN_SDK")
        with tempfile.TemporaryDirectory() as tmp:
            logs = acquire(args, Path(tmp))
        if args.check_only:
            return
    else:
        logs = {name: (args.read/(name+".csv")).read_text(encoding="utf8")
                for name in ("train", "held", "code", "check", "stats", "search")}
    report(logs, args.detail)
    if args.save:
        args.save.mkdir(parents=True)
        for name, value in logs.items():
            (args.save/(name+".csv")).write_text(value, newline="\n", encoding="utf8")


if __name__ == "__main__":
    main()
