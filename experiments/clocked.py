"""Compare the same shaders after a steady stream of direct work."""
import statistics
import subprocess
import sys
import time
from datetime import datetime
from functools import partial
from trials import table, pivot, main, rows, require


def acquire(study, run, tmp):
    # Local hardware only. Use the public GPU telemetry CLI in read-only mode.
    path = tmp/"monitor.csv"
    with path.open("wb") as log:
        monitor = subprocess.Popen([
            "nvidia-smi.exe", "-i", "0",
            "--query-gpu=timestamp,pstate,clocks.current.graphics,clocks.current.memory",
            "--format=csv,noheader,nounits", "--loop-ms=25"], stdout=log)
        try:
            streams = [run("run", i) for i in range(5)]
            time.sleep(.5)
        finally:
            if monitor.poll() is None:
                monitor.terminate()
            monitor.wait()
    samples = []
    for line in path.read_text(encoding="utf8").splitlines():
        fields = [s.strip() for s in line.split(",")]
        if len(fields) == 4 and fields[2].isdigit() and fields[3].isdigit():
            date, state, graphics, memory = fields
            stamp = datetime.strptime(date, "%Y/%m/%d %H:%M:%S.%f").timestamp()
            samples.append((round(stamp*1000), int(graphics), int(memory), state))
    require(samples, "clock sampling unavailable")
    # Use a single summary per scene and launch, dropping wall-clock timestamps.
    clocks = [["launch", "case", "samples", "graphics_min_mhz", "graphics_median_mhz",
               "graphics_max_mhz", "memory_min_mhz", "memory_median_mhz", "memory_max_mhz",
               "states"]]
    for launch, stream in enumerate(streams):
        for case in study.CASES:
            stamps = [int(r["ms"]) for r in rows(stream) if r["case"] == case]
            nearby = [r for r in samples if min(stamps) <= r[0] <= max(stamps)]
            require(nearby, ("no samples", case, launch))
            stats = []
            for series in (1, 2):
                values = [r[series] for r in nearby]
                stats.extend((min(values), statistics.median(values), max(values)))
            clocks.append([launch, case, len(nearby), *stats, "/".join(sorted({r[3] for r in nearby}))])
    return {"timing": pivot(streams, study.METHODS), "clocks": table(clocks)}


def validate(study, logs):
    study.audit(logs)
    if "clocks" not in logs:
        return
    seen = set()
    for r in rows(logs["clocks"]):
        s, j = r["case"], int(r["launch"])
        require(s in study.CASES and j in range(5) and (s, j) not in seen, (s, j))
        seen.add((s, j))
        require(int(r["samples"]) > 0 and r["states"], s)
        for field in ("graphics", "memory"):
            a, b, c = [float(r[f"{field}_{k}_mhz"]) for k in ("min", "median", "max")]
            require(0 < a <= b <= c, (s, field))
    require(len(seen) == len(study.CASES)*5, "sampling grid")


def run(study):
    if not any(x == "--read" or x.startswith("--read=") for x in sys.argv):
        sys.argv += ["--read", str(study.ROOT/"steady")]
    main(study.ROOT, __doc__, partial(validate, study), study.CASES, study.METHODS, 5, 5,
         study.SHADERS, ["/DCONTROLLED"], acquire=partial(acquire, study), extra=("clocks",))
