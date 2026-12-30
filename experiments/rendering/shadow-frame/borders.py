"""Compare per-terrace borders with a global rank and direct depth attachments."""
from itertools import product

import bench
import terraces

METHODS = {name: options for name, options in terraces.CODES.items() if options[0] <= 5}
METHODS.update(byte=(6, 0, 0, 1), byteRow=(6, 0, 0, 0),
               bit=(7, 0, 0, 1), bitRow=(7, 0, 0, 0))


def compile_borders(tmp, sdk):
    terraces.compile_terraces(tmp, sdk, METHODS, borders=True)


def heights(scene, phase):
    if scene in (0, 3, 4):
        return [0, 1536]
    if scene in (2, 5):
        return [0, 768]
    if scene == 1:
        return [0, *range(60, 68)]
    if scene == 6:
        return [0, 40+8*phase]
    return [0, 2048]


def safe(scene, phase):
    levels = terraces.LEVELS[scene]
    return all(not 45 < a+h-b <= 84 for a, h, b in product(levels, heights(scene, phase), levels))


def prove():
    # Every possible relative threshold, including both sides of an exact tie.
    for level in range(45, 85):
        for h in (-2000, 44, 45, level-1, level, level+1, 84, 85, 4048):
            code = min(40, max(0, h-45))
            bench.require((code <= level-45) == (h <= level), (h, level))
    for center in range(2048):
        tile = center//64
        for tap in range(-3, 5):
            dst = center+8*tile+4+tap
            bench.require(dst//72 == tile and dst-8*(dst//72)-4 == center+tap, center)
    for scene, phase in product(range(8), bench.PHASES):
        bench.require(safe(scene, phase) == (scene in (0, 2, 4, 5)), "separation proof")


def audit(logs):
    checks, regs = terraces.audit(logs)
    prior = (bench.ROOT/"terraces"/"check.csv").read_text(encoding="utf8")
    seen = set()
    for r in bench.rows(prior):
        name, phase = r.pop("path"), int(r.pop("phase"))
        z = checks[name, phase]
        bench.require(all(z[k] == int(v) for k, v in r.items()), (name, phase, "different inputs"))
        bench.require(z["binary"] == safe(bench.PATHS.index(name), phase)
                      and 0 <= z["wrong_level"] <= z["crossing"] <= bench.PIXELS, (name, phase))
        seen.add((name, phase))
    bench.require(seen == set(checks) and sum(v["wrong_level"] for v in checks.values()) > 0, "seams")
    return checks, regs


def configure():
    terraces.prove()
    prove()
    bench.METHODS = tuple(METHODS)
    bench.DIRECT = ("copy", "tile", "scan", "corners", "raw", "ranges", "rank", "rankRow")
    bench.PROOFS = ("byte", "byteRow", "bit", "bitRow")
    bench.compile_study = compile_borders
    bench.audit = audit


if __name__ == "__main__":
    configure()
    bench.main("borders", __doc__)
