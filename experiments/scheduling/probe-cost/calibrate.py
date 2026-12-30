"""Reconstruct the frozen cost scores from two earlier archives, without using this test."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
RATES = HERE.parents[1] / "rendering" / "repriced-shading" / "results"
LIVE = HERE.parent / "live-choice" / "results"


def read(base, *tables):
    for file in tables:
        with (base / (file+".csv")).open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)


def calibrate():
    trials = defaultdict(list)
    for row in read(RATES, "first", "second"):
        trials[row["scene"], row["phase"], int(row["launch"])].append(row)
    coefficients = []
    for method in ("directFast", "cornerUnroll", "axisUnroll"):
        xy = []
        for row in read(RATES, "check"):
            if row["method"] == method:
                x = int(row["groups_fallback"]) / 4096
                y = median(median(float(t[method]) for t in trials[row["scene"], row["phase"], i])
                           for i in range(1, 6))
                xy.append((x, y))
        if len(xy) != 80:
            raise ValueError("incomplete fit")
        x, y = map(mean, zip(*xy))
        variance = sum((u-x)**2 for u, v in xy)
        slope = sum((u-x)*(v-y) for u, v in xy)/variance if variance else 0
        base = y-slope*x
        print(f"{method} base {base:.4f} slope {slope:.4f} us")
        # Direct is rounded to whole us. The adaptive fits keep tenths.
        coefficients.extend((10*round(base) if not variance else round(10*base), round(10*slope)))
    overhead = median((float(t["choose"])-float(t["known"]))/8
                      for t in read(LIVE, "controls", "new") if int(t["phase"]) == 8)
    print(f"earlier median live-minus-known cost per frame {overhead:.3f} us")
    coefficients.append(round(overhead)*10)
    if coefficients != [1570, 0, 1395, 299, 1509, 339, 100]:
        raise ValueError(("calibration drift", coefficients))


if __name__ == "__main__":
    calibrate()
