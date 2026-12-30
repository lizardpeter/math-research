"""Regenerate the cross-study comparison sheet from the checked-in raw samples."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments"))
from trials import rows, summary

REPORT = ROOT/"reports"/"engine-comparisons.md"
SELECTED = [
    (54, "hardware/predicted-layout",
     ["scatter8 four lag", "flip8 four lag", "mixed8 eight current"]),
    (55, "hardware/receiver-arrivals",
     ["aligned four share", "shuffled four place", "unrelated four place"]),
    (56, "engine/character-simd",
     ["tree one pack", "repeat one pack", "dense pack resident"]),
    (57, "engine/ray-order",
     ["scramble avx origin", "coherent avx origin", "pinhole avx direction"]),
    (58, "engine/entity-migration",
     ["normal list packed", "normal list convert", "churn list packed"]),
    (59, "engine/mesh-visibility",
     ["partial resident culled", "holes resident culled", "open resident culled"]),
    (60, "engine/cluster-fields",
     ["standard records hot", "standard records avxCols", "standard avx avxCols"]),
    (61, "hardware/curve-search",
     ["fresh direct v10", "fresh hand v10", "single hand v10"]),
    (62, "engine/transpose-choice",
     ["1024 strip b32", "1024p strip b32", "2048 strip choose"]),
    (63, "engine/bounded-prediction",
     ["slow full tangent", "group full tangent", "spread full tangent"]),
    (64, "hardware/blur-fusion",
     ["r1 two shared", "r4 two shared", "r4 three two"]),
    (65, "hardware/heterogeneous-split",
     ["grid gpu p16", "shuffle gpu p16", "shuffle gpu p2", "short gpu cpu"]),
    (66, "engine/motion-guard",
     ["spread full allConfirm", "flip full allConfirm", "slow full allConfirm", "group full allConfirm", "foil balanced allConfirm"]),
]


def build():
    lines = [
        "# Paired comparisons for engine experiments 54–66",
        "",
        "[Findings and limits](engine-experiments.md) · [Rebuild this table](comparisons.py)",
        "",
        "These are selected comparisons, including losing cases. Follow each study number "
        "for the full method grid, timing boundary, data and numerical checks. "
        "The first method is the baseline. Positive savings mean less time. "
        "Times are in microseconds. Compare within each row.",
        "",
        "The center is the median of five launch medians. Each launch has five measured rounds. "
        "The p95 is the 24th of all 25 observations sorted from low to high. Wins count launches "
        "where the candidate median was lower. The p95 here is for the timed interval, "
        "including the entire stream in 55. Its individual packet latencies have a separate report.",
        "",
        "| Study | Case | Baseline → candidate | Median µs | Saved | p95 µs | Wins |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    trials = variants = 0
    for study, directory, comparisons in SELECTED:
        path = ROOT/"experiments"/directory/"results"/"timing.csv"
        raw = path.read_text(encoding="utf8")
        cases = sorted({row["case"] for row in rows(raw)})
        methods = list(next(rows(raw)))
        methods = [m for m in methods if m not in ("launch", "round", "case")]
        result = summary(raw, cases, methods, 5, 5)
        variants += len(result)
        trials += 25*len(result)
        for pair in comparisons:
            case, baseline, candidate = pair.split()
            a, pa, xa = result[case, baseline]
            b, pb, xb = result[case, candidate]
            wins = sum(y < x for x, y in zip(xa, xb))
            lines.append(f"| [{study}](../experiments/{directory}/) | {case} | {baseline} → {candidate} "
                         f"| {a:.3f} → {b:.3f} | {100*(1-b/a):+.2f}% "
                         f"| {pa:.3f} → {pb:.3f} | {wins}/5 |")
    lines.extend(["", f"The complete timing files contain {trials:,} measured intervals "
                  f"across {variants:,} case and method combinations. This excludes warmups "
                  "and correctness passes. The 25 repeats per combination share hardware "
                  "and inputs and should not be treated as independent scenes.", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="refresh the checked-in Markdown")
    args = parser.parse_args()
    text = build()
    if args.write:
        REPORT.write_text(text, encoding="utf8", newline="\n")
    elif REPORT.read_text(encoding="utf8") != text:
        raise ValueError("Comparison table has changed. Check the archive before regenerating.")
    else:
        print("Verified the engine comparison sheet.")
