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
    ("67", "hardware/temporal-field",
     ["slow direct packed", "thin direct packed", "group direct packed", "spread direct packed"]),
    ("67 sustained", "hardware/temporal-field",
     ["slow direct packed", "slow tangent packed", "thin direct packed", "fast direct packed",
      "group direct packed", "spread direct packed"], "steady"),
    ("67 lanes", "hardware/temporal-field/lanes",
     ["four direct assist", "random direct assist"]),
    ("67 lanes sustained", "hardware/temporal-field/lanes",
     ["smooth8 direct packed", "smooth16 direct packed", "four direct packed",
      "four direct assist", "eight direct assist", "nine direct assist",
      "random direct assist", "repeat direct assist"], "steady"),
    ("68", "hardware/relative-lights",
     ["ride direct local", "pulse direct parts", "spin direct quarter"]),
    ("68 sustained", "hardware/relative-lights",
     ["ride direct local", "reverse direct local", "drift direct predict", "one direct parts",
      "pulse direct parts", "split direct parts", "spin direct quarter", "coupled direct hybrid",
      "chaos direct hybrid"], "steady"),
    ("68 prefix sustained", "hardware/relative-lights/prefix",
     ["first direct head48", "middle direct head32", "last direct head48",
      "last parts head48", "last direct adaptive", "first direct adaptive"]),
]


def build():
    lines = [
        "# Paired comparisons for engine experiments 54–68",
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
        "In 67 and 68, rows marked sustained use 12 direct sequences in a separate "
        "submission before timing each sequence. All other rows use their original protocol. "
        "Lanes and prefix are follow-up experiments with their own matched baselines.",
        "",
        "| Study | Case | Baseline → candidate | Median µs | Saved | p95 µs | Wins |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    trials = variants = 0
    for study, directory, comparisons, *archive in SELECTED:
        path = ROOT/"experiments"/directory/(archive[0] if archive else "results")/"timing.csv"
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
                  f"across {variants:,} combinations of study, protocol, case and method. This excludes warmups "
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
