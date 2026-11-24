"""Write the comparison table of the silver extractor comparison.

Reads ``evaluation/strata-<extractor>.json`` and ``evaluation/paired.json`` of
this record and ``strata-chain.json`` of the F5c record, and writes
``comparison.txt``. The headline is the definition of F5c: the version-aware
(and strict) accuracy standardised over the three era bins of the citing
paper (``era_overall_version`` and ``era_overall_strict`` of
``EvaluateStrata.py``), with the bootstrap interval over citing papers. The
script also lists the three era bins, the per-class accuracies, the paired
comparison (discordant pairs and exact McNemar p on the kept positives) and
the check that Gemma under the shared buckets equals F5c. Usage, from the
repository root: ``python3 runs/2026-11-08-silver-extractors-full/Compare.py``.
"""

import json
from pathlib import Path

N = Path("runs/2026-11-08-silver-extractors-full")
E = N / "evaluation"
F5C = Path("runs/2026-11-08-f5c-silver/chain-test/evaluation/strata-chain.json")
EXTRACTORS = ("gemma", "llama", "grobid")


def read_json(path: Path) -> dict:
    """Read one JSON file."""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def get_headline(strata: dict, kind: str) -> str:
    """Return one era headline as a percentage with its interval."""
    figure = strata["overall"][f"era_overall_{kind}"]
    low, high = figure["bootstrap"]
    return f"{100 * figure['value']:.2f} [{100 * low:.2f}, {100 * high:.2f}]"


def main() -> None:
    """Write comparison.txt."""
    strata = {
        x: read_json(E / f"strata-{x}.json")
        for x in EXTRACTORS
        if (E / f"strata-{x}.json").is_file()
    }
    lines = ["# Headline (era bins, as F5c): version-aware / strict, 95 % CI"]
    for x, data in strata.items():
        lines.append(
            f"{x}\tVA {get_headline(data, 'version')}"
            f"\tstrict {get_headline(data, 'strict')}"
        )
    f5c = read_json(F5C)["overall"]
    gemma = strata["gemma"]["overall"]
    same = all(
        f5c[f"era_overall_{k}"] == gemma[f"era_overall_{k}"]
        for k in ("version", "strict")
    )
    lines.append(
        f"gemma under shared buckets equals F5c (value and interval): {same}"
    )
    lines += ["", "# Era bins: n, version-aware / strict"]
    for x, data in strata.items():
        for name, row in data["era_bins"].items():
            lines.append(
                f"{x}\t{name}\tn={row['n']}"
                f"\t{100 * row['cell_overall_version']:.2f}"
                f" / {100 * row['cell_overall_strict']:.2f}"
            )
    lines += ["", "# Classes: n, version-aware / strict"]
    for x, data in strata.items():
        for name, row in sorted(data["classes"].items()):
            if "version_aware" not in row:
                continue
            lines.append(
                f"{x}\t{name}\tn={row['n']}"
                f"\t{100 * row['version_aware']['value']:.1f}"
                f" / {100 * row['strict']['value']:.1f}"
            )
    paired = read_json(E / "paired.json")
    lines += ["", "# Paired (kept positives, version-aware)"]
    for name, run in paired["runs"].items():
        lines.append(f"{name}\t{run['version_correct']}/{paired['n']}")
    for pair in paired["compare"]:
        lines.append(
            f"{pair['first']} vs {pair['second']}\tonly {pair['first']} "
            f"{pair['only_first']}, only {pair['second']} {pair['only_second']}"
            f", exact McNemar p={pair['p']:.3g}"
        )
    (N / "comparison.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
