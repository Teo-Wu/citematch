"""Write ``comparison.txt``: the F5b figures against the RW4-M silver record.

Reads the outputs of ``run.sh`` (``chain-<split>/evaluation`` and
``baseline-<split>`` of this record) and the RW4-M record
``runs/2026-11-08-rework4-silver``. Three columns per figure: RW4-M as
recorded (old labels; its headline has the two eras <=2022 and >=2023),
``baseline`` (old labels and buckets, three era bins) and F5b (D1 labels,
three era bins). The second step isolates the change of the era bins, the
third the change of the labels. It also splits the dropped entries by their
RW4-M outcome. Run from the repository root with ``python3``.
"""

import json
from pathlib import Path

N = Path("runs/2026-11-08-f5b-silver")
M = Path("runs/2026-11-08-rework4-silver")
OLD_GOLD = Path("runs/2026-11-04-silver-hpc")
CT = "chain_exact_title+title_bm25+biblio"
# The two-era headline of the RW4-M record (its comparison.txt), in percent.
RW4_TWO_ERA = {"test": (71.30, 70.93), "dev": (70.83, 70.35)}


def read_jsonl(path: Path) -> list[dict]:
    """Read every non-empty line of a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pct(value: float) -> str:
    """Format a share as a percentage with two decimals."""
    return f"{100 * value:6.2f}"


def plain(path: Path) -> tuple[int, float, float]:
    """Return n and the version-aware and strict accuracy of Evaluate.py."""
    m = json.loads(path.read_text())
    return (
        m["n"],
        m["accuracy_version_aware"]["value"],
        m["accuracy_strict"]["value"],
    )


def dropped_outcomes(split: str) -> dict[str, int]:
    """Count the RW4-M decisions of the entries that D1 dropped.

    ``gold`` means the decision names the old gold work itself, ``other``
    another work (which may still be a version of it), ``none`` no link.
    """
    old = {
        r["entry_id"]: r["work_id"]["value"]
        for r in read_jsonl(OLD_GOLD / f"chain-{split}/input/gold/labels.jsonl")
    }
    new = {
        r["entry_id"] for r in read_jsonl(N / f"chain-{split}/gold/labels.jsonl")
    }
    dropped = set(old) - new
    counts = {"gold": 0, "other": 0, "none": 0}
    for path in (M / f"chain-{split}/pipeline/{CT}").glob(f"*/{split}/decisions.jsonl"):
        for row in read_jsonl(path):
            if row["entry_id"] not in dropped:
                continue
            work = row["work_id"]["value"] if row["work_id"] else None
            key = "none" if work is None else "gold" if work == old[row["entry_id"]] else "other"
            counts[key] += 1
    assert sum(counts.values()) == len(dropped)
    return counts


def main() -> None:
    """Print the comparison of both splits."""
    lines: list[str] = []
    for split in ("test", "dev"):
        base = json.loads((N / f"baseline-{split}/strata-chain.json").read_text())
        new = json.loads(
            (N / f"chain-{split}/evaluation/strata-chain.json").read_text()
        )
        two = RW4_TWO_ERA[split]
        lines.append(f"== {split}: RW4-M (2 eras) | baseline (3 bins) | F5b")
        for kind, i in (("version", 0), ("strict", 1)):
            key = f"era_overall_{kind}"
            b, f = base["overall"][key], new["overall"][key]
            lines.append(
                f"headline {kind:8s} {two[i]:6.2f} | {pct(b['value'])} | "
                f"{pct(f['value'])} [{pct(f['bootstrap'][0])}, {pct(f['bootstrap'][1])}]"
            )
        for key in ("cell_overall_version", "cell_overall_strict",
                    "overall_version", "overall_strict"):
            b, f = base["overall"][key], new["overall"][key]
            lines.append(f"{key:24s} {pct(b['value'])} -> {pct(f['value'])}")
        lines.append("era bins (cell version / strict, n): baseline -> F5b")
        for name, row in new["era_bins"].items():
            old = base["era_bins"][name]
            lines.append(
                f"  {name:9s} share {row['real_share']:.3f}  "
                f"{pct(old['cell_overall_version'])} / "
                f"{pct(old['cell_overall_strict'])} (n {old['n']}) -> "
                f"{pct(row['cell_overall_version'])} / "
                f"{pct(row['cell_overall_strict'])} (n {row['n']})"
            )
        lines.append("per class (version / strict, n): baseline -> F5b")
        for name, row in sorted(new["classes"].items()):
            old = base["classes"].get(name, {})
            if "version_aware" not in row:
                continue
            lines.append(
                f"  {name:18s} {pct(old['version_aware']['value'])} / "
                f"{pct(old['strict']['value'])} "
                f"(n {old['n']}) -> {pct(row['version_aware']['value'])} / "
                f"{pct(row['strict']['value'])} "
                f"(n {row['n']})"
            )
        neg_b, neg_f = base["negative"], new["negative"]
        lines.append(
            f"N2 linked {neg_b['n_linked']}/{neg_b['n']} -> "
            f"{neg_f['n_linked']}/{neg_f['n']}"
        )
        n_o, va_o, st_o = plain(M / f"chain-{split}/evaluation/metrics-chain.json")
        n_n, va_n, st_n = plain(N / f"chain-{split}/evaluation/metrics-chain.json")
        lines.append(
            f"plain accuracy n {n_o} -> {n_n}; version {pct(va_o)} -> {pct(va_n)};"
            f" strict {pct(st_o)} -> {pct(st_n)}"
        )
        lines.append(f"dropped by D1, RW4-M decision: {dropped_outcomes(split)}")
        lines.append("")
    text = "\n".join(lines)
    (N / "comparison.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
