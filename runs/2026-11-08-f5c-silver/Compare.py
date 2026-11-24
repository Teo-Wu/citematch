"""Write ``comparison.txt`` and ``changed.tsv``: F5c against F5b.

F5b (``runs/2026-11-08-f5b-silver``) scored the decisions of RW4-M
(``runs/2026-11-08-rework4-silver``, earlier pipeline code); F5c scores
the decisions that the current code makes on the same cached answers, with
the same labels and the same scoring. ``comparison.txt`` puts the figures of
both side by side and counts the changed decisions; ``changed.tsv`` lists
every entry whose decision changed, with its outcome before and after and
the fix that explains it.

Since F5c is cache-only, the fixes after the earlier run that can change a
decision are those of retrieval. The only one is F3d: a name without a comma
that ends in a block of two or three capitals ("Wei LIU", "J. LIU") no
longer gives its first word as a surname-first reading unless that word is
surname-shaped. An entry is attributed to F3d if one of its extracted
authors has such a name; otherwise the change is reported as unexplained.
Run from the repository root with ``python3``.
"""

import json
import re
from collections import Counter
from pathlib import Path

N = Path("runs/2026-11-08-f5c-silver")
F5B = Path("runs/2026-11-08-f5b-silver")
M = Path("runs/2026-11-08-rework4-silver")
CT = "chain_exact_title+title_bm25+biblio"
# The rule of F3d (core/constants.py: INITIALS_BLOCK, SURNAME_FIRST_MIN_LETTERS).
INITIALS_BLOCK = re.compile(r"[A-Z]{2,3}")
SURNAME_FIRST_MIN_LETTERS = 4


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


def is_f3d_name(name: str) -> bool:
    """Tell whether F3d removes the surname-first reading of ``name``.

    That is a name without a comma of at least two words whose last word is
    a block of two or three capitals and whose first word is not
    surname-shaped (a capitalised word of at least four letters).
    """
    words = name.split()
    if "," in name or len(words) < 2 or not INITIALS_BLOCK.fullmatch(words[-1]):
        return False
    first = words[0]
    return not (
        len(first) >= SURNAME_FIRST_MIN_LETTERS and first.isalpha() and first.istitle()
    )


def load(record: Path, split: str, kind: str, name: str) -> dict[str, dict]:
    """Read the rows of one pipeline file kind of a record, by entry id."""
    pipeline = record / f"chain-{split}" / "pipeline"
    folder = CT if name != "extractions" else "extract"
    rows: dict[str, dict] = {}
    for path in sorted(pipeline.glob(f"{folder}/*/{kind}/{name}.jsonl")):
        for row in read_jsonl(path):
            rows[row["entry_id"]] = row
    return rows


def work(row: dict) -> str | None:
    """Return the linked work id of a decision row, or None."""
    return row["work_id"]["value"] if row["work_id"] else None


def outcome(linked: str | None, gold: str | None, members: set[str]) -> str:
    """Name the outcome of a decision: gold, version, other or none."""
    if linked is None:
        return "none"
    if linked == gold:
        return "gold"
    return "version" if linked in members else "other"


def diff_split(split: str) -> tuple[list[str], list[list[str]]]:
    """Count and list the changed decisions of one split."""
    labels = {
        r["entry_id"]: r["work_id"]["value"]
        for r in read_jsonl(F5B / f"chain-{split}" / "gold" / "labels.jsonl")
    }
    classes = {
        r["gold"]["value"]: {m["value"] for m in r["members"]}
        for r in read_jsonl(
            F5B / f"chain-{split}" / "gold" / "version_classes.jsonl"
        )
    }
    lines: list[str] = []
    rows: list[list[str]] = []
    for kind in (split, "n2"):
        old_x = load(M, split, kind, "extractions")
        new_x = load(N, split, kind, "extractions")
        same_x = sum(
            1 for k, r in new_x.items() if k in old_x and r == old_x[k]
        )
        lines.append(
            f"{kind}: extractions identical to RW4-M {same_x} of {len(new_x)}"
            f" (RW4-M {len(old_x)})"
        )
        old_d = load(M, split, kind, "decisions")
        new_d = load(N, split, kind, "decisions")
        assert set(old_d) == set(new_d)
        changed = [k for k in sorted(new_d) if work(old_d[k]) != work(new_d[k])]
        cause: Counter[str] = Counter()
        transitions: Counter[str] = Counter()
        for key in changed:
            fix = (
                "F3d"
                if any(is_f3d_name(a) for a in new_x[key].get("authors") or [])
                else "unexplained"
            )
            cause[fix] += 1
            if kind == split:
                gold = labels.get(key)
                scope = "kept" if gold is not None else "dropped_by_D1"
            else:
                gold, scope = None, "n2"
            members = classes.get(gold, set()) if gold else set()
            before = outcome(work(old_d[key]), gold, members)
            after = outcome(work(new_d[key]), gold, members)
            if scope != "dropped_by_D1":
                transitions[f"{scope} {before}->{after}"] += 1
            rows.append(
                [split, scope, key, fix, before, after,
                 work(old_d[key]) or "", work(new_d[key]) or ""]
            )
        lines.append(
            f"{kind}: decisions changed {len(changed)} of {len(new_d)}; "
            f"by fix {dict(cause)}"
        )
        for name, count in sorted(transitions.items()):
            lines.append(f"  {name}: {count}")
    return lines, rows


def main() -> None:
    """Print the comparison of both splits and write the changed entries."""
    lines: list[str] = []
    table: list[list[str]] = []
    for split in ("test", "dev"):
        old = json.loads(
            (F5B / f"chain-{split}/evaluation/strata-chain.json").read_text()
        )
        new = json.loads(
            (N / f"chain-{split}/evaluation/strata-chain.json").read_text()
        )
        lines.append(f"== {split}: F5b -> F5c")
        for kind in ("version", "strict"):
            o, f = old["overall"][f"era_overall_{kind}"], new["overall"][
                f"era_overall_{kind}"
            ]
            lines.append(
                f"headline {kind:8s} {pct(o['value'])} "
                f"[{pct(o['bootstrap'][0])}, {pct(o['bootstrap'][1])}] -> "
                f"{pct(f['value'])} [{pct(f['bootstrap'][0])}, "
                f"{pct(f['bootstrap'][1])}]"
            )
        for key in ("cell_overall_version", "cell_overall_strict",
                    "overall_version", "overall_strict"):
            lines.append(
                f"{key:24s} {pct(old['overall'][key]['value'])} -> "
                f"{pct(new['overall'][key]['value'])}"
            )
        lines.append("era bins (cell version / strict, n): F5b -> F5c")
        for name, row in new["era_bins"].items():
            o = old["era_bins"][name]
            lines.append(
                f"  {name:9s} share {row['real_share']:.3f}  "
                f"{pct(o['cell_overall_version'])} / "
                f"{pct(o['cell_overall_strict'])} (n {o['n']}) -> "
                f"{pct(row['cell_overall_version'])} / "
                f"{pct(row['cell_overall_strict'])} (n {row['n']})"
            )
        lines.append("per class (version / strict, n): F5b -> F5c")
        for name, row in sorted(new["classes"].items()):
            o = old["classes"].get(name, {})
            if "version_aware" not in row:
                continue
            lines.append(
                f"  {name:18s} {pct(o['version_aware']['value'])} / "
                f"{pct(o['strict']['value'])} (n {o['n']}) -> "
                f"{pct(row['version_aware']['value'])} / "
                f"{pct(row['strict']['value'])} (n {row['n']})"
            )
        neg_o, neg_n = old["negative"], new["negative"]
        lines.append(
            f"N2 linked {neg_o['n_linked']}/{neg_o['n']} -> "
            f"{neg_n['n_linked']}/{neg_n['n']}"
        )
        n_o, va_o, st_o = plain(F5B / f"chain-{split}/evaluation/metrics-chain.json")
        n_n, va_n, st_n = plain(N / f"chain-{split}/evaluation/metrics-chain.json")
        lines.append(
            f"plain accuracy n {n_o} -> {n_n}; version {pct(va_o)} -> "
            f"{pct(va_n)}; strict {pct(st_o)} -> {pct(st_n)}"
        )
        diff_lines, rows = diff_split(split)
        lines.extend(diff_lines)
        table.extend(rows)
        lines.append("")
    text = "\n".join(lines)
    (N / "comparison.txt").write_text(text + "\n")
    header = ["split", "scope", "entry_id", "fix", "before", "after",
              "work_before", "work_after"]
    (N / "changed.tsv").write_text(
        "\n".join("\t".join(r) for r in [header, *table]) + "\n"
    )
    print(text)


if __name__ == "__main__":
    main()
