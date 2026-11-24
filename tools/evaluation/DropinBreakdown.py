"""Break the drop-in results down per entry, by hand.

This tool is not part of the pipeline. It reads the decisions of the drop-in
run (reference text with identifiers) and of the masked comparison run (same
entries, identifiers removed), scores both with the version-aware rule of
``citematch.evaluation.scoring`` that ``tools/evaluation/Evaluate.py`` also
uses, and writes three tables:

1. The drop-in outcome (correct, wrong, unlinked) split by the step that
   decided the entry: ``resolve_ids`` (identifier lookup), ``exact_title``,
   ``title_bm25`` and ``biblio``. Entries no step decided are ``undecided``.
2. The paired cross-table of drop-in against masked on the same entries: both
   correct, only drop-in, only masked, neither.
3. For the entries ``resolve_ids`` did not decide in the drop-in run, the
   cross-table of the drop-in outcome against the masked outcome.

An entry is correct if its decision is ``ok`` and version-aware correct, wrong
if it is ``ok`` and not correct, and unlinked otherwise. Each run is scored
with its own identity buckets and version groups, as its own record does; the
labels, the version classes and the alias map are shared. The deciding step is
read from the ``decided_by`` of the ``steps.jsonl`` files of a chain.

Input: the entries, and per run the decision files, the step files, the
buckets and the version groups. Output: ``--out-json`` and ``--out-txt``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from citematch.core.contracts import DecisionStatus, InvariantError
from citematch.evaluation.scoring import (
    build_judge,
    read_alias_map,
    read_scoring_buckets,
    score,
)
from citematch.storage.jsonl import (
    open_atomic_text,
    read_bib_entries,
    read_decisions,
    read_labels,
    read_version_classes,
)

OUTCOMES = ("correct", "wrong", "unlinked")
STEPS = ("resolve_ids", "exact_title", "title_bm25", "biblio", "undecided")
RESOLVE_IDS = "resolve_ids"
CROSS_KEYS = ("both_correct", "only_dropin", "only_masked", "neither")


def read_decided_by(paths: Sequence[Path]) -> dict[str, str]:
    """Return the deciding step of every entry in the step files.

    Parameters
    ----------
    paths:
        The ``steps.jsonl`` files of one chain. Only their ``entry`` rows are
        read; an entry no step decided has ``decided_by`` null and maps to
        ``undecided``.

    Raises
    ------
    InvariantError:
        If an entry appears twice or names an unknown step.
    """
    result: dict[str, str] = {}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line) if line.strip() else {}
                if row.get("kind") != "entry":
                    continue
                entry_id = str(row["entry_id"])
                step = row["decided_by"] or "undecided"
                if entry_id in result:
                    raise InvariantError(f"entry {entry_id} is in two step rows")
                if step not in STEPS:
                    raise InvariantError(f"unknown step {step} for {entry_id}")
                result[entry_id] = step
    return result


def classify(
    entries_paths: Sequence[Path],
    decision_paths: Sequence[Path],
    labels_path: Path,
    classes_path: Path,
    buckets_path: Path,
    version_groups_path: Path,
    alias_map_path: Path | None,
) -> dict[str, str]:
    """Score one run and return the outcome of every entry.

    Returns
    -------
    dict[str, str]:
        The entry id mapped to ``correct``, ``wrong`` or ``unlinked``, in
        entry order. Scoring errors of ``score`` are raised unchanged.
    """
    entries = [e for p in entries_paths for e in read_bib_entries(p)]
    decisions = [d for p in decision_paths for d in read_decisions(p)]
    scoring = read_scoring_buckets(buckets_path, version_groups_path)
    aliases = read_alias_map(alias_map_path) if alias_map_path else None
    judge = build_judge(
        read_labels(labels_path), read_version_classes(classes_path), scoring, aliases
    )
    outcomes: dict[str, str] = {}
    for row in score(entries, decisions, judge):
        if row.status is not DecisionStatus.OK:
            outcomes[str(row.entry_id)] = "unlinked"
        elif row.is_version_correct:
            outcomes[str(row.entry_id)] = "correct"
        else:
            outcomes[str(row.entry_id)] = "wrong"
    return outcomes


def split_by_step(
    outcomes: Mapping[str, str], decided_by: Mapping[str, str]
) -> dict[str, dict[str, int]]:
    """Count the outcomes per deciding step, with a ``total`` row.

    Raises
    ------
    InvariantError:
        If the step rows do not cover exactly the entries, or an entry that a
        step decided is unlinked.
    """
    if set(outcomes) != set(decided_by):
        raise InvariantError("the step rows do not cover exactly the entries")
    table = {step: dict.fromkeys(OUTCOMES, 0) for step in STEPS}
    for entry_id, outcome in outcomes.items():
        step = decided_by[entry_id]
        if (step == "undecided") != (outcome == "unlinked"):
            raise InvariantError(f"entry {entry_id}: step {step}, outcome {outcome}")
        table[step][outcome] += 1
    table["total"] = {o: sum(table[s][o] for s in STEPS) for o in OUTCOMES}
    return table


def cross_table(
    dropin: Mapping[str, str], masked: Mapping[str, str], ids: Sequence[str]
) -> dict[str, int]:
    """Count both-correct, only-drop-in, only-masked and neither over ``ids``."""
    counts = Counter[str]()
    for entry_id in ids:
        a = dropin[entry_id] == "correct"
        b = masked[entry_id] == "correct"
        counts[CROSS_KEYS[0 if a and b else 1 if a else 2 if b else 3]] += 1
    return {key: counts[key] for key in CROSS_KEYS}


def outcome_matrix(
    dropin: Mapping[str, str], masked: Mapping[str, str], ids: Sequence[str]
) -> dict[str, dict[str, int]]:
    """Count the entries of ``ids`` per drop-in outcome and masked outcome."""
    matrix = {a: dict.fromkeys(OUTCOMES, 0) for a in OUTCOMES}
    for entry_id in ids:
        matrix[dropin[entry_id]][masked[entry_id]] += 1
    return matrix


def build_report(
    dropin: Mapping[str, str],
    masked: Mapping[str, str],
    decided_by: Mapping[str, str],
    masked_decided_by: Mapping[str, str],
) -> dict[str, object]:
    """Build the report from the outcomes and the deciding steps of both runs.

    Raises
    ------
    InvariantError:
        If the two runs do not cover the same entries.
    """
    if set(dropin) != set(masked):
        raise InvariantError("the runs do not cover the same entries")
    ids = list(dropin)
    rest = [i for i in ids if decided_by[i] != RESOLVE_IDS]
    return {
        "n": len(ids),
        "dropin_by_step": split_by_step(dropin, decided_by),
        "masked_by_step": split_by_step(masked, masked_decided_by),
        "paired_all": cross_table(dropin, masked, ids),
        "not_resolve_ids": {
            "n": len(rest),
            "paired": cross_table(dropin, masked, rest),
            "dropin_outcome_by_masked_outcome": outcome_matrix(dropin, masked, rest),
        },
    }


def format_text(report: Mapping[str, object], name: str) -> str:
    """Render the report as plain text."""
    lines = [f"Drop-in breakdown of {name}, n = {report['n']}", ""]
    for key, title in (
        ("dropin_by_step", "Drop-in outcome by deciding step"),
        ("masked_by_step", "Masked outcome by deciding step"),
    ):
        lines.append(f"{title}:")
        lines.append(f"  {'step':<12}" + "".join(f"{o:>10}" for o in OUTCOMES))
        table = report[key]
        assert isinstance(table, dict)
        for step, counts in table.items():
            lines.append(
                f"  {step:<12}" + "".join(f"{counts[o]:>10}" for o in OUTCOMES)
            )
        lines.append("")
    lines.append(f"Paired, all entries: {report['paired_all']}")
    rest = report["not_resolve_ids"]
    assert isinstance(rest, dict)
    lines.append(f"Entries resolve_ids did not decide (drop-in): {rest['n']}")
    lines.append(f"  paired: {rest['paired']}")
    lines.append("  drop-in outcome (rows) by masked outcome (columns):")
    lines.append(f"  {'':<10}" + "".join(f"{o:>10}" for o in OUTCOMES))
    matrix = rest["dropin_outcome_by_masked_outcome"]
    assert isinstance(matrix, dict)
    for outcome, counts in matrix.items():
        lines.append(f"  {outcome:<10}" + "".join(f"{counts[o]:>10}" for o in OUTCOMES))
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="DropinBreakdown")
    parser.add_argument("--name", required=True, help="set name, for the text")
    parser.add_argument("--entries", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--alias-map", type=Path, default=None)
    for side in ("dropin", "masked"):
        parser.add_argument(f"--{side}-decisions", type=Path, nargs="+", required=True)
        parser.add_argument(f"--{side}-steps", type=Path, nargs="+", required=True)
        parser.add_argument(f"--{side}-buckets", type=Path, required=True)
        parser.add_argument(f"--{side}-version-groups", type=Path, required=True)
    parser.add_argument("--expect-dropin", type=int, nargs=3, metavar="N")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-txt", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, score both runs, write the report.

    With ``--expect-dropin CORRECT WRONG UNLINKED`` the tool fails if the
    drop-in totals differ. Returns 0 on success.
    """
    args = build_parser().parse_args(argv)
    outcomes: dict[str, dict[str, str]] = {}
    for side in ("dropin", "masked"):
        outcomes[side] = classify(
            args.entries,
            getattr(args, f"{side}_decisions"),
            args.labels,
            args.classes,
            getattr(args, f"{side}_buckets"),
            getattr(args, f"{side}_version_groups"),
            args.alias_map,
        )
    report = build_report(
        outcomes["dropin"],
        outcomes["masked"],
        read_decided_by(args.dropin_steps),
        read_decided_by(args.masked_steps),
    )
    if args.expect_dropin is not None:
        by_step = report["dropin_by_step"]
        assert isinstance(by_step, dict)
        got = [by_step["total"][o] for o in OUTCOMES]
        if got != args.expect_dropin:
            print(
                f"DropinBreakdown: totals {got}, expected {args.expect_dropin}",
                file=sys.stderr,
            )
            return 1
    with open_atomic_text(args.out_json) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    with open_atomic_text(args.out_txt) as stream:
        stream.write(format_text(report, args.name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
