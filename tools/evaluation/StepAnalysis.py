"""Report what each step of a retrieval chain contributes, by hand.

This tool is not part of the pipeline. It answers two questions about a chain
such as ``exact_title`` then ``title_bm25`` then ``biblio``. First, what does
each step achieve alone, run on all entries? Second, what does each step add
inside the chain, where it only sees the entries that the earlier steps left
undecided? Both are read from stored records; nothing is run again.

Input is a pipeline directory with, per chunk, the entries
(``prep/<year>/<split>/entries.jsonl``), the files of the chain
(``<chain>/<year>/<split>/{decisions,steps}.jsonl``) and the files of every
step run alone (``<step>/<year>/<split>/{decisions,steps}.jsonl``). The gold
files, the buckets and the optional alias map are the ones of ``Evaluate.py``,
and so is the scoring rule (version-aware, ``citematch.evaluation.scoring``).

Columns, one row per step and a last row for the chain. The alone columns are
the step run on all entries: ``resolved`` (status ok), ``correct`` and
``wrong`` (the two add up to resolved), ``not_linked`` (no match),
``error``, and the wall time in total and per entry. The chain columns are the
entries the step decided in the chain (a link or an error; an error is final):
``decided``, ``correct``, ``wrong``, ``error``, ``entries_in`` (the entries it
ran on), the added wall time in total and per entry it ran on, and ``left``,
the entries still undecided after the step. In the chain row the alone columns
are those of the chain run, whose time is the sum of the step times.

The tool stops with ``InvariantError`` if the numbers do not add up: the
entries a step ran on must be the entries the step before left, the decided
counts must sum to the resolved plus the error entries of the chain, the
correct counts must sum to the chain's correct count, and no step may have
more correct entries in the chain than alone.

With ``--negatives-split`` (for example ``n2``, the verified negatives) three
more columns count the false links on those entries, because every link on a
negative is wrong: ``neg_entries``, ``neg_alone_links`` (links of the step run
alone) and ``neg_chain_links`` (links the step decided inside the chain). The
chain row holds the chain's own links.

Entries without a gold label are skipped: a label set that drops some
positives (such as the D1 labels of the silver set) can then be scored on the
chunks the chain ran on. The counts and the ``entries_in`` of every step are
those of the labelled entries (a step ran on the labelled entries the step
before left, read from the entry rows of ``steps.jsonl``); the wall times stay
those of the whole chunk, and the time per entry divides them by the entries
the step really ran on. The number of skipped entries is written below the
Markdown table. With every entry labelled the output is the same as before.

Output: ``--out`` gets ``step-analysis.csv`` and ``step-analysis.md`` (a
markdown table). Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from citematch.core.contracts import (
    BibEntry,
    Decision,
    DecisionStatus,
    InvariantError,
    StepAssignment,
    StepTiming,
)
from citematch.evaluation.scoring import (
    Judge,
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
    read_step_record,
    read_version_classes,
)

COLUMNS = (
    "step",
    "alone_resolved",
    "alone_correct",
    "alone_wrong",
    "alone_not_linked",
    "alone_error",
    "alone_seconds",
    "alone_ms_per_entry",
    "chain_decided",
    "chain_correct",
    "chain_wrong",
    "chain_error",
    "chain_entries_in",
    "chain_seconds",
    "chain_ms_per_entry",
    "chain_left",
)


@dataclass(frozen=True)
class Alone:
    """The outcome of one run over all entries, with its summed step times."""

    resolved: int
    correct: int
    not_linked: int
    error: int
    seconds: float
    entries_in: int
    timed_entries: int


@dataclass(frozen=True)
class Added:
    """What one step decided inside the chain."""

    decided: int
    correct: int
    error: int
    entries_in: int
    seconds: float
    timed_entries: int


def _chunk_files(root: Path, tag: str, split: str, name: str) -> list[Path]:
    """Return the files ``<root>/<tag>/<year>/<split>/<name>``, sorted by year."""
    files = sorted(root.glob(f"{tag}/*/{split}/{name}"))
    if not files:
        raise InvariantError(f"no {name} under {root / tag} for split {split}")
    return files


def _read_rows(files: Sequence[Path]) -> list[dict[str, object]]:
    return [
        json.loads(line)
        for path in files
        for line in path.read_text(encoding="utf-8").splitlines()
    ]


def _read_steps(
    files: Sequence[Path],
) -> tuple[list[StepTiming], list[StepAssignment]]:
    """Return the step timings and entry assignments of all the chunk files."""
    timings: list[StepTiming] = []
    assignments: list[StepAssignment] = []
    for path in files:
        chunk_timings, chunk_assignments = read_step_record(path)
        timings += chunk_timings
        assignments += chunk_assignments
    return timings, assignments


def _correct_ids(
    entries: Sequence[BibEntry], decisions: Sequence[Decision], judge: Judge
) -> set[str]:
    """Return the ids of the entries whose decision is a version-aware hit."""
    rows = score(entries, decisions, judge)
    return {str(r.entry_id) for r in rows if r.is_version_correct}


def _labelled_decisions(
    root: Path, tag: str, split: str, entries: Sequence[BibEntry]
) -> list[Decision]:
    """Return the decisions of a run on the given (labelled) entries."""
    known = {str(e.entry_id) for e in entries}
    return [
        d
        for p in _chunk_files(root, tag, split, "decisions.jsonl")
        for d in read_decisions(p)
        if str(d.entry_id) in known
    ]


def alone_of(
    root: Path,
    tag: str,
    split: str,
    entries: Sequence[BibEntry],
    judge: Judge,
    chunk_entries: int | None = None,
) -> Alone:
    """Score a run over all entries and sum its step times.

    ``chunk_entries`` is the number of entries in the chunks (labelled or
    not), the divisor of the time per entry; ``None`` means all are labelled.
    """
    decisions = _labelled_decisions(root, tag, split, entries)
    correct = _correct_ids(entries, decisions, judge)
    steps, _ = _read_steps(_chunk_files(root, tag, split, "steps.jsonl"))
    count = len(entries)
    resolved = sum(d.status is DecisionStatus.OK for d in decisions)
    error = sum(d.status is DecisionStatus.ERROR for d in decisions)
    return Alone(
        resolved=resolved,
        correct=len(correct),
        not_linked=count - resolved - error,
        error=error,
        seconds=sum(t.seconds for t in steps),
        entries_in=count,
        timed_entries=count if chunk_entries is None else chunk_entries,
    )


def added_of(
    root: Path,
    chain: str,
    split: str,
    steps: Sequence[str],
    entries: Sequence[BibEntry],
    judge: Judge,
    skipped: bool = False,
) -> tuple[list[Added], set[str]]:
    """Return what each step decided inside the chain and the chain's correct ids.

    With ``skipped`` set (some entries of the chunks have no label), the
    ``entries_in`` of a step are counted from the entry rows of the labelled
    entries; otherwise they are those of the timing rows.
    """
    decisions = _labelled_decisions(root, chain, split, entries)
    by_id = {str(d.entry_id): d for d in decisions}
    correct = _correct_ids(entries, decisions, judge)
    known = {str(e.entry_id) for e in entries}
    all_timings, assignments = _read_steps(
        _chunk_files(root, chain, split, "steps.jsonl")
    )
    entry_rows = [a for a in assignments if str(a.entry_id) in known]
    result: list[Added] = []
    left = len(entries)
    for step in steps:
        timings = [t for t in all_timings if t.step == step]
        decided = [str(a.entry_id) for a in entry_rows if a.decided_by == step]
        timed = sum(t.entries_in for t in timings)
        result.append(
            Added(
                decided=len(decided),
                correct=sum(i in correct for i in decided),
                error=sum(by_id[i].status is DecisionStatus.ERROR for i in decided),
                entries_in=left if skipped else timed,
                seconds=sum(t.seconds for t in timings),
                timed_entries=timed,
            )
        )
        left -= len(decided)
    return result, correct


NEGATIVE_COLUMNS = ("neg_entries", "neg_alone_links", "neg_chain_links")


def _links(decisions: Sequence[Decision]) -> int:
    """Return how many decisions are a link, an error is not one."""
    return sum(d.status is DecisionStatus.OK for d in decisions)


def _decisions_of(root: Path, tag: str, split: str) -> list[Decision]:
    return [
        d
        for p in _chunk_files(root, tag, split, "decisions.jsonl")
        for d in read_decisions(p)
    ]


def negatives_columns(
    root: Path, chain: str, split: str, steps: Sequence[str]
) -> list[dict[str, str]]:
    """Return the false-link columns of the negatives, one dict per row.

    The rows are those of the steps and a last one for the chain.
    """
    count = len(
        _read_rows(_chunk_files(root, "prep", split, "entries.jsonl"))
    )
    chain_decisions = _decisions_of(root, chain, split)
    _, assignments = _read_steps(_chunk_files(root, chain, split, "steps.jsonl"))
    by_id = {str(d.entry_id): d for d in chain_decisions}
    result: list[dict[str, str]] = []
    for step in steps:
        decided = [
            str(a.entry_id) for a in assignments if a.decided_by == step
        ]
        result.append(
            {
                "neg_entries": str(count),
                "neg_alone_links": str(_links(_decisions_of(root, step, split))),
                "neg_chain_links": str(
                    sum(by_id[i].status is DecisionStatus.OK for i in decided)
                ),
            }
        )
    result.append(
        {
            "neg_entries": str(count),
            "neg_alone_links": str(_links(chain_decisions)),
            "neg_chain_links": str(_links(chain_decisions)),
        }
    )
    return result


def _ms(seconds: float, count: int) -> str:
    return f"{1000 * seconds / count:.2f}" if count else "0.00"


def build_table(
    steps: Sequence[str],
    alone: Sequence[Alone],
    chain_alone: Alone,
    added: Sequence[Added],
    chain_correct: set[str],
) -> list[dict[str, str]]:
    """Check the plausibility conditions and return the table rows.

    Raises
    ------
    InvariantError:
        If a plausibility condition of the module docstring fails.
    """
    rows: list[dict[str, str]] = []
    left = chain_alone.entries_in
    for i, step in enumerate(steps):
        if added[i].entries_in != left:
            raise InvariantError(
                f"{step} ran on {added[i].entries_in} entries, {left} were left"
            )
        left -= added[i].decided
        if added[i].correct > alone[i].correct:
            raise InvariantError(f"{step} has more correct in the chain than alone")
        rows.append(_row(step, alone[i], added[i], left))
    total = Added(
        sum(a.decided for a in added),
        sum(a.correct for a in added),
        sum(a.error for a in added),
        chain_alone.entries_in,
        sum(a.seconds for a in added),
        chain_alone.timed_entries,
    )
    if total.decided != chain_alone.resolved + chain_alone.error:
        raise InvariantError("the decided counts do not sum to the chain's decisions")
    if total.error != chain_alone.error:
        raise InvariantError("the step errors do not sum to the chain's errors")
    if total.correct != len(chain_correct) or total.correct != chain_alone.correct:
        raise InvariantError("the correct counts do not sum to the chain's correct")
    rows.append(_row("chain", chain_alone, total, left))
    return rows


def _row(step: str, alone: Alone, added: Added, left: int) -> dict[str, str]:
    return {
        "step": step,
        "alone_resolved": str(alone.resolved),
        "alone_correct": str(alone.correct),
        "alone_wrong": str(alone.resolved - alone.correct),
        "alone_not_linked": str(alone.not_linked),
        "alone_error": str(alone.error),
        "alone_seconds": f"{alone.seconds:.2f}",
        "alone_ms_per_entry": _ms(alone.seconds, alone.timed_entries),
        "chain_decided": str(added.decided),
        "chain_correct": str(added.correct),
        "chain_wrong": str(added.decided - added.error - added.correct),
        "chain_error": str(added.error),
        "chain_entries_in": str(added.entries_in),
        "chain_seconds": f"{added.seconds:.2f}",
        "chain_ms_per_entry": _ms(added.seconds, added.timed_entries),
        "chain_left": str(left),
    }


def write_table(
    out_dir: Path,
    rows: Sequence[dict[str, str]],
    columns: Sequence[str] = COLUMNS,
    note: str | None = None,
) -> None:
    """Write ``step-analysis.csv`` and ``step-analysis.md`` to ``out_dir``.

    A ``note`` (such as the hash of the version groups) is written as a
    line below the table of the Markdown file only.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with open_atomic_text(out_dir / "step-analysis.csv") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    lines += ["| " + " | ".join(r[c] for c in columns) + " |" for r in rows]
    if note is not None:
        lines += ["", note]
    with open_atomic_text(out_dir / "step-analysis.md") as stream:
        stream.write("\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="StepAnalysis")
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--chain", required=True, help="tag directory of the chain")
    parser.add_argument("--steps", nargs="+", required=True, help="in chain order")
    parser.add_argument("--split", default="dev207")
    parser.add_argument(
        "--negatives-split",
        default=None,
        help="split of the verified negatives, adds the false-link columns",
    )
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--buckets", type=Path, required=True)
    parser.add_argument(
        "--version-groups",
        type=Path,
        default=None,
        help="version groups of BuildIdentityBuckets.py; required by buckets "
        "with a sidecar, else off by default",
    )
    parser.add_argument("--alias-map", type=Path, default=None)
    parser.add_argument("--out", "--out-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv``, analyse the chain, write the table and print it.

    Returns
    -------
    int:
        The process exit code, 0 on success.
    """
    args = build_parser().parse_args(argv)
    chunk = [
        e
        for p in _chunk_files(args.pipeline, "prep", args.split, "entries.jsonl")
        for e in read_bib_entries(p)
    ]
    labels = read_labels(args.labels)
    labelled = {str(label.entry_id) for label in labels}
    entries = [e for e in chunk if str(e.entry_id) in labelled]
    skipped = len(chunk) - len(entries)
    aliases = read_alias_map(args.alias_map) if args.alias_map else None
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    judge = build_judge(labels, read_version_classes(args.classes), scoring, aliases)
    divisor = len(chunk) if skipped else None
    alone = [
        alone_of(args.pipeline, step, args.split, entries, judge, divisor)
        for step in args.steps
    ]
    chain_alone = alone_of(
        args.pipeline, args.chain, args.split, entries, judge, divisor
    )
    added, chain_correct = added_of(
        args.pipeline, args.chain, args.split, args.steps, entries, judge, skipped > 0
    )
    rows = build_table(args.steps, alone, chain_alone, added, chain_correct)
    columns: tuple[str, ...] = COLUMNS
    if args.negatives_split:
        extra = negatives_columns(
            args.pipeline, args.chain, args.negatives_split, args.steps
        )
        rows = [{**r, **e} for r, e in zip(rows, extra, strict=True)]
        columns = COLUMNS + NEGATIVE_COLUMNS
    notes = []
    if skipped:
        notes.append(f"entries without a gold label, skipped: {skipped}")
    if scoring.version_groups_sha256 is not None:
        notes.append(f"version_groups_sha256: {scoring.version_groups_sha256}")
    note = "\n".join(notes) if notes else None
    write_table(args.out, rows, columns, note)
    print((args.out / "step-analysis.md").read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
