"""Score how often retrieval returns the gold work, and how well the decision uses it.

This tool answers the research question: does the candidate list contain the
right work, and if it does, does the decision pick it? It is not part of the
pipeline; it only reads files and writes one metrics file. The scoring rule
and the gold ranks are shared with the other evaluation tools in
``citematch.evaluation.scoring``.

Recall at k. For every entry, the candidates of its retrieval result are
taken in file order, which is the order of the retrieval (best score first;
works that tie with the last place are kept behind it). The gold rank is the
1-based position of the first candidate that lies in the identity bucket of
the gold work (strict) or in the bucket of any member of the gold work's
version class (version-aware), with the scoring rule of ``Evaluate.py``. Recall
at k is the share of all entries whose gold rank is at most k; recall at
"all" counts every rank, including the tied works behind place ``top_k``.
The denominator is always all input entries, so an entry without a retrieval
result, with a failed retrieval or without candidates counts as not found.

Decision quality given recall (optional, ``--decisions``). The tool counts
the entries whose candidate list contains the gold work (version-aware) and,
among them, the entries that the decision answered correctly (version-aware).
This separates the losses of retrieval from the losses of the decision: the
decision cannot be right if the list lacks the gold work, except through a
lucky prediction outside the list, which is counted separately.

Every entry of the benchmark must have exactly one gold label; a missing or
repeated label, a retrieval or decision for an unknown entry and two retrievals
for one entry are ``InvariantError``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from citematch.core.contracts import Decision, EntryId, InvariantError
from citematch.evaluation.scoring import (
    Interval,
    Judge,
    RankRow,
    build_judge,
    rank_entries,
    read_alias_map,
    read_scoring_buckets,
    recall_table,
    wilson,
)
from citematch.storage.jsonl import (
    open_atomic_text,
    read_bib_entries,
    read_decisions,
    read_labels,
    read_retrievals,
    read_version_classes,
)


@dataclass(frozen=True)
class DecisionGivenRecall:
    """How the decision did on the entries whose candidates hold the gold work.

    Attributes
    ----------
    gold_retrieved:
        Entries whose candidate list holds the gold work (version-aware).
    correct_given_retrieved:
        Of those, the entries the decision answered correctly.
    correct_without_retrieved:
        Correct answers on entries whose list lacks the gold work.
    """

    gold_retrieved: int
    correct_given_retrieved: int
    correct_without_retrieved: int
    accuracy_given_retrieved: Interval | None


def decision_given_recall(
    rows: Sequence[RankRow],
    decisions: Sequence[Decision],
    judge: Judge,
) -> DecisionGivenRecall:
    """Count the correct decisions, split by whether retrieval found gold.

    Raises
    ------
    InvariantError:
        If a decision names an unknown entry, or one entry has two decisions.
    """
    retrieved = {r.entry_id for r in rows if r.rank_version is not None}
    known = {r.entry_id for r in rows}
    seen: set[EntryId] = set()
    given = 0
    without = 0
    for result in decisions:
        if result.entry_id not in known:
            raise InvariantError(f"decision for unknown entry {result.entry_id}")
        if result.entry_id in seen:
            raise InvariantError(f"entry {result.entry_id} has two decisions")
        seen.add(result.entry_id)
        if result.work_id is None:
            continue
        if not judge.judge(result.entry_id, result.work_id)[1]:
            continue
        if result.entry_id in retrieved:
            given += 1
        else:
            without += 1
    return DecisionGivenRecall(
        len(retrieved), given, without, wilson(given, len(retrieved))
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="EvaluateRecall")
    parser.add_argument("--entries", type=Path, nargs="+", required=True)
    parser.add_argument("--retrievals", type=Path, nargs="+", required=True)
    parser.add_argument("--decisions", type=Path, nargs="*", default=[])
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
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, score recall and the decision, write metrics, print a table.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code.
    """
    args = build_parser().parse_args(argv)
    entry_ids = [e.entry_id for p in args.entries for e in read_bib_entries(p)]
    if len(set(entry_ids)) != len(entry_ids):
        raise InvariantError("an entry id appears more than once in the entries")
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    judge = build_judge(
        read_labels(args.labels),
        read_version_classes(args.classes),
        scoring,
        read_alias_map(args.alias_map) if args.alias_map else None,
    )
    retrievals = [r for p in args.retrievals for r in read_retrievals(p)]
    rows = rank_entries(entry_ids, retrievals, judge)
    decisions = [r for p in args.decisions for r in read_decisions(p)]
    given = decision_given_recall(rows, decisions, judge) if decisions else None
    table = recall_table(rows)
    metrics = {
        "n_entries": len(rows),
        "n_without_candidates": sum(1 for r in rows if r.n_candidates == 0),
        "recall": {
            k: {name: None if v is None else asdict(v) for name, v in row.items()}
            for k, row in table.items()
        },
        "decision": None if given is None else asdict(given),
        "ranks": [asdict(r) for r in rows],
    }
    if scoring.version_groups_sha256 is not None:
        metrics["version_groups_sha256"] = scoring.version_groups_sha256
    with open_atomic_text(args.out) as stream:
        stream.write(json.dumps(metrics, indent=2) + "\n")
    print(f"entries {len(rows)}, without candidates {metrics['n_without_candidates']}")
    for k, row in table.items():
        cells = "  ".join(
            f"{name} {v.value * len(rows):.0f} ({v.value:.1%})"
            for name, v in row.items()
            if v is not None
        )
        print(f"recall@{k}: {cells}")
    if given is not None:
        print(
            f"gold retrieved {given.gold_retrieved}, correct among them "
            f"{given.correct_given_retrieved}, correct without it "
            f"{given.correct_without_retrieved}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
