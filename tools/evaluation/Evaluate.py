"""Score the decisions against the gold benchmark, by hand.

This tool answers the research question: how often does the pipeline find
the right work? It is not part of the pipeline. A benchmark is run by
running the Snakemake workflow (once per setting that is to be compared, each
with its own retrieval tag), and then running this tool over the decision
files of one run. It only reads files and writes one metrics file; the scoring rule is
shared with the other evaluation tools in
``citematch.evaluation.scoring``. With ``--alias-map`` a prediction equal to the
new id of a gold id that OpenAlex replaced counts as that gold id, strict and
version-aware, and the metrics file reports how many gold ids are mapped. The
default is off, so older records reproduce.

The headline metric is version-aware accuracy: a prediction counts as
correct if it lies in the identity bucket of the gold work or in the
identity bucket of any member of its version class (for example the journal
version of a preprint). With ``--version-groups`` it also counts as correct
if it lies in the version group of the gold work or of such a member (the
buckets that a shared arXiv id joins across preprint and journal records).
Buckets that ``BuildIdentityBuckets.py`` marked with a sidecar file require
their version groups; without them, or with other ones, the tool fails
(``read_scoring_buckets``). Buckets without a sidecar are of the old format
and are scored as before.
Strict accuracy, which accepts only a prediction in the identity bucket of
the gold work (the same version), is a secondary figure. The denominator
is always all input entries, so an entry without a decision, or whose status
is error or no match, counts as wrong. The count of each status is
reported beside the accuracy. Success means the development-set figures
fall within the Wilson confidence intervals of the original matching.

Input: the entries of all chunks, the decision files of all chunks of one
run, the gold labels, the version classes and the identity buckets. Output:
one metrics file with one ``Metrics`` record.

The ``Metrics`` record, which only this tool uses, is defined here.

Every entry of the benchmark must have exactly one gold label. An entry
without a label, a repeated label, a decision for an entry that is not in
the benchmark, and two decisions for the same entry are all
``InvariantError``: the benchmark is broken, and a silent figure would be
wrong. A gold
or member key that lies in no bucket is its own singleton bucket, so two
equal keys always match.

Difference to the evaluation of the original unarXive matching: the strict
accuracy here accepts a prediction in the identity bucket of the gold work,
while the original required the predicted key to equal the gold key, so the
two strict figures are not comparable. The original version-aware rule
accepted the predicted members together with the primary key; this one relies
on the buckets, and is equivalent only if the buckets group the original
cluster keys. The denominator is all entries in both.

The metrics file is the one JSON object described at ``write_metrics``.
Labels are required and complete, so there is no unlabelled case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from citematch.core.contracts import DecisionStatus
from citematch.evaluation.scoring import (
    EvalRow,
    Interval,
    build_judge,
    read_alias_map,
    read_scoring_buckets,
    score,
    wilson,
)
from citematch.storage.jsonl import (
    open_atomic_text,
    read_bib_entries,
    read_decisions,
    read_labels,
    read_version_classes,
)


@dataclass(frozen=True)
class Metrics:
    """The summary figures of one run.

    Attributes
    ----------
    n:
        Number of input entries; this is the denominator.
    n_ok, n_no_match, n_error:
        How many entries ended with each decision status.
    n_missing:
        How many entries have no decision at all.
    accuracy_version_aware:
        The headline metric, or ``None`` if ``n`` is 0.
    accuracy_strict:
        Accuracy that accepts only the gold work, or ``None`` if ``n`` is 0.
    """

    n: int
    n_ok: int
    n_no_match: int
    n_error: int
    n_missing: int
    accuracy_version_aware: Interval | None = None
    accuracy_strict: Interval | None = None


def summarise(rows: Sequence[EvalRow]) -> Metrics:
    """Aggregate the rows into accuracy figures.

    Parameters
    ----------
    rows:
        The scored rows.

    Returns
    -------
    Metrics:
        ``n`` is the number of rows. The status counts and ``n_missing``
        (rows whose status is ``None``) are derived from the rows and sum to
        ``n``. Each accuracy is the Wilson interval of the correct rows over
        ``n``; both are ``None`` if ``n`` is 0. The interval is the Wilson
        score interval at 95 percent (z = 1.959963984540054) with no
        clamping, as in the evaluation of the original matching.
    """
    n = len(rows)
    counts = {status: 0 for status in DecisionStatus}
    n_missing = 0
    for row in rows:
        if row.status is None:
            n_missing += 1
        else:
            counts[row.status] += 1
    return Metrics(
        n=n,
        n_ok=counts[DecisionStatus.OK],
        n_no_match=counts[DecisionStatus.NO_MATCH],
        n_error=counts[DecisionStatus.ERROR],
        n_missing=n_missing,
        accuracy_version_aware=wilson(sum(r.is_version_correct for r in rows), n),
        accuracy_strict=wilson(sum(r.is_strict_correct for r in rows), n),
    )


def write_metrics(
    path: Path,
    metrics: Metrics,
    provenance: Mapping[str, str | int | Mapping[str, str]],
) -> None:
    """Write the metrics to one JSON file.

    The file holds one JSON object with the fields of ``Metrics``; an
    ``Interval`` is an object with ``value``, ``low`` and ``high``, and an
    absent interval is ``null``. The provenance sits beside them:
    ``n_entries`` and the SHA-256 of the labels, classes and buckets input
    files, under ``labels_sha256``, ``classes_sha256`` and
    ``buckets_sha256``, and the SHA-256 of every entries and decisions file,
    as maps from the file path to the hash, under ``entries_sha256`` and
    ``decisions_sha256``.

    Parameters
    ----------
    path:
        The file to write; it is replaced atomically.
    metrics:
        The summary figures of the run.
    provenance:
        The provenance entries described above.
    """
    document = {**asdict(metrics), **provenance}
    with open_atomic_text(path) as stream:
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="Evaluate")
    parser.add_argument("--entries", type=Path, nargs="+", required=True)
    parser.add_argument("--decisions", type=Path, nargs="+", required=True)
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
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--alias-map",
        type=Path,
        default=None,
        help="old gold id to new id map; off by default",
    )
    return parser


def _sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file, read in chunks of 1 MiB."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, score the decisions, write metrics.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code: 0 on success, 1 if the decision files hold no
        decisions at all (nothing is written then).
    """
    args = build_parser().parse_args(argv)
    entries = [e for path in args.entries for e in read_bib_entries(path)]
    decisions = [r for path in args.decisions for r in read_decisions(path)]
    labels = read_labels(args.labels)
    classes = read_version_classes(args.classes)
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    if not decisions:
        print("Evaluate: the decision files hold no decisions", file=sys.stderr)
        return 1
    aliases = read_alias_map(args.alias_map) if args.alias_map else None
    judge = build_judge(labels, classes, scoring, aliases)
    metrics = summarise(score(entries, decisions, judge))
    provenance: dict[str, str | int | Mapping[str, str]] = {
        "n_entries": len(entries),
        "labels_sha256": _sha256_of(args.labels),
        "classes_sha256": _sha256_of(args.classes),
        "buckets_sha256": _sha256_of(args.buckets),
        "entries_sha256": {str(p): _sha256_of(p) for p in args.entries},
        "decisions_sha256": {str(p): _sha256_of(p) for p in args.decisions},
    }
    if scoring.version_groups_sha256 is not None:
        provenance["version_groups_sha256"] = scoring.version_groups_sha256
    if args.alias_map:
        n_entries, n_ids = judge.n_mapped_gold()
        provenance["alias_map_sha256"] = _sha256_of(args.alias_map)
        provenance["n_gold_entries_mapped"] = n_entries
        provenance["n_gold_ids_mapped"] = n_ids
    write_metrics(args.out, metrics, provenance)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
