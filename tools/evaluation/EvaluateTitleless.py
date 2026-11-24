"""Evaluate the exact bibliographic lookup on references without a title, by hand.

A reference without a usable title cannot be searched by title. This tool
looks such references up by the volume and first page in their reference text
(``citematch.linking.retrieve.retrieve_biblio_candidates``) in an existing
index, from the stored extractions only (no request is made to any service).
An entry is linked only if exactly one work passes, as the pipeline does
(``decide_biblio_entry``); otherwise it is not linked. The link is scored against
the gold labels with the rule of ``citematch.evaluation.scoring``: it is
correct if the work is the gold work or a version of it (strict: the gold
work only), otherwise wrong. Also reported: how many references have no title
at all, how many of them can be looked up (a volume and page can be read and
at least one author was kept), how many found a candidate, and how often a
gold work is among the candidates.

Input: ``--model NAME=PATH[,PATH...]`` (repeatable), the extraction files of
one extraction model; ``--entries``, the prepared entry files that hold the
reference texts; the gold files; the index directory and the corpus hash file
of its corpus. Output: ``titleless.json`` (the counts and one record per
looked-up reference) and ``titleless.txt`` (the counts, and the wrong links
in words), both in ``--out-dir``. Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from citematch.core.contracts import (
    BibEntry,
    Candidate,
    EntryId,
    Extraction,
    ExtractStatus,
)
from citematch.evaluation.scoring import (
    Judge,
    read_alias_map,
    read_scoring_buckets,
)
from citematch.linking.retrieve import retrieve_biblio_candidates
from citematch.storage.index_store import load_index
from citematch.storage.jsonl import (
    open_atomic_text,
    read_bib_entries,
    read_extractions,
    read_labels,
    read_version_classes,
)
from citematch.storage.openalex import read_corpus_hash

Lookup = Callable[[BibEntry, Extraction], tuple[Candidate, ...] | None]


@dataclass
class ModelResult:
    """The counts and records of one extraction model.

    Attributes
    ----------
    n_titleless:
        References without a usable title (status NO_RESULT or ERROR).
    n_searched:
        Of those, the ones that could be looked up: a volume and first page
        were read from the text and an author was kept.
    n_found:
        Of those, the ones for which the lookup found a candidate.
    n_gold_in_candidates:
        How many looked-up references have a work in their candidates that is
        right version-aware.
    linked, correct, strict, wrong:
        The links of the entries with exactly one candidate: all of them,
        those that are right version-aware, those that are the gold work
        itself, and those that are wrong. The entries not linked are ``n_searched``
        minus
        ``linked``.
    records:
        One record per looked-up reference, for review.
    """

    n_titleless: int = 0
    n_searched: int = 0
    n_found: int = 0
    n_gold_in_candidates: int = 0
    linked: int = 0
    correct: int = 0
    strict: int = 0
    wrong: int = 0
    records: list[dict[str, object]] = field(default_factory=list)


def evaluate_model(
    entries: Mapping[EntryId, BibEntry],
    extractions: Sequence[Extraction],
    judge: Judge,
    lookup: Lookup,
) -> ModelResult:
    """Look up and judge every title-less reference of one extraction model."""
    result = ModelResult()
    for extraction in extractions:
        if extraction.status is ExtractStatus.OK:
            continue
        result.n_titleless += 1
        candidates = lookup(entries[extraction.entry_id], extraction)
        if candidates is None:
            continue
        result.n_searched += 1
        if not candidates:
            continue
        result.n_found += 1
        result.n_gold_in_candidates += any(
            judge.judge_candidate(extraction.entry_id, c)[1] for c in candidates
        )
        record: dict[str, object] = {
            "entry_id": extraction.entry_id,
            "cited": [list(extraction.authors or ()), extraction.year],
            "found": [
                [list(c.work.authors or ()), c.work.year, c.work.title]
                for c in candidates
            ],
            "linked": len(candidates) == 1,
        }
        if len(candidates) == 1:
            strict, correct = judge.judge_candidate(extraction.entry_id, candidates[0])
            record["correct"] = correct
            result.linked += 1
            result.correct += correct
            result.strict += strict
            result.wrong += not correct
        result.records.append(record)
    return result


def format_report(results: dict[str, ModelResult]) -> str:
    """Return the text report: the counts per model, and the wrong links."""
    lines: list[str] = []
    for model, result in results.items():
        lines.append(
            f"{model}: {result.n_titleless} references without a title, "
            f"{result.n_searched} looked up, {result.n_found} with a candidate, "
            f"gold work among the candidates for {result.n_gold_in_candidates}"
        )
        lines.append(
            f"  correct {result.correct:3d} (strict {result.strict:3d}) "
            f"wrong {result.wrong:3d} not linked {result.n_searched - result.linked:3d}"
        )
    for model, result in results.items():
        lines.append(f"\nwrong links ({model}):")
        lines.extend(
            f"  {record['entry_id']}: {record['cited']} -> {record['found']}"
            for record in result.records
            if record["linked"] and not record["correct"]
        )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="EvaluateTitleless")
    parser.add_argument("--model", action="append", required=True)
    parser.add_argument("--entries", required=True, help="comma-separated paths")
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
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, run the evaluation and write the two output files."""
    args = build_parser().parse_args(argv)
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    judge = Judge(
        read_labels(args.labels),
        read_version_classes(args.classes),
        scoring.buckets,
        read_alias_map(args.alias_map) if args.alias_map else None,
        scoring.version_groups,
    )
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    entries = {
        entry.entry_id: entry
        for path in args.entries.split(",")
        for entry in read_bib_entries(Path(path))
    }

    def lookup(entry: BibEntry, extraction: Extraction) -> tuple[Candidate, ...] | None:
        return retrieve_biblio_candidates(index, entry, extraction)

    results: dict[str, ModelResult] = {}
    for spec in args.model:
        name, _, paths = spec.partition("=")
        extractions = [
            extraction
            for path in paths.split(",")
            for extraction in read_extractions(Path(path))
        ]
        results[name] = evaluate_model(entries, extractions, judge, lookup)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = format_report(results)
    if scoring.version_groups_sha256 is not None:
        report = f"version_groups_sha256: {scoring.version_groups_sha256}\n" + report
    with open_atomic_text(args.out_dir / "titleless.txt") as stream:
        stream.write(report)
    with open_atomic_text(args.out_dir / "titleless.json") as stream:
        json.dump(
            {name: vars(result) for name, result in results.items()},
            stream,
            ensure_ascii=False,
            indent=1,
        )
        stream.write("\n")
    sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
