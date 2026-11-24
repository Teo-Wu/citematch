"""Trace the entries where Llama fills in a title through both chains.

``Diagnose.py`` sorts the entries that only Gemma links correctly by the
kind of Llama's extraction. This script takes the kinds in which Llama's
title field holds text that is not the reference's title (venue as title,
note instead of title, title not in the reference, other text of the
reference, author list as title) and prints, for each extractor, which step
of the chain decided these entries (``decided_by`` of ``steps.jsonl``) and
how many of the decided links are correct (version-aware, the scoring of
``Diagnose.py``).

Usage, from the repository root (with the repository root's module on the path):
``python runs/2026-11-08-silver-extractors-full/TraceFilled.py``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import Diagnose as D
from citematch.evaluation.scoring import Judge, read_scoring_buckets, score
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_labels,
    read_version_classes,
)

FILLED = (
    "venue as title",
    "note instead of title",
    "title not in the reference",
    "other text of the reference",
    "author list as title",
)
CHAIN = "chain_exact_title+title_bm25+biblio"


def read_decided_by(pipeline: Path) -> dict[str, str | None]:
    """Return the deciding step of every test entry of a chain."""
    decided: dict[str, str | None] = {}
    for path in sorted(pipeline.glob(f"{CHAIN}/*/test/steps.jsonl")):
        for row in D.read_jsonl(path):
            if row.get("kind") == "entry":
                decided[row["entry_id"]] = row.get("decided_by")
    return decided


def main() -> None:
    """Print the deciding step and correctness of the filled-in entries."""
    paths = sorted((D.N / "gemma" / "scored").glob("*/entries.jsonl"))
    entries = [e for path in paths for e in read_bib_entries(path)]
    scoring = read_scoring_buckets(
        D.E / "buckets.jsonl", D.E / "version-groups.jsonl"
    )
    judge = Judge(
        read_labels(D.G / "labels.jsonl"),
        read_version_classes(D.G / "version_classes.jsonl"),
        scoring.buckets,
        None,
        scoring.version_groups,
    )
    correct = {}
    for name in ("gemma", "llama"):
        decisions = [
            r
            for path in sorted((D.N / name / "scored").glob("*/decisions.jsonl"))
            for r in read_decisions(path)
        ]
        correct[name] = {
            str(row.entry_id): row.is_version_correct
            for row in score(entries, decisions, judge)
        }
    only = [
        e for e, ok in correct["gemma"].items() if ok and not correct["llama"][e]
    ]
    gemma_rows = D.read_extractions(D.F5C)
    llama_rows = D.read_extractions(D.N / "llama" / "pipeline")
    raw = {str(e.entry_id): e.raw for e in entries}
    filled = [
        e
        for e in only
        if D.get_kind(gemma_rows[e], llama_rows[e], raw[e]) in FILLED
    ]
    decided = {
        "gemma": read_decided_by(D.F5C),
        "llama": read_decided_by(D.N / "llama" / "pipeline"),
    }
    print(f"only gemma correct: {len(only)}; llama title filled in: {len(filled)}")
    empty = sum(not gemma_rows[e].get("title") for e in filled)
    print(f"gemma title empty: {empty} of {len(filled)}")
    print("extractor\tdecided_by\tentries\tcorrect")
    for name in ("gemma", "llama"):
        steps: Counter[str] = Counter()
        right: Counter[str] = Counter()
        for entry in filled:
            step = decided[name].get(entry) or "not linked"
            steps[step] += 1
            right[step] += bool(correct[name][entry])
        for step, count in steps.most_common():
            print(f"{name}\t{step}\t{count}\t{right[step]}")


if __name__ == "__main__":
    main()
