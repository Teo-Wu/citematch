"""Find duplicate records of the gold works in an index, by hand.

Many links that the strict scoring counts as wrong point to another OpenAlex
record of the same work: another edition, a duplicate record, or a preprint
and a journal record that no identifier connects. The version classes from
identifiers (``BuildSilverSet.py --index``) cover only the linked twins. This
tool adds the unlinked ones, so that scoring can report both figures, strict
(version classes only, as before) and duplicate-aware.

For every gold work (an OpenAlex id of the labels file) it reads the record
from the index and takes every other index work that has

- the same normalised title (``core.text.normalise_title``, the
  ``title_key`` of the index),
- the same folded surname of the first author.

The year is not compared (editions years apart are versions of the work) unless
``--window N`` asks for a year at most N years from the gold year; then a work
without a year has no duplicates.

A gold work with a generic title (fewer than ``DUPLICATE_MIN_TITLE_WORDS``
content words, such as "Introduction") gets no class, and neither does one
whose class would have more than ``DUPLICATE_MAX_CLASS_SIZE`` members; the
counts say how many works hit each guard. A work without a title, a first
author or a year has no duplicates, and a candidate without them is no
duplicate: the rule never guesses. The output is
a separate file in the format of the version classes, one line per gold work
that has at least one duplicate, whose members are only the duplicates. It is
never merged into ``version_classes.jsonl``. Scoring reads both files as
version classes and compares with scoring on the first file alone.

Input: ``--labels`` (one or more gold labels files), the index directory and
the corpus hash file; the index is only read. ``--out`` is the classes file
and ``--out-report`` an optional JSON file with the counts. Run it by hand
with ``uv run``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from citematch.core.constants import (
    DUPLICATE_MAX_CLASS_SIZE,
    DUPLICATE_YEAR_WINDOW,
)
from citematch.core.contracts import KeyScheme, OpenAlexId, VersionClass, Work, WorkKey
from citematch.core.text import normalise_title
from citematch.evaluation.closeness import (
    SameWorkRule,
    is_generic_title,
    is_same_work,
)
from citematch.storage.index_store import (
    find_by_title_key,
    find_by_work_id,
    load_index,
)
from citematch.storage.jsonl import (
    open_atomic_text,
    read_labels,
    write_version_classes,
)
from citematch.storage.openalex import read_corpus_hash


def is_duplicate(
    gold: Work, other: Work, window: int | None = DUPLICATE_YEAR_WINDOW
) -> bool:
    """Tell whether ``other`` is a duplicate record of the ``gold`` work.

    This is the ``EXACT`` rule of ``citematch.evaluation.same_work``: the
    same normalised title and first-author surname, and, if ``window`` is
    set, years at most ``window`` apart.
    """
    return is_same_work(gold, other, SameWorkRule.EXACT, window)


def find_duplicates(
    gold: Work,
    by_title_key: Callable[[str], Sequence[Work]],
    window: int | None = DUPLICATE_YEAR_WINDOW,
) -> list[Work]:
    """Return the duplicates of ``gold``, ordered by work id as delivered.

    ``by_title_key`` maps a normalised title to every work with that title
    (``find_by_title_key`` of the index).
    """
    if not gold.title:
        return []
    key = normalise_title(gold.title)
    if not key:
        return []
    return [w for w in by_title_key(key) if is_duplicate(gold, w, window)]


def build_duplicate_classes(
    gold_ids: Sequence[OpenAlexId],
    by_work_id: Callable[[OpenAlexId], Work | None],
    by_title_key: Callable[[str], Sequence[Work]],
    window: int | None = DUPLICATE_YEAR_WINDOW,
    max_class_size: int = DUPLICATE_MAX_CLASS_SIZE,
) -> tuple[list[VersionClass], dict[str, int]]:
    """Build one class per gold work that has duplicates.

    Returns
    -------
    tuple:
        The classes (gold key, members = duplicates only) in the order of
        ``gold_ids`` without repeats, and the counts ``gold_works``,
        ``missing_in_index``, ``generic_title`` and ``class_too_large`` (the
        guards), ``with_duplicates`` and ``duplicates``.
    """
    classes: list[VersionClass] = []
    counts = {"gold_works": 0, "missing_in_index": 0, "generic_title": 0,
              "class_too_large": 0, "with_duplicates": 0, "duplicates": 0}
    for work_id in dict.fromkeys(gold_ids):
        counts["gold_works"] += 1
        gold = by_work_id(work_id)
        if gold is None:
            counts["missing_in_index"] += 1
            continue
        if gold.title and is_generic_title(gold.title):
            counts["generic_title"] += 1
            continue
        found = find_duplicates(gold, by_title_key, window)
        if len(found) > max_class_size:
            counts["class_too_large"] += 1
        elif found:
            counts["with_duplicates"] += 1
            counts["duplicates"] += len(found)
            classes.append(
                VersionClass(
                    WorkKey(KeyScheme.OPENALEX, work_id),
                    tuple(WorkKey(KeyScheme.OPENALEX, w.work_id) for w in found),
                )
            )
    return classes, counts


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildDuplicateClasses")
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--window", type=int, default=DUPLICATE_YEAR_WINDOW)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--out-report", type=Path, default=None)
    return parser


def main(argv: Sequence[str]) -> int:
    """Read the gold works, look up their duplicates and write the classes.

    Returns
    -------
    int:
        The process exit code: 0 on success.
    """
    args = build_parser().parse_args(argv)
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    gold_ids = [
        OpenAlexId(lab.work_id.value)
        for path in args.labels
        for lab in read_labels(path)
        if lab.work_id.scheme == KeyScheme.OPENALEX
    ]
    classes, counts = build_duplicate_classes(
        gold_ids,
        lambda work_id: find_by_work_id(index, work_id),
        lambda key: find_by_title_key(index, key),
        args.window,
    )
    write_version_classes(args.out, classes)
    counts["window_years"] = -1 if args.window is None else args.window
    print(json.dumps(counts))
    if args.out_report is not None:
        with open_atomic_text(args.out_report) as stream:
            json.dump(counts, stream, indent=2)
            stream.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
