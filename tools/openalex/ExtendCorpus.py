"""Add the works that a benchmark refers to from a full index to an OpenAlex subset.

This script is a by-hand tool for the development benchmark and is not a
Snakemake rule. The identity buckets of
``tools/openalex-subset/BuildIdentityBuckets.py`` are built from a corpus file
and only know the works in it. When the pipeline runs against a full index
instead of the OpenAlex subset, the decision can pick a work that is not in the
subset, for example a second OpenAlex record of the gold work that carries the
same DOI. Without its DOI and arXiv id, such a work stays a singleton bucket
and is scored as wrong.

This tool writes a new corpus file: every work of the subset, followed by every
work outside the subset that a retrieval returned as a candidate (with the
record the retrieval file holds), and then every OpenAlex work outside the
subset that is named by a prediction, a gold label or a version class member,
read from the full index with its stored record. The candidates are needed
to measure the recall of the retrieval with the same buckets. Building the
buckets from this file links those works by their identifiers like the subset
works. Works that the index does not contain are reported and skipped;
they stay singletons, as before.

The subset and the index must come from the same OpenAlex release. The
buckets link works by the DOI and arXiv id of the record in the corpus file,
and the frozen subset keeps the records of its own release: an old preprint
record that the index has since folded into its journal version would link
to that version implicitly and bypass the explicit alias map of the scoring
tools. The tool therefore compares every subset work with its record in the
index and fails with ``InvariantError`` if a work is missing or carries other
identifiers. With ``--from-index`` the subset works are instead read from the
index, works the index lacks are dropped and reported, and the corpus file
holds records of the index only; use it for a run on a newer release.

The extended buckets depend on the predictions of the run they are built for,
so they must be built after the run and before the evaluation. Only works
that the run returned or that the gold names are added, never other works of
the index, so a duplicate that the run never returned plays no part.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import (
    InvariantError,
    OpenAlexId,
    TantivyIndex,
    Work,
    WorkKey,
)
from citematch.evaluation.keys import collect_openalex_ids
from citematch.storage.index_store import find_by_work_id, load_index
from citematch.storage.jsonl import (
    open_atomic_text,
    read_decisions,
    read_labels,
    read_retrievals,
    read_version_classes,
)
from citematch.storage.openalex import read_corpus_hash, read_openalex
from citematch.storage.records import work_to_dict


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="ExtendCorpus")
    parser.add_argument("--corpus", type=Path, required=True, help="the subset")
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, nargs="+", required=True)
    parser.add_argument("--retrievals", type=Path, nargs="*", default=[])
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--from-index",
        action="store_true",
        help="take the records of the subset works from the index (newer release)",
    )
    return parser


def find_release_mismatches(
    subset: Sequence[Work], index: TantivyIndex
) -> tuple[list[Work], list[OpenAlexId]]:
    """Compare the subset works with their records in the index.

    Returns
    -------
    tuple[list[Work], list[OpenAlexId]]:
        The index record of every subset work that carries other identifiers
        (DOI or arXiv id) than the subset record, and the ids of the subset
        works that the index lacks.
    """
    changed: list[Work] = []
    absent: list[OpenAlexId] = []
    for work in subset:
        found = find_by_work_id(index, work.work_id)
        if found is None:
            absent.append(work.work_id)
        elif (found.doi, found.arxiv_id) != (work.doi, work.arxiv_id):
            changed.append(found)
    return changed, absent


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, write the extended corpus and print a summary.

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
    subset = list(read_openalex(args.corpus))
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    changed, absent = find_release_mismatches(subset, index)
    if args.from_index:
        replaced = {work.work_id: work for work in changed}
        dropped = set(absent)
        subset = [
            replaced.get(w.work_id, w) for w in subset if w.work_id not in dropped
        ]
        print(
            f"from the index: {len(replaced)} subset works replaced, "
            f"{len(dropped)} dropped",
            file=sys.stderr,
        )
    elif changed or absent:
        raise InvariantError(
            f"the subset and the index are of different releases: {len(absent)} "
            f"subset works are not in the index and {len(changed)} carry other "
            "identifiers; use --from-index"
        )
    in_subset = {work.work_id for work in subset}
    candidates: dict[OpenAlexId, Work] = {}
    for path in args.retrievals:
        for retrieval in read_retrievals(path):
            for candidate in retrieval.candidates:
                work = candidate.work
                if work.work_id not in in_subset:
                    candidates.setdefault(work.work_id, work)
    known = in_subset | set(candidates)
    keys: list[WorkKey] = []
    for path in args.decisions:
        keys += [r.work_id for r in read_decisions(path) if r.work_id is not None]
    keys += [label.work_id for label in read_labels(args.labels)]
    for version_class in read_version_classes(args.classes):
        keys += [version_class.gold, *version_class.members]
    wanted = [i for i in collect_openalex_ids(keys) if i not in known]
    added: list[Work] = list(candidates.values())
    missing: list[OpenAlexId] = []
    for work_id in wanted:
        found = find_by_work_id(index, work_id)
        if found is None:
            missing.append(work_id)
        else:
            added.append(found)
    with open_atomic_text(args.out) as stream:
        for work in [*subset, *added]:
            stream.write(json.dumps(work_to_dict(work), ensure_ascii=False))
            stream.write("\n")
    print(
        f"subset {len(subset)}, candidates outside the subset {len(candidates)}, "
        f"other referenced works outside the subset {len(wanted)}, "
        f"added {len(added)}, not in the index {len(missing)}",
        file=sys.stderr,
    )
    for work_id in missing:
        print(f"not in the index: {work_id}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
