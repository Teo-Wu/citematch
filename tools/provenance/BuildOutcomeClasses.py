"""Write the outcome category of every dev207 reference per extractor.

This tool is not part of the pipeline. It writes
``data/dev207/outcome-classes.json``: for each of the 207 gold entries and
each extractor given with ``--run`` one category that says how the reference
ends with title_bm25 retrieval and the guard at 0.7, with a short reason,
the evidence the category rests on and its source. The thesis figure of the
outcomes is drawn from this file.

The categories are assigned in this order; the first that applies wins:

1. ``no_title`` (rule): the entry is in ``data/dev207/no-title.jsonl``, so its
   text carries no title of the cited paper, and it is not scored correct.
2. ``correct`` (rule): the decided work is the gold work or a member of its
   version class or identity bucket (version-aware, the rule of
   ``tools/evaluation/Evaluate.py``).
3. ``container``, ``questionable_label``, ``unlinked_duplicate`` (manual): the
   entry is in ``MANUAL``, the table below, which holds the judgements of
   the dev207 error analysis. They
   are properties of the reference and hold for every extractor.
4. ``extraction_failure`` (rule): the text carries a title, but the
   extraction of this extractor gave none or only a placeholder such as
   "null", or its title leads to a wrong link while another extractor of the
   same file links the reference correctly.

Every entry record carries the flag ``no_title``, true for the entries of the
no-title list. A no-title entry that is scored correct (the bibliographic
lookup links references without a title) is category ``correct``, so the flag
shows how it was linked; a no-title entry that is not correct stays
``no_title``. An entry that none of the categories covers stops the tool, and
so does a manual entry that is scored correct: that means that a run or the
table changed and that the table must be read again. Running the tool twice
gives identical bytes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from citematch.core.constants import PLACEHOLDER_TITLES
from citematch.core.contracts import (
    Decision,
    EntryId,
    Extraction,
    ExtractStatus,
    InvariantError,
    RetrievalResult,
)
from citematch.core.text import tokenise
from citematch.evaluation.scoring import (
    Judge,
    rank_entries,
    read_alias_map,
    read_scoring_buckets,
)
from citematch.storage.jsonl import (
    read_decisions,
    read_extractions,
    read_labels,
    read_retrievals,
    read_version_classes,
)

# The order of the categories in the output counts.
CATEGORIES = (
    "correct",
    "no_title",
    "container",
    "unlinked_duplicate",
    "questionable_label",
    "extraction_failure",
)
LOG = "dev207-error-analysis"


@dataclass(frozen=True)
class Judgement:
    """A category given by hand, with its reason and the log section."""

    category: str
    reason: str
    section: str


# The judgements by hand, copied from section 4.1 of the run report named in
# ``LOG``. They were made on the Llama-3.3-70B results of that run and say
# something about the reference text or the OpenAlex records, not about the
# extractor, so they hold for the Gemma run as well.
MANUAL = {
    "quant-ph/0504177#1028a3e0fd1c73c900f64a2f8e7a012f5d567cae": Judgement(
        "container",
        "The reference names the SPIE proceedings volume, not the paper.",
        "4.1 B",
    ),
    "quant-ph/0505114#ad705c2f09e82eeafcf50402449fc124abfebbaa": Judgement(
        "container",
        "Several references are merged; the title is Schleich's book.",
        "4.1 B",
    ),
    "quant-ph/0506199#c4648a1b4737ef1e228b293194b4b0b068b5d2be": Judgement(
        "container",
        "The reference names the book the paper was to appear in.",
        "4.1 B",
    ),
    "1207.1653#4a728ffb0411c888372871d3a70ae001c929d1c7": Judgement(
        "container",
        "The reference names lecture notes, not the paper.",
        "4.1 B",
    ),
    "1808.01154#e92344437534aea6699812fa65d1e19416a54233": Judgement(
        "container",
        "The reference names the proceedings volume, not the paper.",
        "4.1 B",
    ),
    "1206.5684#cdb11ac389e7b1176000395de8759e0796b2687c": Judgement(
        "questionable_label",
        "The reference names a book chapter but appends the arXiv id of"
        " another paper, which became the gold.",
        "4.1 C",
    ),
    "1210.8171#59c259a1b807495dd2c7418d02b6ac3646858767": Judgement(
        "unlinked_duplicate",
        "The answer is a copy of the cited paper in another journal record.",
        "4.1 D",
    ),
    "1807.11309#46cf26238fc191de3b1fd03efb8ad6ba187e9a9b": Judgement(
        "unlinked_duplicate",
        "The answer is a copy of the cited paper without identifiers.",
        "4.1 D",
    ),
    "2201.02247#64797f44fac074120ace0f633d7b7ea604ceee73": Judgement(
        "unlinked_duplicate",
        "The answer is the Research Square v1 of the cited paper under its"
        " earlier title.",
        "4.1 D",
    ),
    "2207.05805#7f01cc3d7187c0fb1bf719d4adc2d45e681e8f1b": Judgement(
        "unlinked_duplicate",
        "The answer is a copy of the cited paper without identifiers.",
        "4.1 D",
    ),
}


def read_all[R](paths: Sequence[Path], read: Callable[[Path], Sequence[R]]) -> list[R]:
    """Read and concatenate the records of several JSONL files."""
    return [record for path in paths for record in read(path)]


def by_entry[R: (Decision, RetrievalResult, Extraction)](
    records: Sequence[R],
) -> dict[EntryId, R]:
    """Index records by entry id.

    Raises
    ------
    InvariantError:
        If an entry has two records.
    """
    indexed: dict[EntryId, R] = {}
    for record in records:
        if indexed.setdefault(record.entry_id, record) is not record:
            raise InvariantError(f"entry {record.entry_id} has two records")
    return indexed


def has_usable_title(extraction: Extraction | None) -> bool:
    """Return whether the extraction gave a title that is no placeholder."""
    if extraction is None or extraction.status is not ExtractStatus.OK:
        return False
    if extraction.title is None:
        return False
    return " ".join(tokenise(extraction.title)) not in PLACEHOLDER_TITLES


def classify(
    judge: Judge,
    results: dict[EntryId, Decision],
    retrievals: Sequence[RetrievalResult],
    extractions: dict[EntryId, Extraction],
    no_title: dict[EntryId, str],
    correct_elsewhere: set[EntryId],
) -> list[dict[str, object]]:
    """Return one record per gold entry, in the order of the entry ids.

    Parameters
    ----------
    judge:
        The scoring rule.
    results:
        The decision of the configuration per entry.
    retrievals:
        The retrievals of the configuration, for the rank of the gold work.
    extractions:
        The extraction of the configuration per entry.
    no_title:
        The reason of every entry whose text carries no title.
    correct_elsewhere:
        The entries that another extractor links correctly.

    Returns
    -------
    list[dict[str, object]]:
        Records with ``entry_id``, ``category``, ``reason``, ``evidence``
        and ``source``.

    Raises
    ------
    InvariantError:
        If a manual or no-title id is no gold entry, a manual entry is
        correct, or an entry fits no category.
    """
    if not (MANUAL.keys() | no_title.keys()) <= judge.gold.keys():
        raise InvariantError("a manual or no-title id is not a gold entry")
    rows = rank_entries(sorted(judge.gold), retrievals, judge)
    ranks = {row.entry_id: row.rank_version for row in rows}
    records: list[dict[str, object]] = []
    for entry_id in sorted(judge.gold):
        result = results.get(entry_id)
        extraction = extractions.get(entry_id)
        work_id = None if result is None else result.work_id
        strict = version = False
        if work_id is not None:
            strict, version = judge.judge(entry_id, work_id)
        relation = "gold_bucket" if strict else "version_class" if version else None
        evidence = {
            "status": None if result is None else result.status.value,
            "work_id": None if work_id is None else work_id.value,
            "gold_work_id": judge.gold[entry_id].value,
            "relation": relation,
            "gold_rank": ranks[entry_id],
            "extract_status": None if extraction is None else extraction.status.value,
            "extracted_title": None if extraction is None else extraction.title,
        }
        if entry_id in no_title and not version:
            category = "no_title"
            reason = f"The text carries no title ({no_title[entry_id]})."
            source = "rule: listed in data/dev207/no-title.jsonl"
        elif version:
            if entry_id in MANUAL:
                raise InvariantError(f"manual entry {entry_id} is correct")
            category = "correct"
            reason = (
                "The decided work is the gold work."
                if strict
                else "The decided work is a version of the gold work."
            )
            if entry_id in no_title:
                reason += " The text carries no title, so it was found without one."
            source = "rule: version-aware scoring of tools/evaluation/Evaluate.py"
        elif judgement := MANUAL.get(entry_id):
            category = judgement.category
            reason = judgement.reason
            source = f"manual: {LOG}, section {judgement.section}"
        elif not has_usable_title(extraction):
            category = "extraction_failure"
            reason = "The text carries a title, but the extraction gave none."
            source = "rule: titled text, no usable extracted title"
        elif entry_id in correct_elsewhere:
            category = "extraction_failure"
            reason = (
                "The extracted title leads to a wrong link, but another"
                " extractor links the same reference correctly."
            )
            source = "rule: titled text, correct with another extractor"
        else:
            raise InvariantError(f"entry {entry_id} fits no category")
        records.append(
            {
                "entry_id": entry_id,
                "no_title": entry_id in no_title,
                "category": category,
                "reason": reason,
                "evidence": evidence,
                "source": source,
            }
        )
    return records


def first_files(roots: Sequence[Path], *patterns: str) -> list[Path]:
    """Return the files of the first root that holds any file of a pattern.

    Raises
    ------
    InvariantError:
        If no root holds a file of any pattern.
    """
    for root in roots:
        for pattern in patterns:
            if paths := sorted(root.glob(pattern)):
                return paths
    raise InvariantError(f"no file of {patterns} under {roots}")


def parse_run(text: str) -> tuple[str, tuple[Path, ...]]:
    """Parse ``NAME=DIR[:DIR...]`` into the extractor name and its roots."""
    name, _, roots = text.partition("=")
    if not name or not roots:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR[:DIR...], got {text}")
    return name, tuple(Path(root) for root in roots.split(":"))


@dataclass(frozen=True)
class RunFiles:
    """The decisions, retrievals and extractions of one extractor."""

    results: dict[EntryId, Decision]
    retrievals: list[RetrievalResult]
    extractions: dict[EntryId, Extraction]


def read_run(roots: Sequence[Path], retrieval: str) -> RunFiles:
    """Read the files of one extractor.

    Each kind of file is taken from the first root that holds it, so an
    overlay record listed first replaces the decisions of the run after it.
    """
    decisions = f"{retrieval}/*/*/decisions.jsonl"
    retrieve = f"{retrieval}/*/*/retrievals.jsonl"
    extract = "extract/*/*/extractions.jsonl"
    return RunFiles(
        by_entry(read_all(first_files(roots, decisions), read_decisions)),
        read_all(first_files(roots, retrieve), read_retrievals),
        by_entry(read_all(first_files(roots, extract), read_extractions)),
    )


def correct_entries(judge: Judge, results: dict[EntryId, Decision]) -> set[EntryId]:
    """Return the entries whose decided work is right (version-aware)."""
    return {
        entry_id
        for entry_id, result in results.items()
        if result.work_id is not None and judge.judge(entry_id, result.work_id)[1]
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildOutcomeClasses", description=__doc__)
    parser.add_argument("--run", type=parse_run, action="append", required=True)
    parser.add_argument("--retrieval", default="title_bm25")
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
    parser.add_argument("--no-title", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Classify every gold entry per extractor and write the JSON file.

    Returns
    -------
    int:
        The process exit code.
    """
    args = build_parser().parse_args(argv)
    runs: dict[str, tuple[Path, ...]] = dict(args.run)
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    judge = Judge(
        read_labels(args.labels),
        read_version_classes(args.classes),
        scoring.buckets,
        read_alias_map(args.alias_map) if args.alias_map else None,
        scoring.version_groups,
    )
    no_title = {
        EntryId(record["entry_id"]): record["reason"]
        for record in map(json.loads, args.no_title.read_text("utf-8").splitlines())
    }
    files = {
        name: read_run(roots, args.retrieval) for name, roots in runs.items()
    }
    correct = {name: correct_entries(judge, run.results) for name, run in files.items()}
    per_run = {}
    for name, run in files.items():
        others = set().union(
            *(hits for other, hits in correct.items() if other != name)
        )
        per_run[name] = classify(
            judge, run.results, run.retrievals, run.extractions, no_title, others
        )
    counts = {}
    for name, records in per_run.items():
        counted = Counter(str(record["category"]) for record in records)
        counts[name] = {category: counted[category] for category in CATEGORIES}
    entries = [
        {
            "entry_id": entry_id,
            "extractors": {
                name: {
                    key: value for key, value in records[i].items() if key != "entry_id"
                }
                for name, records in per_run.items()
            },
        }
        for i, entry_id in enumerate(sorted(judge.gold))
    ]
    document: dict[str, object] = {
        "configuration": {
            "runs": {
                name: [root.as_posix() for root in roots]
                for name, roots in runs.items()
            },
            "retrieval": args.retrieval,
            "buckets": Path(args.buckets).as_posix(),
        },
        "total": len(entries),
        "counts": counts,
        "entries": entries,
    }
    if scoring.version_groups_sha256 is not None:
        document["version_groups_sha256"] = scoring.version_groups_sha256
    text = json.dumps(document, indent=1, ensure_ascii=False) + "\n"
    args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
