"""Build the blind adjudication sheet of the candidates that benchmark runs proposed.

This tool is not part of the pipeline. After the runs of a benchmark have
finished, every work that a run decided on and the first ``--top-k``
candidates of every stored candidate list are pooled per entry and paired
with the gold work of that entry. Judges then decide per pair whether the two
works are the same work (version classes, pooling after Buckley et al. 2007).
The rules are those of the test89 test-set protocol
(the test-set protocol, section 4.5).

The sheet is blind. It shows only a pair id, a group id (one group per gold
work, so that pairs with the same gold work are next to each other) and the
metadata of the two works (title, authors, year, venue, DOI, arXiv id), read
from the local full-OpenAlex index. The side of the gold work is drawn at
random per pair. The sheet shows no run, rank, score, status, reference text
or OpenAlex id. A pair of the gold work with itself is left out, because it
would reveal the gold work. The groups and the pairs inside a group are
shuffled with ``--seed``.

Output: the sheet ``sheet.csv`` in ``--out-dir`` and the key file
``--key-out``. The sheet has empty columns for an automated pre-pass
(``agent_verdict``, ``agent_kind``, ``agent_note``) and for the final verdict
of the human adjudicator, who reviews the pre-pass (``final_verdict``,
``final_kind``, ``final_note``). The key file holds, per pair id, the gold
work, the candidate, the side of the gold work and which run proposed the
candidate at which rank. It must not be shown to anyone who judges, so it is
written to its own path. Running the tool twice gives identical bytes.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

from citematch.core.constants import ARXIV_DOI_ID_PREFIX
from citematch.core.contracts import OpenAlexId, Work
from citematch.storage.index_store import find_by_work_id, load_index
from citematch.storage.openalex import read_corpus_hash

DEFAULT_SEED = 42
DEFAULT_TOP_K = 5
FIELDS = ("title", "authors", "year", "venue", "doi", "arxiv_id")
JUDGE_COLUMNS = (
    "agent_verdict",
    "agent_kind",
    "agent_note",
    "final_verdict",
    "final_kind",
    "final_note",
)

# Metadata of one work as shown to a judge, keyed by field name.
Description = dict[str, str | int | list[str] | None]


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read a JSONL file into a list of objects."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_gold(labels: Path) -> dict[str, str]:
    """Return the OpenAlex id of the gold work per entry id."""
    gold: dict[str, str] = {}
    for row in read_jsonl(labels):
        work_id = row["work_id"]
        assert isinstance(work_id, dict)
        if work_id["scheme"] != "openalex":
            raise ValueError(f"label of {row['entry_id']} is not an OpenAlex id")
        gold[str(row["entry_id"])] = str(work_id["value"])
    return gold


def parse_run(text: str) -> tuple[str, Path]:
    """Split a ``NAME=DIR`` argument into the run name and its match directory."""
    name, separator, directory = text.partition("=")
    if not separator or not name or not directory:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR, got {text!r}")
    return name, Path(directory)


def collect_pool(
    runs: list[tuple[str, Path]],
    gold: dict[str, str],
    top_k: int,
) -> dict[tuple[str, str], list[dict[str, object]]]:
    """Return the proposals per pair of gold work and candidate.

    For every result row of every run, the decided work (rank ``None``) and
    the first ``top_k`` candidates of the stored list (rank 1 to ``top_k``, in
    stored order, ties at the cut not extended) are pooled. A candidate equal
    to the gold work of its entry is left out.

    Raises
    ------
    ValueError:
        If a run holds an entry that has no gold label.
    """
    pool: dict[tuple[str, str], list[dict[str, object]]] = {}
    for name, directory in runs:
        files = sorted(directory.glob("*/*/decisions.jsonl"))
        if not files:
            raise ValueError(f"no decisions.jsonl under {directory}")
        for path in files:
            for row in read_jsonl(path):
                entry_id = str(row["entry_id"])
                if entry_id not in gold:
                    raise ValueError(f"{entry_id} of run {name} has no gold label")
                proposals: list[tuple[str, int | None]] = []
                decided = row.get("work_id")
                if isinstance(decided, dict):
                    proposals.append((str(decided["value"]), None))
                summary = row["candidate_summary"]
                assert isinstance(summary, list)
                for position, candidate in enumerate(summary[:top_k], start=1):
                    proposals.append((str(candidate["work_id"]), position))
                for work_id, rank in proposals:
                    if work_id == gold[entry_id]:
                        continue
                    pool.setdefault((gold[entry_id], work_id), []).append(
                        {"run": name, "entry_id": entry_id, "rank": rank}
                    )
    return pool


def read_gold_fallback(path: Path) -> dict[str, Description]:
    """Return the metadata of the gold works from the raw gold file.

    A gold work that the index does not hold (OpenAlex merged or removed it
    after the gold file was built) is described from this file instead.
    """
    fallback: dict[str, Description] = {}
    for row in read_jsonl(path):
        title = row.get("gold_title")
        doi = row.get("gold_doi") or None
        arxiv_id = None
        if isinstance(doi, str) and doi.lower().startswith(ARXIV_DOI_ID_PREFIX):
            arxiv_id = doi[len(ARXIV_DOI_ID_PREFIX) :]
        authors = row.get("gold_authors")
        year = row.get("gold_year")
        venue = row.get("gold_venue")
        fallback[str(row["gold_openalex_id"])] = {
            "title": " ".join(str(title).replace("\\n", " ").split()),
            "authors": (
                [str(a) for a in authors] if isinstance(authors, list) else None
            ),
            "year": year if isinstance(year, int) else None,
            "venue": str(venue) if venue else None,
            "doi": str(doi) if doi else None,
            "arxiv_id": arxiv_id,
        }
    return fallback


def describe(
    work_id: str, work: Work | None, fallback: dict[str, Description]
) -> Description:
    """Return the metadata of one work as shown to a judge.

    Raises
    ------
    ValueError:
        If the work is neither in the index nor in the gold file.
    """
    if work is None:
        if work_id not in fallback:
            raise ValueError(f"no metadata for {work_id} in index or gold file")
        return fallback[work_id]
    return {
        "title": work.title,
        "authors": list(work.authors) if work.authors is not None else None,
        "year": work.year,
        "venue": work.venue,
        "doi": work.doi,
        "arxiv_id": work.arxiv_id,
    }


def cell(value: str | int | list[str] | None) -> str:
    """Return one metadata value as a CSV cell; authors are joined by "; "."""
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(value)
    return str(value)


def build(
    pool: dict[tuple[str, str], list[dict[str, object]]],
    describe_work: dict[str, Description],
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    """Return the sheet rows and the key rows, shuffled with ``seed``.

    The gold works are shuffled first, then the candidates of each gold work;
    the pair ids follow that order.
    """
    rng = random.Random(seed)
    golds = sorted({gold for gold, _ in pool})
    rng.shuffle(golds)
    sheet: list[dict[str, str]] = []
    keys: list[dict[str, object]] = []
    number = 0
    for group_number, gold in enumerate(golds, start=1):
        group_id = f"G{group_number:02d}"
        candidates = sorted(candidate for g, candidate in pool if g == gold)
        rng.shuffle(candidates)
        for candidate in candidates:
            number += 1
            pair_id = f"P{number:03d}"
            gold_first = rng.random() < 0.5
            first, second = (gold, candidate) if gold_first else (candidate, gold)
            row = {"pair_id": pair_id, "group": group_id}
            for side, work_id in (("a", first), ("b", second)):
                for field in FIELDS:
                    row[f"{side}_{field}"] = cell(describe_work[work_id][field])
            row.update({column: "" for column in JUDGE_COLUMNS})
            sheet.append(row)
            keys.append(
                {
                    "pair_id": pair_id,
                    "group": group_id,
                    "gold": gold,
                    "candidate": candidate,
                    "work_a_is_gold": gold_first,
                    "proposed_by": pool[(gold, candidate)],
                }
            )
    return sheet, keys


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(prog="BuildAdjudicationSheet")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--gold-source", type=Path, required=True)
    parser.add_argument(
        "--run",
        type=parse_run,
        action="append",
        required=True,
        help="NAME=DIR with DIR the tag directory of one run (holds decisions.jsonl)",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--key-out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the flags, pool the candidates and write the sheet and the key."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.key_out.resolve().parent == args.out_dir.resolve():
        parser.error("the key file must not be written next to the sheet")
    gold = read_gold(args.labels)
    pool = collect_pool(args.run, gold, args.top_k)
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    fallback = read_gold_fallback(args.gold_source)
    ids = sorted({work_id for pair in pool for work_id in pair})
    describe_work = {
        work_id: describe(
            work_id, find_by_work_id(index, OpenAlexId(work_id)), fallback
        )
        for work_id in ids
    }
    sheet, keys = build(pool, describe_work, args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["pair_id", "group"]
    columns += [f"{side}_{field}" for side in ("a", "b") for field in FIELDS]
    columns += list(JUDGE_COLUMNS)
    with (args.out_dir / "sheet.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sheet)
    args.key_out.parent.mkdir(parents=True, exist_ok=True)
    with args.key_out.open("w", encoding="utf-8") as out:
        for key in keys:
            out.write(json.dumps(key, ensure_ascii=False) + "\n")
    print(f"pairs\t{len(sheet)}")
    print(f"groups\t{len({row['group'] for row in sheet})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
