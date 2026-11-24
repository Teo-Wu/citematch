"""Build the blinded input for an independent second judge of version classes.

This tool is not part of the pipeline. The version-class verdicts of dev207
were given by one judge. To check them, a second judge decides every pair
again without seeing the first verdict. The tool reads the verdict file,
forms one pair per distinct (gold work, candidate work), looks up the
metadata of both works in the local full-OpenAlex index (no network; a work
missing there is described from the raw gold file), and
writes the pairs in a seeded random order.

The two works of a pair are shown as ``work_a`` and ``work_b``. Which one is
the gold work is drawn at random per pair, so the side carries no hint. The
input holds only the pair id and the metadata (title, authors, year, venue,
DOI, arXiv id). The type of a work is not part of the index and is not
given. The input holds no verdict, rationale, reviewer, kind, confidence or
provenance of the first judge.

Output: ``input.jsonl`` for the second judge and ``key.jsonl`` with the
old verdicts per pair id, for the later comparison only. Running the tool
twice gives identical bytes.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from citematch.core.constants import ARXIV_DOI_ID_PREFIX
from citematch.core.contracts import OpenAlexId, Work
from citematch.storage.index_store import find_by_work_id, load_index
from citematch.storage.openalex import read_corpus_hash

DEFAULT_SEED = 42
OPENALEX_PREFIX = "openalex:"


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read a JSONL file into a list of objects."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def collect_pairs(
    rows: list[dict[str, object]],
) -> dict[tuple[str, str], list[str]]:
    """Return the old verdicts per distinct (gold, candidate) pair, in file order."""
    pairs: dict[tuple[str, str], list[str]] = {}
    for row in rows:
        gold = str(row["gold"])
        verdicts = row["verdicts"]
        assert isinstance(verdicts, list)
        for entry in verdicts:
            pair = (gold, str(entry["candidate"]))
            pairs.setdefault(pair, []).append(str(entry["verdict"]))
    return pairs


def read_gold_fallback(path: Path) -> dict[str, dict[str, object]]:
    """Return the metadata of the gold works from the raw gold file.

    A gold work that the index does not hold (OpenAlex merged or removed it
    after the gold file was built) is described from this file instead.
    """
    fallback: dict[str, dict[str, object]] = {}
    for row in read_jsonl(path):
        title = row.get("gold_title")
        doi = row.get("gold_doi") or None
        arxiv_id = None
        if isinstance(doi, str) and doi.lower().startswith(ARXIV_DOI_ID_PREFIX):
            arxiv_id = doi[len(ARXIV_DOI_ID_PREFIX) :]
        fallback[OPENALEX_PREFIX + str(row["gold_openalex_id"])] = {
            "title": " ".join(str(title).replace("\\n", " ").split()),
            "authors": row.get("gold_authors"),
            "year": row.get("gold_year"),
            "venue": row.get("gold_venue"),
            "doi": doi,
            "arxiv_id": arxiv_id,
        }
    return fallback


def describe(
    work_id: str,
    work: Work | None,
    fallback: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Return the metadata of one work as shown to the judge."""
    description: dict[str, object] = {"openalex_id": work_id}
    if work is None:
        if work_id not in fallback:
            raise ValueError(f"no metadata for {work_id} in index or gold file")
        description.update(fallback[work_id])
        return description
    description.update(
        {
            "title": work.title,
            "authors": list(work.authors) if work.authors is not None else None,
            "year": work.year,
            "venue": work.venue,
            "doi": work.doi,
            "arxiv_id": work.arxiv_id,
        }
    )
    return description


def build(
    pairs: dict[tuple[str, str], list[str]],
    lookup: dict[str, Work | None],
    fallback: dict[str, dict[str, object]],
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Return the input rows and the key rows, shuffled with ``seed``."""
    order = sorted(pairs)
    rng = random.Random(seed)
    rng.shuffle(order)
    inputs: list[dict[str, object]] = []
    keys: list[dict[str, object]] = []
    for number, (gold, candidate) in enumerate(order, start=1):
        pair_id = f"P{number:03d}"
        gold_first = rng.random() < 0.5
        first, second = (gold, candidate) if gold_first else (candidate, gold)
        inputs.append(
            {
                "pair_id": pair_id,
                "work_a": describe(first, lookup[first], fallback),
                "work_b": describe(second, lookup[second], fallback),
            }
        )
        old = pairs[(gold, candidate)]
        keys.append(
            {
                "pair_id": pair_id,
                "gold": gold,
                "candidate": candidate,
                "work_a_is_gold": gold_first,
                "old_verdict": old[0] if len(set(old)) == 1 else "conflict",
                "old_verdicts": old,
            }
        )
    return inputs, keys


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write the rows as JSONL, one object per line."""
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(prog="BuildRejudgeInput")
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--gold-source", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the flags, look the works up and write both files."""
    parser = build_parser()
    args = parser.parse_args(argv)
    for path in (args.verdicts, args.gold_source, args.index_dir, args.out_dir):
        if "test89" in str(path) or "gold_test" in str(path):
            parser.error("the test set must not be read")
    pairs = collect_pairs(read_jsonl(args.verdicts))
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    # Pair keys carry the "openalex:" prefix; the index does not.
    ids = sorted({work_id for pair in pairs for work_id in pair})
    lookup = {
        work_id: find_by_work_id(
            index, OpenAlexId(work_id.removeprefix(OPENALEX_PREFIX))
        )
        for work_id in ids
    }
    inputs, keys = build(pairs, lookup, read_gold_fallback(args.gold_source), args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "input.jsonl", inputs)
    write_jsonl(args.out_dir / "key.jsonl", keys)
    print(f"pairs\t{len(inputs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
