"""Build the sheet for the manual check of 30 dev207 gold labels, by hand.

This tool is not part of the pipeline. The dev207 gold set was built
automatically, so a human checks a random sample of it. The tool draws 30
gold entries with a fixed seed, stratified by publication year of the citing
paper and by the way the gold target was found (``arxiv`` or ``doi``), and
writes a CSV that a spreadsheet opens. For each sampled entry the sheet
shows the raw reference string as it stands in the paper and the gold
OpenAlex work. It shows no pipeline output and no correctness.

Input: the raw gold file, the gold labels and the correction file of
dev207. The label file decides which work is the gold work; where a
correction replaced the work of the raw gold file, the corrected
metadata is shown. The raw gold file of the test set is never read.

Output: the CSV and nothing else. Running the tool twice gives identical
bytes.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

DEFAULT_SEED = 42
DEFAULT_SIZE = 30
OPENALEX_URL = "https://openalex.org/"
COLUMNS = (
    "row",
    "entry_id",
    "stratum",
    "reference_raw",
    "gold_openalex_id",
    "gold_title",
    "gold_authors",
    "gold_year",
    "gold_venue",
    "gold_doi",
    "gold_openalex_url",
    "verdict",
    "correct_openalex_id",
    "note",
)


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read a JSONL file into a list of objects."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Share ``total`` draws over the strata, proportional, largest remainder.

    Ties between equal remainders are broken by the stratum name, so the
    result is deterministic.
    """
    population = sum(sizes.values())
    exact = {name: total * size / population for name, size in sizes.items()}
    shares = {name: int(value) for name, value in exact.items()}
    missing = total - sum(shares.values())
    by_remainder = sorted(sizes, key=lambda name: (-(exact[name] - shares[name]), name))
    for name in by_remainder[:missing]:
        shares[name] += 1
    return shares


def load_gold(
    gold_path: Path, labels_path: Path, corrections_path: Path
) -> dict[str, dict[str, object]]:
    """Return the gold row per entry id, with the corrections applied.

    Raises
    ------
    ValueError:
        Is raised if a label has no row in the raw gold file, or if the
        corrected work of an entry does not match its label.
    """
    raw = {f"{r['paper_id']}#{r['bib_key']}": r for r in read_jsonl(gold_path)}
    corrections = {
        f"{r['paper_id']}#{r['bib_key']}": r for r in read_jsonl(corrections_path)
    }
    gold: dict[str, dict[str, object]] = {}
    for label in read_jsonl(labels_path):
        entry_id = str(label["entry_id"])
        work = label["work_id"]
        assert isinstance(work, dict)
        work_id = str(work["value"])
        if entry_id not in raw:
            raise ValueError(f"label {entry_id} has no row in the raw gold file")
        row = dict(raw[entry_id])
        if entry_id in corrections:
            fix = corrections[entry_id]
            row["gold_openalex_id"] = fix["gold_openalex_id"]
            row["gold_title"] = fix["gold_title"]
            row["gold_authors"] = fix["gold_authors"]
            row["gold_year"] = fix["gold_year"]
            row["gold_venue"] = fix["gold_venue"]
            row["gold_doi"] = fix["gold_doi"]
        if row["gold_openalex_id"] != work_id:
            raise ValueError(f"label and gold file disagree on {entry_id}")
        gold[entry_id] = row
    return gold


def sample_entries(
    gold: dict[str, dict[str, object]], size: int, seed: int
) -> tuple[list[str], dict[str, int]]:
    """Draw ``size`` entry ids, stratified; return them and the draws per stratum."""
    strata: dict[str, list[str]] = defaultdict(list)
    for entry_id in sorted(gold):
        row = gold[entry_id]
        strata[f"{row['year']}/{row['target_source']}"].append(entry_id)
    shares = allocate({name: len(ids) for name, ids in strata.items()}, size)
    rng = random.Random(seed)
    chosen: list[str] = []
    for name in sorted(strata):
        chosen.extend(rng.sample(strata[name], shares[name]))
    # Shuffle so that the sheet order does not reveal the stratum.
    rng.shuffle(chosen)
    return chosen, shares


def write_sheet(
    gold: dict[str, dict[str, object]], chosen: list[str], out_path: Path
) -> None:
    """Write the CSV: the fields to check, then the empty columns to fill in."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COLUMNS)
        for number, entry_id in enumerate(chosen, start=1):
            row = gold[entry_id]
            authors = row["gold_authors"]
            assert isinstance(authors, list)
            work_id = str(row["gold_openalex_id"])
            writer.writerow(
                [
                    number,
                    entry_id,
                    f"{row['year']}/{row['target_source']}",
                    row["bib_entry_raw"],
                    work_id,
                    row["gold_title"],
                    "; ".join(str(a) for a in authors),
                    row["gold_year"],
                    row["gold_venue"],
                    row["gold_doi"],
                    OPENALEX_URL + work_id,
                    "",
                    "",
                    "",
                ]
            )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildGoldCheckSheet")
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--corrections", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the flags, draw the sample and write the sheet."""
    parser = build_parser()
    args = parser.parse_args(argv)
    for path in (args.gold, args.labels, args.corrections):
        if "test89" in str(path) or "gold_test" in str(path):
            parser.error("the test set must not be read")
    gold = load_gold(args.gold, args.labels, args.corrections)
    chosen, shares = sample_entries(gold, args.size, args.seed)
    write_sheet(gold, chosen, args.out)
    for name in sorted(shares):
        print(f"{name}\t{shares[name]}")
    print(f"total\t{len(chosen)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
