"""Merge the verdicts of automated judges into the review sheet of the adjudicator.

This tool is not part of the pipeline. It reads the blind adjudication sheet
written by ``BuildAdjudicationSheet.py`` and the filled copies of two or more
judges, and writes one review sheet in which the human adjudicator gives the
final verdict of every pair. The rules are those of the test89
test-set protocol (the test-set protocol, section 4.5).

The review sheet holds every pair with the metadata columns of the sheet, the
columns of each judge prefixed with the judge's name (for example
``judgeA_verdict``), a ``flag`` and empty columns ``final_verdict``,
``final_kind`` and ``final_note``. The flag is ``disagree`` if the judges give
different verdicts, else ``unsure`` if they agree on ``unsure``, else
``agree``. The rows are ordered with the flagged pairs (``disagree`` and
``unsure``) first and by pair id inside each part. A judge file whose
metadata differs from the sheet in any cell is refused. Running the tool
twice gives identical bytes.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Columns of the adjudication sheet that are filled later and not metadata.
OPEN_PREFIXES = ("agent_", "final_")
FINAL_COLUMNS = ("final_verdict", "final_kind", "final_note")
FLAGGED = ("disagree", "unsure")


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a CSV file into its header and its rows."""
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def parse_judge(text: str) -> tuple[str, Path]:
    """Split a ``NAME=PATH`` argument into the judge name and its file."""
    name, separator, path = text.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text!r}")
    return name, Path(path)


def flag(verdicts: list[str]) -> str:
    """Return ``disagree``, ``unsure`` or ``agree`` for the verdicts of one pair."""
    if len(set(verdicts)) > 1:
        return "disagree"
    if verdicts[0] == "unsure":
        return "unsure"
    return "agree"


def merge(
    metadata: list[str],
    sheet: list[dict[str, str]],
    judges: list[tuple[str, list[str], list[dict[str, str]]]],
) -> tuple[list[str], list[dict[str, str]]]:
    """Return the header and the ordered rows of the review sheet.

    Raises
    ------
    ValueError:
        If a judge file lacks a pair, holds an unknown pair or changed the
        metadata of a pair.
    """
    by_judge: list[tuple[str, list[str], dict[str, dict[str, str]]]] = []
    for name, header, rows in judges:
        by_pair = {row["pair_id"]: row for row in rows}
        if sorted(by_pair) != sorted(row["pair_id"] for row in sheet):
            raise ValueError(
                f"judge {name} does not hold exactly the pairs of the sheet"
            )
        if "verdict" not in header:
            raise ValueError(f"judge {name} has no verdict column")
        extra = [column for column in header if column not in metadata]
        by_judge.append((name, extra, by_pair))
    columns = list(metadata)
    for name, extra, _ in by_judge:
        columns += [f"{name}_{column}" for column in extra]
    columns += ["flag", *FINAL_COLUMNS]
    review: list[dict[str, str]] = []
    for pair in sheet:
        pair_id = pair["pair_id"]
        row = {column: pair[column] for column in metadata}
        verdicts: list[str] = []
        for name, extra, by_pair in by_judge:
            judged = by_pair[pair_id]
            changed = [column for column in metadata if judged[column] != pair[column]]
            if changed:
                raise ValueError(f"judge {name} changed {changed} of {pair_id}")
            row.update({f"{name}_{column}": judged[column] for column in extra})
            verdicts.append(judged["verdict"])
        row["flag"] = flag(verdicts)
        row.update({column: "" for column in FINAL_COLUMNS})
        review.append(row)
    review.sort(key=lambda row: (row["flag"] not in FLAGGED, row["pair_id"]))
    return columns, review


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(prog="BuildReviewSheet")
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument(
        "--judge",
        type=parse_judge,
        action="append",
        required=True,
        help="NAME=PATH of one filled judge file; give at least two",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the flags, merge the judge files and write the review sheet."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(args.judge) < 2:
        parser.error("give at least two judges")
    header, sheet = read_csv(args.sheet)
    metadata = [c for c in header if not c.startswith(OPEN_PREFIXES)]
    judges = [(name, *read_csv(path)) for name, path in args.judge]
    columns, review = merge(metadata, sheet, judges)
    with args.out.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(review)
    counts = {name: sum(row["flag"] == name for row in review) for name in FLAGGED}
    print(f"pairs\t{len(review)}")
    for name, count in counts.items():
        print(f"{name}\t{count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
