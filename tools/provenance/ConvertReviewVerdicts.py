"""Turn the author's final verdicts of a review sheet into a version-class verdict file.

This tool is not part of the pipeline. It reads the review sheet in which the
author gave the final verdict of every pair (``final_verdict``,
``final_kind``, ``final_note``), the key file of ``BuildAdjudicationSheet.py``
that maps a pair id to its gold work and candidate, and the gold labels. It
writes one line per gold work in the verdict format of dev207
(``data/dev207/gold/source/version_classes_v0v1.jsonl``): the gold work, the
members of its version class and the verdicts. The members are the gold work
and every candidate with the final verdict ``same_work``. A final ``unsure``
is not a member, as on dev207 (the rule frozen in section 15 of
the test-set protocol); ``--unsure-is-member`` makes it a member, for
the post-hoc sensitivity analysis only. Gold works without any pair get a
line with only themselves as member. ``tools/provenance/ConvertLegacyVersionClasses.py``
turns the output into ``version_classes.jsonl``. Running the tool twice gives
identical bytes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

OPENALEX_PREFIX = "openalex:"
VERDICTS = ("same_work", "different_work", "unsure")
KINDS = ("preprint_journal", "conference_version", "duplicate_record", "retitled")
REVIEWER = "author"


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read a JSONL file into a list of objects."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_review(path: Path) -> dict[str, dict[str, str]]:
    """Return the rows of the review sheet per pair id.

    The sheet may start with a byte order mark (a spreadsheet program writes
    one), which ``utf-8-sig`` drops.

    Raises
    ------
    ValueError:
        If a final verdict or kind is outside the vocabulary.
    """
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = {row["pair_id"]: row for row in csv.DictReader(handle)}
    for pair_id, row in rows.items():
        verdict, kind = row["final_verdict"], row["final_kind"]
        if verdict not in VERDICTS:
            raise ValueError(f"{pair_id}: final verdict {verdict!r}")
        if (verdict == "same_work") != (kind in KINDS) or (kind and kind not in KINDS):
            raise ValueError(f"{pair_id}: final kind {kind!r} for {verdict}")
    return rows


def convert(
    review: dict[str, dict[str, str]],
    keys: list[dict[str, object]],
    golds: list[str],
    unsure_is_member: bool,
) -> list[dict[str, object]]:
    """Return one verdict line per gold work, in the order of ``golds``.

    Raises
    ------
    ValueError:
        If the key and the review sheet do not hold the same pairs, or a key
        names a gold work that has no label.
    """
    if sorted(review) != sorted(str(key["pair_id"]) for key in keys):
        raise ValueError("the key and the review sheet hold different pairs")
    verdicts: dict[str, list[dict[str, object]]] = {gold: [] for gold in golds}
    for key in sorted(keys, key=lambda key: str(key["pair_id"])):
        gold = str(key["gold"])
        if gold not in verdicts:
            raise ValueError(f"{key['pair_id']}: gold {gold} has no label")
        row = review[str(key["pair_id"])]
        verdicts[gold].append(
            {
                "candidate": OPENALEX_PREFIX + str(key["candidate"]),
                "verdict": row["final_verdict"],
                "rationale": row["final_note"],
                "reviewer": REVIEWER,
                "kind": row["final_kind"] or None,
                "pair_id": key["pair_id"],
            }
        )
    member_verdicts = ("same_work", "unsure") if unsure_is_member else ("same_work",)
    lines: list[dict[str, object]] = []
    for gold in golds:
        members = [{"key": OPENALEX_PREFIX + gold, "provenance": "adjudicated"}]
        members += [
            {"key": str(verdict["candidate"]), "provenance": "adjudicated"}
            for verdict in verdicts[gold]
            if verdict["verdict"] in member_verdicts
        ]
        lines.append(
            {
                "gold": OPENALEX_PREFIX + gold,
                "members": members,
                "verdicts": verdicts[gold],
            }
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(prog="ConvertReviewVerdicts")
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unsure-is-member", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse the flags, convert the final verdicts and write the verdict file."""
    args = build_parser().parse_args(argv)
    golds: list[str] = []
    for label in read_jsonl(args.labels):
        work_id = label["work_id"]
        assert isinstance(work_id, dict)
        if str(work_id["value"]) not in golds:
            golds.append(str(work_id["value"]))
    lines = convert(
        read_review(args.review), read_jsonl(args.key), golds, args.unsure_is_member
    )
    with args.out.open("w", encoding="utf-8") as out:
        for line in lines:
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
    members = 0
    for line in lines:
        assert isinstance(line["members"], list)
        members += len(line["members"])
    print(f"gold works\t{len(lines)}")
    print(f"members\t{members}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
