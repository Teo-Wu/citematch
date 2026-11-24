"""Apply the author's resolutions of second-judgement disagreements to the verdicts.

This tool is not part of the pipeline and nothing imports it. It reads the
verdict file of the first judgement (``version_classes_v0v1.jsonl``), the key
file of the rejudge directory that maps a pair id to its gold work and
candidate, and one or more resolutions of the form ``PAIR_ID=VERDICT:KIND``.
For every resolved pair it replaces the verdict of the candidate on the line
of its gold work by the resolution, with the reviewer ``author``. A resolution
to ``same_work`` also adds the candidate to the members of that line with the
provenance ``adjudicated``. The input file is never changed; the result is
written to a new file. Running the tool twice gives identical bytes.

Usage::

    python tools/provenance/ApplyRejudgeResolutions.py \
      --verdicts data/dev207/gold/source/version_classes_v0v1.jsonl \
      --key data/dev207/gold/rejudge/key.jsonl --resolve P057=same_work:retitled \
      --out data/dev207/gold/source/version_classes_final.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REVIEWER = "author"
MEMBER_PROVENANCE = "adjudicated"


def parse_resolution(text: str) -> tuple[str, str, str]:
    """Split ``PAIR_ID=VERDICT:KIND`` into its three parts."""
    pair_id, _, rest = text.partition("=")
    verdict, _, kind = rest.partition(":")
    if not pair_id or verdict not in ("same_work", "different_work") or not kind:
        raise ValueError(f"expected PAIR_ID=VERDICT:KIND, got {text!r}")
    return pair_id, verdict, kind


def apply_resolution(
    lines: list[dict[str, object]], gold: str, candidate: str, verdict: str, kind: str
) -> None:
    """Replace the verdict of one candidate on the line of its gold work."""
    matches = [line for line in lines if line["gold"] == gold]
    if len(matches) != 1:
        raise ValueError(f"expected one line for {gold}, found {len(matches)}")
    line = matches[0]
    verdicts = line["verdicts"]
    members = line["members"]
    assert isinstance(verdicts, list) and isinstance(members, list)
    for entry in verdicts:
        if entry["candidate"] == candidate:
            entry.update(verdict=verdict, kind=kind, reviewer=REVIEWER)
            entry.pop("confidence", None)
            entry.pop("rationale", None)
            break
    else:
        raise ValueError(f"no verdict for {candidate} on the line of {gold}")
    if verdict == "same_work":
        members.append({"key": candidate, "provenance": MEMBER_PROVENANCE})


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verdicts", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--resolve", action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Read the inputs, apply every resolution and write the result."""
    args = build_parser().parse_args(argv)
    lines = [json.loads(t) for t in args.verdicts.read_text("utf-8").splitlines()]
    keys = {}
    for text in args.key.read_text("utf-8").splitlines():
        row = json.loads(text)
        keys[row["pair_id"]] = row
    for text in args.resolve:
        pair_id, verdict, kind = parse_resolution(text)
        row = keys[pair_id]
        apply_resolution(lines, row["gold"], row["candidate"], verdict, kind)
    args.out.write_text(
        "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
