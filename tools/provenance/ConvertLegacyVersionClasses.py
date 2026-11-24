"""Convert an earlier unpublished version classes file to the citematch format.

This tool was run by hand, once, to produce the version classes of
``data/dev207``; it is kept for provenance. The input is not published, the
output is in ``data/dev207``. It is not part of the pipeline and nothing
imports it. The input file (``version_classes_v0v1.jsonl`` of an earlier
unpublished stage, extracted by the user with ``git show``; this tool never
calls git) holds one class per line: a gold work as an ``openalex:W...``
string, members with a provenance each, and the adjudication verdicts. Here
the strings become ``WorkKey`` values, and provenance and verdicts are
dropped. The result is read back with ``read_version_classes`` as a check.

Usage::

    python tools/provenance/ConvertLegacyVersionClasses.py \
        --legacy LEGACY.jsonl --out OUT.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import KeyScheme, VersionClass, WorkKey
from citematch.storage.jsonl import read_version_classes, write_version_classes

LEGACY_KEY_PREFIX = "openalex:"


def parse_legacy_key(value: object) -> WorkKey:
    """Turn an ``openalex:W...`` string into an OpenAlex ``WorkKey``."""
    if not isinstance(value, str) or not value.startswith(LEGACY_KEY_PREFIX):
        raise ValueError(f"expected an 'openalex:W...' string, got {value!r}")
    return WorkKey(KeyScheme.OPENALEX, value.removeprefix(LEGACY_KEY_PREFIX))


def convert_line(line: str) -> VersionClass:
    """Convert one input line, keeping the gold work and the member keys."""
    row = json.loads(line)
    if not isinstance(row, dict) or not isinstance(row.get("members"), list):
        raise ValueError("input line is not an object with a members list")
    members = tuple(
        parse_legacy_key(m.get("key") if isinstance(m, dict) else m)
        for m in row["members"]
    )
    return VersionClass(parse_legacy_key(row.get("gold")), members)


def convert(legacy: Path, out: Path) -> tuple[int, int]:
    """Convert the file, write it and verify it by reading it back.

    Returns the number of classes and the total number of members.
    """
    with legacy.open(encoding="utf-8") as lines:
        classes = [convert_line(line) for line in lines if line.strip()]
    write_version_classes(out, classes)
    if list(read_version_classes(out)) != classes:
        raise ValueError("version classes read back differ from the converted ones")
    return len(classes), sum(len(c.members) for c in classes)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="ConvertLegacyVersionClasses")
    parser.add_argument("--legacy", type=Path, required=True, help="input jsonl")
    parser.add_argument("--out", type=Path, required=True, help="file to write")
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, convert the file and print a one-line report."""
    args = build_parser().parse_args(argv)
    classes, members = convert(args.legacy, args.out)
    print(f"classes: {classes}, members: {members}, read-back OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
