"""Import a legacy file cache of the language-model answers into SQLite.

This is a by-hand tool and not a Snakemake rule. It reads every answer file
``<src>/<key[:2]>/<key>`` of a file cache (see ``linking.extract``) and
stores its text, unchanged, in ``<dst>/answers.sqlite`` (see
``storage.answer_store``). A replay from the SQLite store is then identical to
a replay from the files.

The source is only read, never modified. The import is idempotent: a key
that the store already holds is left as it is, so a second run adds nothing.
Temporary files (names that start with a dot) and files that are not valid
UTF-8 are skipped and counted. Run it with
``uv run --frozen tools/ImportLlmCache.py --src DIR --dst DIR``.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.storage.answer_store import AnswerStore

KEY_PATTERN = re.compile(r"[0-9a-f]{64}")
BATCH_SIZE = 5000


def import_cache(src: Path, dst: Path) -> tuple[int, int, int]:
    """Import ``src`` into the store at ``dst``.

    Returns
    -------
    result: tuple[int, int, int]
        The number of files found, of answers added and of files skipped.
    """
    store = AnswerStore(dst)
    found = added = skipped = 0
    batch: list[tuple[str, str]] = []
    for shard in sorted(src.iterdir()):
        if not shard.is_dir():
            continue
        for path in sorted(shard.iterdir()):
            if not KEY_PATTERN.fullmatch(path.name) or path.parent.name != (
                path.name[:2]
            ):
                continue
            found += 1
            try:
                batch.append((path.name, path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                skipped += 1
            if len(batch) >= BATCH_SIZE:
                added += store.put_missing(batch)
                batch = []
    added += store.put_missing(batch)
    store.close()
    return found, added, skipped


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--dst", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the import and print the counts."""
    args = build_parser().parse_args(argv)
    if not args.src.is_dir():
        print(f"error: {args.src} is not a directory", file=sys.stderr)
        return 2
    found, added, skipped = import_cache(args.src, args.dst)
    print(f"found {found}, added {added}, skipped {skipped}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
