"""Write the request list for the released-links comparison (local, no labels).

The list names every entry of a set (a silver split, dev207 or test89) that
the comparison covers:
``paper_id``, ``bib_key``, the hashes of the original (unmasked) raw reference
string and the ``parse`` of the citing paper. The entry ids come from
``--entries`` files (any JSONL with an ``entry_id`` per line: an entry-years
file or the ``entries.jsonl`` of a run); no gold label is read. The raw strings
come from the ``--sample`` files (JSONL of papers with ``bib_entries``): the
HPC sample for silver, ``data/<set>/in`` for dev207 and test89.

``data/<set>/in`` holds the masked text (identifiers deleted), but the release
holds the unmasked text. For dev207 and test89 the hashed text therefore comes
from ``--raw-source`` files instead (``data/<set>/gold/source/gold_*.jsonl``:
one record per entry with ``paper_id``, ``bib_key`` and the unmasked
``bib_entry_raw``). The sample then only names the entries and the parse. The
HPC sample of silver is unmasked (the export copies ``bib_entry_raw`` as
stored), so silver needs no ``--raw-source``.

The hash of a raw string is the SHA-256 of its UTF-8 bytes exactly as stored
(``text_sha256``); ``text_ws_sha256`` is the same hash after
``" ".join(raw.split())``. ``tools/dataset/ExportReleasedLinks.py`` repeats
``get_text_hashes`` because it runs on its own on the cluster.

The output is gzipped JSONL, one line per entry in the order of the entry-years
file. The script stops if an entry is not in the sample.

Usage: ReleaseRequest.py --entries FILE... --sample FILE... [--raw-source FILE...]
       --out FILE
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import IO


def get_text_hashes(raw: str) -> tuple[str, str]:
    """Return the exact and the whitespace-collapsed SHA-256 of a raw string.

    The exact hash is over the UTF-8 bytes of the string as stored. The second
    is over the string after ``" ".join(raw.split())``.
    """
    exact = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    collapsed = " ".join(raw.split())
    return exact, hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def split_entry_id(entry_id: str) -> tuple[str, str]:
    """Return the paper id and the bib key of an entry id ``paper#key``."""
    paper_id, _, bib_key = entry_id.rpartition("#")
    return paper_id, bib_key


def open_text(path: Path) -> IO[str]:
    """Open a plain or gzipped file for reading text."""
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def read_entry_ids(paths: Sequence[Path]) -> list[str]:
    """Read the entry ids of the files, in order."""
    ids: list[str] = []
    for path in paths:
        with open_text(path) as handle:
            ids += [json.loads(line)["entry_id"] for line in handle if line.strip()]
    return ids


def read_raw_source(paths: Sequence[Path]) -> dict[tuple[str, str], str]:
    """Read the unmasked raw strings, keyed by paper id and bib key."""
    raws: dict[tuple[str, str], str] = {}
    for path in paths:
        with open_text(path) as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    raws[(record["paper_id"], record["bib_key"])] = record[
                        "bib_entry_raw"
                    ]
    return raws


def add_rows(
    sample: Path,
    wanted: dict[str, set[str]],
    rows: dict[str, dict[str, str]],
    raws: dict[tuple[str, str], str],
) -> None:
    """Add the request rows of the wanted entries found in one sample file."""
    with open_text(sample) as handle:
        for line in handle:
            if not line.strip():
                continue
            paper = json.loads(line)
            paper_id = paper["paper_id"]
            if paper_id not in wanted:
                continue
            for bib_key, entry in paper["bib_entries"].items():
                if bib_key in wanted[paper_id]:
                    raw = raws[(paper_id, bib_key)] if raws else entry["bib_entry_raw"]
                    exact, collapsed = get_text_hashes(raw)
                    rows[f"{paper_id}#{bib_key}"] = {
                        "paper_id": paper_id,
                        "bib_key": bib_key,
                        "text_sha256": exact,
                        "text_ws_sha256": collapsed,
                        "parse": str(paper.get("parse") or ""),
                    }


def get_rows(
    entry_ids: Sequence[str],
    samples: Sequence[Path],
    raw_sources: Sequence[Path] = (),
) -> list[dict[str, str]]:
    """Return the request rows of the entry ids, in order.

    With ``raw_sources`` the hashed text is the one of those files, not the
    one of the sample.

    Raises
    ------
    SystemExit:
        If an entry is not in the sample, or not in the raw sources.
    """
    raws = read_raw_source(raw_sources)
    if raws:
        lost = [e for e in entry_ids if split_entry_id(e) not in raws]
        if lost:
            raise SystemExit(
                f"{len(lost)} entries are not in the raw source: {lost[:3]}"
            )
    wanted: dict[str, set[str]] = {}
    for entry_id in entry_ids:
        paper_id, bib_key = split_entry_id(entry_id)
        wanted.setdefault(paper_id, set()).add(bib_key)
    rows: dict[str, dict[str, str]] = {}
    for sample in samples:
        add_rows(sample, wanted, rows, raws)
    absent = [e for e in entry_ids if e not in rows]
    if absent:
        raise SystemExit(f"{len(absent)} entries are not in the sample: {absent[:3]}")
    return [rows[e] for e in entry_ids]


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(prog="ReleaseRequest")
    parser.add_argument("--entries", type=Path, nargs="+", required=True)
    parser.add_argument("--sample", type=Path, nargs="+", required=True)
    parser.add_argument("--raw-source", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Write the request list and print the entries per parse."""
    args = build_parser().parse_args(argv)
    rows = get_rows(read_entry_ids(args.entries), args.sample, args.raw_source)
    with (
        args.out.open("wb") as raw_out,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0) as out,
    ):
        for row in rows:
            out.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"{len(rows)} entries")
    for parse, count in sorted(Counter(r["parse"] for r in rows).items()):
        print(f"parse {parse}\t{count}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
