"""Build the input and the gold labels of a local benchmark by hand.

This script exists only for the local development benchmark (dev207). It
is not a Snakemake rule and nothing imports it. It turns a frozen gold
file into the two things a benchmark run needs: an unarXive-style input
chunk per year, which ``integration/prep.py`` reads, and the gold labels,
which ``tools/evaluation/Evaluate.py`` reads.

The gold file has one row per bibliography entry with, among other
fields, ``paper_id``, ``year``, ``bib_key`` and ``gold_openalex_id``. The
raw reference text of the gold file is not used for the input, because it
still contains identifiers such as DOIs. Instead the input carries a
masked text from a separate file, one row per entry with ``entry_id`` and
``bib_entry``. Save that file to disk first; this script never
calls git. Instead of a masked-text file, ``--mask-gold`` masks the raw
reference text of the gold file itself with the rule of
``citematch.evaluation.masking`` (the two options exclude each other); this
is how the test89 input is built without a pre-masked file. An optional
corrections file replaces the gold id of single entries. A correction names
the id it believes to be wrong, and it is applied only if the gold file
still holds exactly that id.

Input: the gold file, the masked-text file and optionally the corrections
file. Output: ``<out>/in/<year>/<split>.jsonl``, one paper per line with
only the gold entries of that paper, and ``<out>/gold/labels.jsonl`` with
one OpenAlex label per entry. Every entry of the input must have a masked
text; a missing or empty text stops the build before anything is written.
Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import (
    ConfigError,
    EntryId,
    RecordFormatError,
    make_entry_id,
)
from citematch.evaluation.benchmark_input import (
    GoldEntry,
    build_papers,
    write_benchmark,
)
from citematch.evaluation.masking import mask_identifiers
from citematch.storage.records import loads_strict


def read_json_lines(path: Path) -> list[dict[str, object]]:
    """Read a JSONL file whose lines must all be JSON objects.

    Raises
    ------
    ConfigError:
        If the file cannot be read.
    RecordFormatError:
        If a line is not valid JSON, not an object, or repeats a key.
    """
    rows: list[dict[str, object]] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"cannot read {path}: {error}") from error
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = loads_strict(line)
        except ValueError as error:
            raise RecordFormatError(path, line_no, f"invalid JSON: {error}") from error
        if not isinstance(value, dict):
            raise RecordFormatError(path, line_no, "line is not a JSON object")
        rows.append(value)
    return rows


def _text(path: Path, row: dict[str, object], key: str) -> str:
    """Return the string under ``key`` of a row or raise a format error."""
    value = row.get(key)
    if not isinstance(value, str) or not value:
        raise RecordFormatError(path, 0, f"missing or empty text field {key!r}")
    return value


def read_gold(path: Path) -> list[GoldEntry]:
    """Read the gold file into entries, refusing duplicate entry ids.

    Raises
    ------
    RecordFormatError:
        If a row lacks a needed field or an entry id appears twice.
    """
    entries: list[GoldEntry] = []
    seen: set[EntryId] = set()
    for row in read_json_lines(path):
        year = row.get("year")
        if isinstance(year, bool) or not isinstance(year, int):
            raise RecordFormatError(path, 0, f"year is not an integer: {year!r}")
        entry = GoldEntry(
            _text(path, row, "paper_id"),
            year,
            _text(path, row, "bib_key"),
            _text(path, row, "gold_openalex_id"),
        )
        if entry.entry_id in seen:
            raise RecordFormatError(path, 0, f"repeated entry {entry.entry_id}")
        seen.add(entry.entry_id)
        entries.append(entry)
    return entries


def read_masked(path: Path) -> dict[EntryId, str]:
    """Read the masked texts, keyed by entry id.

    Raises
    ------
    RecordFormatError:
        If a row has no ``entry_id`` or ``bib_entry`` text, or an entry id
        appears twice.
    """
    masked: dict[EntryId, str] = {}
    for row in read_json_lines(path):
        entry_id = EntryId(_text(path, row, "entry_id"))
        if entry_id in masked:
            raise RecordFormatError(path, 0, f"repeated masked entry {entry_id}")
        masked[entry_id] = _text(path, row, "bib_entry")
    return masked


def mask_gold_texts(path: Path) -> dict[EntryId, str]:
    """Mask the raw reference text of every gold row, keyed by entry id.

    Raises
    ------
    RecordFormatError:
        If a row has no ``paper_id``, ``bib_key`` or ``bib_entry_raw`` text.
    """
    return {
        make_entry_id(_text(path, row, "paper_id"), _text(path, row, "bib_key")): (
            mask_identifiers(_text(path, row, "bib_entry_raw"))
        )
        for row in read_json_lines(path)
    }


def apply_corrections(
    entries: Sequence[GoldEntry], corrections: Sequence[dict[str, object]], path: Path
) -> list[GoldEntry]:
    """Replace the gold ids named by the corrections.

    A correction is applied only if its entry exists and still holds the
    id in ``was_gold_openalex_id``; otherwise the build stops, because the
    correction was written against a different gold file.

    Raises
    ------
    RecordFormatError:
        If a correction names an unknown entry or a different old id.
    """
    by_id = {entry.entry_id: entry for entry in entries}
    for correction in corrections:
        entry_id = make_entry_id(
            _text(path, correction, "paper_id"), _text(path, correction, "bib_key")
        )
        old = _text(path, correction, "was_gold_openalex_id")
        new = _text(path, correction, "gold_openalex_id")
        current = by_id.get(entry_id)
        if current is None:
            raise RecordFormatError(path, 0, f"correction for unknown {entry_id}")
        if current.openalex_id != old:
            raise RecordFormatError(
                path,
                0,
                f"correction for {entry_id} expects {old}, gold holds "
                f"{current.openalex_id}",
            )
        by_id[entry_id] = dataclasses.replace(current, openalex_id=new)
    return [by_id[entry.entry_id] for entry in entries]


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildBenchmarkInput")
    parser.add_argument("--gold", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--masked", type=Path)
    source.add_argument("--mask-gold", action="store_true")
    parser.add_argument("--corrections", type=Path, default=None)
    parser.add_argument("--split", default="dev207")
    parser.add_argument("--out", "--out-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv``, build input and labels, and print the counts.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code.
    """
    args = build_parser().parse_args(argv)
    entries = read_gold(args.gold)
    if args.corrections is not None:
        entries = apply_corrections(
            entries, read_json_lines(args.corrections), args.corrections
        )
    by_year = build_papers(
        entries,
        mask_gold_texts(args.gold) if args.mask_gold else read_masked(args.masked),
    )
    write_benchmark(args.out, args.split, entries, by_year)
    for year, papers in sorted(by_year.items()):
        print(f"{year}: {len(papers)} papers")
    print(f"entries: {len(entries)}, labels: {len(entries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
