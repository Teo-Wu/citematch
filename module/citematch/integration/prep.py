"""Input preparation of unarXive bibliography entries.

The unarXive dataset stores references inside papers. One input chunk is
one JSONL file, ``<in_dir>/<year>/<chunk>.jsonl``, with one paper per
line. The paper's references are in its ``bib_entries``, a dictionary whose
keys are 40-character hexadecimal bibliography keys. This component reads
one such chunk and turns every entry of every paper into a normalised
``BibEntry``, with the entry id built by ``core.contracts.make_entry_id``
from the top-level ``paper_id`` and the bib key; it also carries over the
``contained_arXiv_ids`` and ``contained_links`` of the entry. Prep
flattens both: unarXive stores lists of dictionaries, and the arXiv ids
become the ``id`` of each dictionary, the links the ``url`` of each
dictionary; a ``None`` url is dropped, so that the later stages can consume
the result. It exists so that all downstream code sees one clean input
format rather than the dataset's own layout. The chunk is the unit of
parallel work in the pipeline.

Input: the path of one chunk file. Output: the entries of all papers of
that chunk, in file order (papers in line order, entries in the key order
of ``bib_entries``). Papers without ``bib_entries`` yield no entries.

Prep does not mask identifiers; the benchmark input is masked by a
separate tool. Prep skips no entry: an entry without reference text is kept
with an empty raw text.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import (
    BibEntry,
    ConfigError,
    RecordFormatError,
    make_entry_id,
)
from citematch.storage.records import loads_strict


def prepare_chunk(chunk: Path) -> Sequence[BibEntry]:
    """Read one input chunk file and return its bibliography entries.

    A missing ``contained_arXiv_ids`` or ``contained_links`` field is read
    as an empty list. A missing ``bib_entry_raw`` field is read as an empty
    string, and the entry is kept; the later stages give it no match.

    Parameters
    ----------
    chunk:
        Path of one ``<year>/<chunk>.jsonl`` file of the unarXive data.

    Returns
    -------
    Sequence[BibEntry]:
        The normalised entries of all papers in the file.

    Raises
    ------
    ConfigError:
        If the file cannot be read.
    RecordFormatError:
        If a line is not a JSON object, lacks ``paper_id``, or has a
        ``bib_entries`` value that is not a dictionary. A line that is not
        valid JSON also raises it. The error carries
        the chunk path and the 1-based line number. A ``paper_id`` that
        appears on two lines is also an error, reported at the second line.
    """
    entries: list[BibEntry] = []
    seen_papers: set[str] = set()
    try:
        stream = chunk.open(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"cannot read chunk {chunk}: {error}") from error
    with stream:
        try:
            for line_no, line in enumerate(stream, start=1):
                entries.extend(_read_paper(chunk, line_no, line, seen_papers))
        except (OSError, UnicodeDecodeError) as error:
            raise ConfigError(f"cannot read chunk {chunk}: {error}") from error
    return entries


def _read_paper(
    chunk: Path, line_no: int, line: str, seen_papers: set[str]
) -> list[BibEntry]:
    """Turn one paper line into its entries; the line number is for errors."""
    try:
        paper = loads_strict(line)
    except ValueError as error:
        raise RecordFormatError(chunk, line_no, f"invalid JSON: {error}") from error
    if not isinstance(paper, dict):
        raise RecordFormatError(chunk, line_no, "line is not a JSON object")
    paper_id = paper.get("paper_id")
    if not isinstance(paper_id, str) or not paper_id:
        raise RecordFormatError(chunk, line_no, "missing or invalid paper_id")
    if paper_id in seen_papers:
        raise RecordFormatError(chunk, line_no, f"repeated paper_id {paper_id!r}")
    seen_papers.add(paper_id)
    bib_entries = paper.get("bib_entries")
    if bib_entries is None:
        return []
    if not isinstance(bib_entries, dict):
        raise RecordFormatError(chunk, line_no, "bib_entries is not a dictionary")
    entries: list[BibEntry] = []
    for bib_key, entry in bib_entries.items():
        if not isinstance(entry, dict):
            raise RecordFormatError(
                chunk, line_no, f"entry {bib_key!r} is not an object"
            )
        raw = entry.get("bib_entry_raw", "")
        if not isinstance(raw, str):
            raise RecordFormatError(
                chunk, line_no, f"bib_entry_raw of {bib_key!r} is not text"
            )
        arxiv_ids = _flatten(chunk, line_no, entry, "contained_arXiv_ids", "id")
        links = _flatten(chunk, line_no, entry, "contained_links", "url")
        entries.append(
            BibEntry(make_entry_id(paper_id, bib_key), raw, arxiv_ids, links)
        )
    return entries


def _flatten(
    chunk: Path, line_no: int, entry: dict[str, object], field: str, inner: str
) -> tuple[str, ...]:
    """Flatten a list of dictionaries to their ``inner`` texts, dropping ``None``."""
    items = entry.get(field, [])
    if not isinstance(items, list):
        raise RecordFormatError(chunk, line_no, f"{field} is not a list")
    values: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            raise RecordFormatError(chunk, line_no, f"{field} item is not an object")
        value = item.get(inner)
        if value is None:
            continue
        if not isinstance(value, str):
            raise RecordFormatError(chunk, line_no, f"{field} {inner} is not text")
        values.append(value)
    return tuple(values)
