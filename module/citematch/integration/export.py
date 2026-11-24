"""Export of the links that the next unarXive pipeline stage consumes.

The purpose of the whole pipeline is to tell unarXive which work each of
its bibliography entries cites. This component has two steps. ``build_links``
turns the decisions of the run into one
``LinkRow`` per input entry. ``write_chunk`` then writes the output chunk
file ``<out_dir>/<year>/<chunk>.jsonl``: the papers of the input chunk,
unchanged and in the same order, except that ``bib_entries[*].ids`` is
filled. ``bib_entries`` is a dictionary keyed by bibliography key, and it is
changed in place by key, so its key order is kept. This is the layout the
later unarXive stage (``extend_matched.py``) reads, so the pipeline is a
drop-in replacement for unarXive's own reference-matching stage; the output
encoding (ASCII-escaped JSON, one paper per line) matches what unarXive
writes. Internally a link is a ``WorkKey``; this component maps it to the
``ids`` dictionary that unarXive stores for every bibliography entry
(the empty string where a value is absent). The value forms are exactly
those that unarXive's own pipeline writes, so that the
later stages behave identically. The corpus stores bare values (short work
id ``W123``, PubMed digits, ``PMC123``, bare lower-case DOI, versionless
arXiv id) and export converts from that stored form:

- ``open_alex_id``: ``https://openalex.org/W3003414507``
- ``sem_open_alex_id``: ``https://semopenalex.org/work/W3003414507``
- ``pubmed_id``: ``https://pubmed.ncbi.nlm.nih.gov/10038437``
- ``pmc_id``: ``https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3167479``
- ``doi``: ``10.1103/physreva.66.052107`` (bare, no URL prefix)
- ``arxiv_id``: ``quant-ph/0110004`` or ``2101.00001`` (bare, no version)

A value already in its output form is not prefixed twice. For an OpenAlex key
the other identifiers are taken from the work record in the corpus; for a
crosslink key only the identifier of its own scheme is known. Metrics and the
comparison of several runs are secondary and live in the evaluate component.

Input: the entries of a chunk, the decisions and the index; for ``write_chunk`` also the
input chunk file. Output: one
``LinkRow`` per entry, in the order of the entries, and the output chunk
file.

Prep skips no entry, so every entry has exactly one decision row. An entry
whose decision is an error or no match gets empty ids in the output. An
entry without a decision row, a repeated row, or a row for an unknown entry
is not an empty result but a broken hand-over, and ``build_links`` rejects it.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

from citematch.core.constants import (
    DOI_URL_PREFIX,
    OPENALEX_URL_PREFIX,
    PMC_URL_PREFIX,
    PUBMED_URL_PREFIX,
    SEMOPENALEX_URL_PREFIX,
)
from citematch.core.contracts import (
    BibEntry,
    CheckError,
    ConfigError,
    Decision,
    DecisionStatus,
    EntryId,
    KeyScheme,
    LinkRow,
    OpenAlexId,
    RecordFormatError,
    TantivyIndex,
    UnarxiveIds,
    WorkKey,
    split_entry_id,
)
from citematch.storage import index_store
from citematch.storage.jsonl import open_atomic_text
from citematch.storage.records import loads_strict


def build_links(
    entries: Sequence[BibEntry],
    results: Sequence[Decision],
    index: TantivyIndex,
) -> Sequence[LinkRow]:
    """Build the link resource of one chunk.

    Parameters
    ----------
    entries:
        The entries of the chunk; each gets exactly one row.
    results:
        The decisions of the run, exactly one per entry. An entry whose
        status is other than OK gets a row with empty ids.
    index:
        The index, used to look up the full record of an OpenAlex work.

    Returns
    -------
    Sequence[LinkRow]:
        One row per entry, in the order of ``entries``.

    Raises
    ------
    CheckError:
        If an entry has no decision row, an entry has more than one, or a
        decision row names an entry that is not in ``entries``, or an
        OpenAlex key names a work that is not in the index. The inputs do
        not fit together in that case.
    """
    # The value forms are those of unarXive's own writer (see above).
    by_entry: dict[EntryId, Decision] = {}
    for result in results:
        if result.entry_id in by_entry:
            raise CheckError(f"two decisions name the entry {result.entry_id}")
        by_entry[result.entry_id] = result
    known = {entry.entry_id for entry in entries}
    unknown = [entry_id for entry_id in by_entry if entry_id not in known]
    if unknown:
        raise CheckError(f"decision for unknown entry {unknown[0]}")
    missing = [entry.entry_id for entry in entries if entry.entry_id not in by_entry]
    if missing:
        raise CheckError(
            f"{len(missing)} entries have no decision, the first is {missing[0]}"
        )
    rows: list[LinkRow] = []
    for entry in entries:
        result = by_entry[entry.entry_id]
        ids = UnarxiveIds()
        if result.status is DecisionStatus.OK and result.work_id is not None:
            ids = _ids_of_key(result.work_id, index)
        rows.append(LinkRow(entry.entry_id, ids))
    return rows


def _bare_doi(doi: str) -> str:
    """Remove a leading ``https://doi.org/`` or ``http://doi.org/``."""
    return DOI_URL_PREFIX.sub("", doi)


def _with_prefix(prefix: str, value: str) -> str:
    """Put ``prefix`` before a bare value, unless it is empty or has it."""
    if not value or value.startswith(prefix):
        return value
    return prefix + value


def _ids_of_key(key: WorkKey, index: TantivyIndex) -> UnarxiveIds:
    """Map one work key to the ids dictionary of unarXive."""
    if key.scheme is KeyScheme.DOI:
        return UnarxiveIds(doi=_bare_doi(key.value))
    if key.scheme is KeyScheme.ARXIV:
        return UnarxiveIds(arxiv_id=key.value)
    work = index_store.find_by_work_id(index, OpenAlexId(key.value))
    if work is None:
        raise CheckError(f"work {key.value} is not in the index {index.path}")
    return UnarxiveIds(
        open_alex_id=OPENALEX_URL_PREFIX + work.work_id,
        sem_open_alex_id=SEMOPENALEX_URL_PREFIX + work.work_id,
        pubmed_id=_with_prefix(PUBMED_URL_PREFIX, work.pubmed_id or ""),
        pmc_id=_with_prefix(PMC_URL_PREFIX, work.pmc_id or ""),
        doi=_bare_doi(work.doi or ""),
        arxiv_id=work.arxiv_id or "",
    )


def write_chunk(chunk: Path, links: Sequence[LinkRow], out: Path) -> None:
    """Write the output chunk file with the ``ids`` of every entry filled.

    The output has the same papers in the same order as the input chunk.
    Nothing but ``bib_entries[*].ids`` differs from the input: that
    dictionary is set to the six keys of ``UnarxiveIds`` taken from the
    matching link row, found through ``core.contracts.split_entry_id``.
    The dictionary is changed by key, so the key order is kept.

    Every entry of every paper gets all six keys, also an entry that has no
    link row: its ids are all empty strings. The
    later unarXive stage (``extend_matched.py``) breaks on a missing ``ids``.
    A paper without ``bib_entries`` is passed through unchanged. The file is
    written atomically, and its parent directory is created if needed.

    Parameters
    ----------
    chunk:
        Path of the input ``<year>/<chunk>.jsonl`` file.
    links:
        The link rows built from this same chunk, one per entry.
    out:
        Path of the output ``<year>/<chunk>.jsonl`` file.

    The write is atomic: if an error occurs, no output file is left behind.
    Any ``ids`` dictionary already on an entry is replaced entirely, as the
    original stage does.

    Raises
    ------
    ConfigError:
        If the input chunk cannot be opened.
    RecordFormatError:
        If a link row names a paper or a bib key that is not in the chunk,
        or a line of the chunk is invalid JSON or holds a non-finite number.
        The error carries the chunk path and the 1-based line of the paper;
        the line is 0 if the paper is absent from the chunk.
    CheckError:
        If two link rows name the same entry, or a link row's entry id has
        no ``#``.
    """
    by_entry: dict[tuple[str, str], UnarxiveIds] = {}
    for link in links:
        try:
            address = split_entry_id(link.entry_id)
        except ValueError as error:
            raise CheckError(str(error)) from error
        if address in by_entry:
            raise CheckError(f"two link rows name the entry {link.entry_id}")
        by_entry[address] = link.ids

    try:
        source = chunk.open(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"cannot read chunk {chunk}: {error}") from error
    out.parent.mkdir(parents=True, exist_ok=True)
    paper_lines: dict[str, int] = {}
    used: set[tuple[str, str]] = set()
    with source, open_atomic_text(out) as target:
        for line_no, line in enumerate(source, start=1):
            try:
                text = _fill_paper(chunk, line_no, line, by_entry, used, paper_lines)
            except ValueError as error:  # invalid JSON, NaN or infinity
                raise RecordFormatError(chunk, line_no, str(error)) from error
            target.write(text + "\n")
        # Checked before the rename, so a bad link leaves no output behind.
        for paper_id, bib_key in by_entry:
            if (paper_id, bib_key) not in used:
                # A link to a missing paper has no line; line 0 stands for that.
                raise RecordFormatError(
                    chunk,
                    paper_lines.get(paper_id, 0),
                    f"link names {bib_key!r} of {paper_id!r}, which is not in "
                    "the chunk",
                )


def _fill_paper(
    chunk: Path,
    line_no: int,
    line: str,
    by_entry: dict[tuple[str, str], UnarxiveIds],
    used: set[tuple[str, str]],
    paper_lines: dict[str, int],
) -> str:
    """Set ``ids`` on every entry of one paper line and return the new line."""
    paper = loads_strict(line)
    if not isinstance(paper, dict) or not isinstance(paper.get("paper_id"), str):
        raise RecordFormatError(chunk, line_no, "not a paper object")
    paper_id: str = paper["paper_id"]
    paper_lines[paper_id] = line_no
    bib_entries = paper.get("bib_entries")
    if isinstance(bib_entries, dict):
        for bib_key, entry in bib_entries.items():
            if isinstance(entry, dict):
                address = (paper_id, bib_key)
                ids = by_entry.get(address, UnarxiveIds())
                entry["ids"] = dataclasses.asdict(ids)
                used.add(address)
    # Default ensure_ascii=True, byte-compatible with the unarXive writer.
    return json.dumps(paper, allow_nan=False)
