"""Reading and hashing of the OpenAlex data of the corpus.

The corpus is stored as a JSONL file of OpenAlex works. The index is meant
to hold the full OpenAlex data; the small OpenAlex subset is just one
possible corpus. The same reader serves both. Work identifiers
are converted to the short form (``W123``) here, once. The content hash is
stored with the index so that matching can verify that index and corpus
belong together.

The module has two halves. ``project_openalex_work``, ``iter_stream_records``,
``iter_works`` and ``write_projection`` turn the raw records of the official
OpenAlex data (``data/jsonl/works/updated_date=*/part_*.gz``, one JSON
work per line) into ``Work`` records, streaming and in constant memory.
``read_openalex`` reads the projected file back.

Stored forms of the projection. The identifier is the short ``W123``. The DOI
is bare and lower case, without version stripping (a DOI is a DOI).
``arxiv_id`` is bare, lower case, without version, taken from an arXiv DOI
(``10.48550/arxiv.<id>``) and, failing that, from an ``arxiv.org/abs`` or
``arxiv.org/pdf`` URL of a location. ``pubmed_id`` is the bare PubMed number
(``"34449166"``, the last path segment of OpenAlex's ``ids.pmid`` URL).
``pmc_id`` keeps the ``PMC`` prefix (``"PMC2748256"``, the last path segment
of ``ids.pmcid``). Both are the raw OpenAlex values without the URL, so that
export can produce the form of unarXive's writer from them.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import multiprocessing
import re
import string
import sys
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import xxhash

from citematch.core.constants import (
    ARXIV_DOI_ID_PREFIX,
    GZIP_MAGIC,
    HASH_CHUNK_BYTES,
    HASH_HEX_LENGTH,
    OPENALEX_CHUNK_SUFFIXES,
    PROJECTION_PROGRESS_EVERY,
)
from citematch.core.contracts import CheckError, CorpusHash, RecordFormatError, Work
from citematch.core.text import normalise_arxiv_id, normalise_doi
from citematch.storage.jsonl import open_atomic_text
from citematch.storage.records import (
    Fields,
    loads_fast,
    loads_strict,
    to_short_work_id,
    work_from_fields,
    work_to_dict,
)

# An arXiv abstract or pdf URL; the id (maybe with version and ``.pdf``) is
# the rest of the path, up to a query or fragment.
_ARXIV_URL = re.compile(r"arxiv\.org/(?:abs|pdf)/([^?#\s]+)", re.IGNORECASE)


def list_chunk_files(openalex: Path) -> list[Path]:
    """List the chunk files of OpenAlex data, sorted by relative path.

    A file is its own single chunk. For a directory the chunks are all
    ``*.jsonl`` and ``*.jsonl.gz`` files below it; other files are ignored.

    Raises
    ------
    CheckError:
        If the directory holds no chunk file.
    """
    if not openalex.is_dir():
        return [openalex]
    chunks = sorted(
        (p for p in openalex.rglob("*") if p.name.endswith(OPENALEX_CHUNK_SUFFIXES)),
        key=lambda p: p.relative_to(openalex).as_posix(),
    )
    chunks = [p for p in chunks if p.is_file()]
    if not chunks:
        raise CheckError(f"OpenAlex directory {openalex} holds no .jsonl[.gz] file")
    return chunks


def _open_chunk(path: Path) -> gzip.GzipFile | io.BufferedReader:
    """Open a chunk file for binary reading, decompressing ``.gz`` on the fly."""
    if path.suffix == ".gz":
        return gzip.open(path, "rb")
    return path.open("rb")


def _hash_chunk(path: Path) -> str:
    """Return the XXH3-128 hex digest of the bytes of a chunk file as stored.

    A ``.gz`` chunk is hashed compressed: decompression was the whole cost of
    the corpus hash, and the chunks are only ever re-compressed by hand.
    """
    digest = xxhash.xxh3_128()
    with path.open("rb") as stream:
        while block := stream.read(HASH_CHUNK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def read_openalex(openalex: Path) -> Iterator[Work]:
    """Read the works of OpenAlex data one at a time.

    Parameters
    ----------
    openalex:
        Path of a JSONL OpenAlex file (plain or ``.gz``), or of a directory
        of chunk files. A directory is read through all ``*.jsonl`` and
        ``*.jsonl.gz`` files below it, sorted by relative path; other files
        are ignored.

    Returns
    -------
    Iterator[Work]:
        One record per line of the file or files, with short-form
        identifiers.

    The files are opened when the iteration starts, so a missing path raises
    ``FileNotFoundError`` at the first ``next`` and not at the call. The
    OpenAlex data must already be normalised: a DOI is the bare lower-case DOI
    without a URL prefix; this reader does not change it.

    Raises
    ------
    FileNotFoundError:
        On the first iteration, if the path does not exist.
    CheckError:
        On the first iteration, if a directory holds no chunk file.
    RecordFormatError:
        If a line does not have the expected fields or an identifier
        has an invalid form; the message names chunk file and line.
    """
    # Every line is one JSON object in the format of ``Work``.
    for chunk in list_chunk_files(openalex):
        with io.TextIOWrapper(_open_chunk(chunk), encoding="utf-8") as lines:
            for line_no, line in enumerate(lines, start=1):
                try:
                    yield work_from_fields(Fields(loads_strict(line)))
                except ValueError as error:  # includes JSONDecodeError
                    raise RecordFormatError(chunk, line_no, str(error)) from error


def hash_openalex(openalex: Path, workers: int = 1) -> CorpusHash:
    """Compute the content hash of OpenAlex data.

    Parameters
    ----------
    openalex:
        Path of a JSONL OpenAlex file (plain or ``.gz``), or of a directory
        of chunk files (see ``read_openalex``).

    Returns
    -------
    CorpusHash:
        The SHA-256 over, for each chunk file in order, its relative path
        (for a single file, the empty string, so that the file name does not
        matter) and the XXH3-128 digest of its bytes as
        stored. A ``.gz`` chunk is not decompressed, so re-compressing a chunk
        changes the hash. ``workers`` does not change it: with more than one
        worker the chunks of a directory are hashed in that many processes,
        and the chunk digests are combined in the same order. The result is a
        SHA-256 hex digest, the form every corpus-hash file holds.

    Raises
    ------
    CheckError:
        If the OpenAlex data cannot be read or a directory holds no chunk file.
    """
    try:
        single = not openalex.is_dir()
        chunks = [openalex] if single else list_chunk_files(openalex)
        if workers > 1 and len(chunks) > 1:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
                digests = list(pool.map(_hash_chunk, chunks, chunksize=4))
        else:
            digests = [_hash_chunk(chunk) for chunk in chunks]
        digest = hashlib.sha256()
        for chunk, chunk_digest in zip(chunks, digests, strict=True):
            name = "" if single else chunk.relative_to(openalex).as_posix()
            digest.update(f"{name}\0{chunk_digest}\n".encode())
    except (OSError, EOFError) as error:
        message = f"cannot read the OpenAlex data {openalex}: {error}"
        raise CheckError(message) from error
    return CorpusHash(digest.hexdigest())


def write_corpus_hash(path: Path, corpus_hash: CorpusHash) -> None:
    """Write the corpus hash as one line to ``path``.

    This file is how the workflow hands the hash, computed once, to every
    job that needs it (see ``read_corpus_hash``).
    """
    path.write_text(corpus_hash + "\n", encoding="utf-8")


def read_corpus_hash(path: Path) -> CorpusHash:
    """Read the corpus hash that ``write_corpus_hash`` stored in ``path``.

    Raises
    ------
    CheckError:
        If the file is missing or does not hold exactly one SHA-256 hex digest.
    """
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as error:
        raise CheckError(f"cannot read corpus hash file {path}: {error}") from error
    if len(text) != HASH_HEX_LENGTH or any(c not in string.hexdigits for c in text):
        raise CheckError(f"corpus hash file {path} does not hold a SHA-256 hash")
    return CorpusHash(text.lower())


@dataclass
class OpenAlexCounts:
    """Progress counts of one pass over raw OpenAlex records.

    Attributes
    ----------
    read:
        Raw records read.
    skipped_no_id:
        Records skipped because they have no usable work id (or are flagged
        deleted).
    filtered:
        Records left out by the type or year pre-filter.
    projected:
        Works yielded.
    """

    read: int = 0
    skipped_no_id: int = 0
    filtered: int = 0
    projected: int = 0


def _as_object(value: object) -> dict[str, object]:
    """Return ``value`` as a JSON object, or an empty one."""
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    return {}


def _as_str(value: object) -> str | None:
    """Return ``value`` if it is a non-empty string, else ``None``."""
    return value if isinstance(value, str) and value else None


def _as_int(value: object) -> int | None:
    """Return ``value`` if it is an integer (not a boolean), else ``None``."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _last_segment(url: str | None) -> str | None:
    """Return the last path segment of a URL, or ``None`` if there is none."""
    return (url.rstrip("/").rsplit("/", 1)[-1] or None) if url else None


def _find_arxiv_id(doi: str | None, record: dict[str, object]) -> str | None:
    """Take the arXiv id from an arXiv DOI, else from an arXiv URL.

    The URLs searched are the landing page and the pdf URL of every
    location.
    """
    if doi is not None and doi.startswith(ARXIV_DOI_ID_PREFIX):
        return normalise_arxiv_id(doi.removeprefix(ARXIV_DOI_ID_PREFIX)) or None
    locations = record.get("locations")
    for location in locations if isinstance(locations, list) else []:
        for name in ("landing_page_url", "pdf_url"):
            url = _as_str(_as_object(location).get(name))
            if url is not None and (match := _ARXIV_URL.search(url)):
                return normalise_arxiv_id(match.group(1)) or None
    return None


def _find_authors(record: dict[str, object]) -> tuple[str, ...] | None:
    """Return the author display names in authorship order, if any exist.

    Authorships without a name are skipped, except that a nameless first
    author gives ``None``: a list that silently starts with the second author
    would be taken for the first author's name by matching.
    """
    authorships = record.get("authorships")
    names = [
        _as_str(_as_object(_as_object(a).get("author")).get("display_name"))
        for a in (authorships if isinstance(authorships, list) else [])
    ]
    if not names or names[0] is None:
        return None
    return tuple(n for n in names if n is not None)


_FALLBACK_VENUE_TYPES = frozenset({"journal", "conference"})


def _find_venue_source(record: dict[str, object]) -> dict[str, object]:
    """Return the source that gives the venue of a raw record, or ``{}``.

    The rule is that a repository is not a venue; see ``project_openalex_work``.
    """
    source = _as_object(_as_object(record.get("primary_location")).get("source"))
    if source and _as_str(source.get("type")) != "repository":
        return source
    locations = record.get("locations")
    for location in locations if isinstance(locations, list) else []:
        candidate = _as_object(_as_object(location).get("source"))
        if _as_str(candidate.get("type")) in _FALLBACK_VENUE_TYPES:
            return candidate
    return {}


def project_openalex_work(record: dict[str, object]) -> Work | None:
    """Project one raw OpenAlex work record onto a ``Work``.

    Parameters
    ----------
    record:
        One parsed line of the official OpenAlex data (a works object).

    Returns
    -------
    Work | None:
        The work, with every field that OpenAlex has no value for set to
        ``None``; ``None`` if the record has no usable work id or is
        flagged ``is_deleted``. (The OpenAlex data lists merged works in a
        separate ``merged_ids`` feed, not among the works, so nothing
        else needs skipping.)

    The title is ``title`` or, if missing, ``display_name``. The venue
    follows the rule that a repository is not a venue. It is the
    display name of the source of ``primary_location`` unless that source's
    ``type`` is ``repository``; a primary source of any other type (or with
    no type) counts. For a repository primary source it is the display
    name of the first entry of ``locations``, in record order, whose source
    type is ``journal`` or ``conference`` (book series, ebook platforms and
    further repositories do not count); if there is none, ``None``.
    ``volume``, ``first_page`` and ``last_page`` come from ``biblio``;
    ``issn_l`` is the ISSN-L of the source that gives the venue.
    The stored forms of the identifiers are described in the module docstring.
    """
    try:
        work_id = to_short_work_id(str(record.get("id") or ""))
    except ValueError:
        return None
    if record.get("is_deleted") is True:
        return None
    raw_doi = _as_str(record.get("doi"))
    doi = normalise_doi(raw_doi) if raw_doi else None
    venue_source = _find_venue_source(record)
    biblio = _as_object(record.get("biblio"))
    ids = _as_object(record.get("ids"))
    return Work(
        work_id,
        title=_as_str(record.get("title")) or _as_str(record.get("display_name")),
        authors=_find_authors(record),
        venue=_as_str(venue_source.get("display_name")),
        year=_as_int(record.get("publication_year")),
        doi=doi or None,
        arxiv_id=_find_arxiv_id(doi, record),
        pubmed_id=_last_segment(_as_str(ids.get("pmid"))),
        pmc_id=_last_segment(_as_str(ids.get("pmcid"))),
        cited_by_count=_as_int(record.get("cited_by_count")),
        volume=_as_str(biblio.get("volume")),
        first_page=_as_str(biblio.get("first_page")),
        last_page=_as_str(biblio.get("last_page")),
        issn_l=_as_str(venue_source.get("issn_l")),
    )


def iter_stream_records(
    binary: io.BufferedReader, source: str = "<stdin>"
) -> Iterator[dict[str, object]]:
    """Read raw records from a byte stream that is gzip data or plain text.

    Blank lines are skipped. ``source`` names the stream in error messages.

    Raises
    ------
    RecordFormatError:
        If a line is not a JSON object.
    """
    name = Path(source)
    lines: TextIO
    if binary.peek(len(GZIP_MAGIC))[: len(GZIP_MAGIC)] == GZIP_MAGIC:
        lines = gzip.open(binary, "rt", encoding="utf-8")  # noqa: SIM115 (the caller owns and closes ``binary``)
    else:
        lines = io.TextIOWrapper(binary, encoding="utf-8")
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            parsed = loads_fast(line)
        except ValueError as error:
            raise RecordFormatError(name, line_no, str(error)) from error
        if not isinstance(parsed, dict):
            raise RecordFormatError(name, line_no, "line is not a JSON object")
        yield {str(key): value for key, value in parsed.items()}


def iter_works(
    records: Iterable[dict[str, object]],
    work_types: frozenset[str] | None,
    counts: OpenAlexCounts,
) -> Iterator[Work]:
    """Project raw records, applying the type filter and updating ``counts``."""
    for record in records:
        counts.read += 1
        work = project_openalex_work(record)
        if work is None:
            counts.skipped_no_id += 1
        elif work_types is not None and record.get("type") not in work_types:
            counts.filtered += 1
        else:
            counts.projected += 1
            yield work


def format_counts(counts: OpenAlexCounts) -> str:
    """Return the progress line for the counts so far."""
    return (
        f"read {counts.read}, projected {counts.projected}, "
        f"skipped without id {counts.skipped_no_id}, filtered {counts.filtered}"
    )


def write_projection(
    records: Iterable[dict[str, object]],
    out: Path,
    work_types: frozenset[str] | None,
) -> OpenAlexCounts:
    """Project ``records`` into the chunk ``out``, atomically.

    The parent directory of ``out`` is created. A failed run leaves no file.
    A progress line goes to standard error every ``PROJECTION_PROGRESS_EVERY``
    projected works.
    """
    counts = OpenAlexCounts()
    works = iter_works(records, work_types, counts)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open_atomic_text(out) as target:
        for work in works:
            target.write(json.dumps(work_to_dict(work), ensure_ascii=False) + "\n")
            if counts.projected % PROJECTION_PROGRESS_EVERY == 0:
                print(format_counts(counts), file=sys.stderr)
    return counts
