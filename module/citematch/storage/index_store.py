"""Building, opening and querying the Tantivy index of the corpus.

Retrieval needs fast ranked search over the works in the corpus. This module
is the one place that knows how the index is built, opened and asked
questions: it builds the index from the works of the corpus, checks
on opening that the index belongs to the corpus at hand, looks up single
works by identifier, and runs text queries. Several steps use it (identifier
lookup, candidate retrieval, the export), so they do not import each other.
It offers low-level questions only; how a query is built from an extracted
citation belongs to retrieval.

The layout of the index (the indexed fields, their text analysis and the
place where the hash of the corpus is stored) is defined once, in
``IDENTIFIER_FIELDS`` and ``get_field_definitions`` below. Building and
querying both use them and nothing else, so they cannot disagree about the
layout. The index also remembers the hash of the corpus it was built from, so
that a stale index can never be used with a different corpus by mistake.

The index holds the identifiers ``work_id``, ``doi`` and ``arxiv_id`` (raw),
the folded title ``title_tokens`` (whitespace analysis) for the title search,
``title_key``, ``year`` (an integer field that is indexed, not fast, so that
the year window is a range over the inverted index; absent for a work without
a year), the bibliographic fields and the stored work record. A field that a
work lacks has no value for it.

Schema tag v5 added ``title_key``, a raw field with the normalised title
(``core.text.normalise_title``), for the exact lookup ``find_by_title_key``;
it is absent for a work whose normalised title is empty.

Schema tag v6 added the raw fields ``volume``, ``first_page``, ``last_page``
and ``issn_l`` (``BIBLIO_FIELDS``), each present only if the work has a value.
``volume`` and ``first_page`` hold ``normalise_biblio_token`` of the value
("041701(R)" is indexed as "041701"), so that they can be looked up exactly
together with the indexed ``year``.

Schema tag v7 removes the fields that only the fuzzy metadata search used
(``author_surnames``, ``venue_tokens``, ``present_fields``) and the searchable
text fields ``title``, ``authors`` and ``venue`` that no query used; the
stored work record still holds all of them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import unicodedata
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import tantivy

from citematch.core.constants import (
    CORPUS_HASH_FILE,
    HASH_KEY,
    MAX_BIBLIO_HITS,
    MAX_IDENTIFIER_DUPLICATES,
    MAX_TITLE_KEY_HITS,
    NON_WORD,
    RAW_ANALYZER,
    RECORD_FIELD,
    SCHEMA_FILE,
    SCHEMA_TAG,
    TAG_KEY,
    TITLE_KEY_FIELD,
    TITLE_TOKENS_FIELD,
    WHITESPACE_ANALYZER,
    WRITER_HEAP_BYTES,
    YEAR_FIELD,
    YEAR_TOLERANCE,
)
from citematch.core.contracts import (
    Candidate,
    CheckError,
    CorpusHash,
    OpenAlexId,
    TantivyIndex,
    Work,
    openalex_id_order,
)
from citematch.core.text import (
    normalise_biblio_token,
    normalise_title,
    spell_umlauts_out,
    tokenise,
)
from citematch.storage.records import (
    Fields,
    loads_strict,
    work_from_fields,
    work_to_dict,
)

# Indexes that were opened in this process, by directory. A handle is only a
# path and a hash, so without this every query would reopen the index.
LOGGER = logging.getLogger(__name__)

_OPEN_INDEXES: dict[Path, tantivy.Index] = {}


# The fields that hold an identifier as one whole string. The DOI and the arXiv
# id are stored in lower case, so that lookups compare them in lower case as
# well.
IDENTIFIER_FIELDS = ("work_id", "doi", "arxiv_id")

# The bibliographic details of a work, kept as raw (whole-string) fields. They
# are not searched yet; they are indexed so that a later step can look them up.
BIBLIO_FIELDS = ("volume", "first_page", "last_page", "issn_l")

# The biblio fields that hold the normalised form of ``normalise_biblio_token``
# (the stored work record keeps the raw value), for the exact lookup.
NORMALISED_BIBLIO_FIELDS = ("volume", "first_page")


class FieldKind(StrEnum):
    """The type of a Tantivy schema field.

    The values are the strings of the serialised index schema, so the schema
    description and the fingerprint do not change.
    """

    TEXT = "text"
    INTEGER = "integer"
    BYTES = "bytes"


@dataclass(frozen=True)
class FieldDefinition:
    """One field of the Tantivy schema, as passed to the schema builder.

    Attributes
    ----------
    name:
        The field name.
    kind:
        The field type, a ``FieldKind``.
    stored:
        Whether the value can be read back from a search hit.
    fast:
        Whether the field has a column-oriented fast field.
    indexed:
        Whether the field is searchable.
    tokenizer:
        The name of the text analysis, or ``None`` for non-text fields.
    index_option:
        What the index records per token (``basic``, ``freq`` or
        ``position``), or ``None`` for non-text fields.
    """

    name: str
    kind: FieldKind
    stored: bool = False
    fast: bool = False
    indexed: bool = True
    tokenizer: str | None = None
    index_option: str | None = None


# The pipelines of the two analyzers the index uses. All of them are built into
# Tantivy; none is registered from Python. A reader of the index must register
# the same pipeline under the same name.
ANALYZER_PIPELINES: Mapping[str, Mapping[str, object]] = {
    RAW_ANALYZER: {"tokenizer": {"name": "raw"}, "filters": []},
    WHITESPACE_ANALYZER: {"tokenizer": {"name": "whitespace"}, "filters": []},
}


def get_field_definitions() -> tuple[FieldDefinition, ...]:
    """Return every field of the index in schema order.

    This is the only list of fields. ``build_index`` creates the Tantivy schema
    from it and ``describe_schema`` describes it, so the two cannot differ.
    """
    definitions = [
        FieldDefinition(
            name, FieldKind.TEXT, tokenizer=RAW_ANALYZER, index_option="basic"
        )
        for name in IDENTIFIER_FIELDS
    ]
    definitions.append(
        FieldDefinition(
            TITLE_TOKENS_FIELD,
            FieldKind.TEXT,
            tokenizer=WHITESPACE_ANALYZER,
            index_option="freq",
        )
    )
    definitions += [
        FieldDefinition(
            name, FieldKind.TEXT, tokenizer=RAW_ANALYZER, index_option="basic"
        )
        for name in (TITLE_KEY_FIELD, *BIBLIO_FIELDS)
    ]
    definitions.append(FieldDefinition(YEAR_FIELD, FieldKind.INTEGER))
    definitions.append(
        FieldDefinition(RECORD_FIELD, FieldKind.BYTES, stored=True, indexed=False)
    )
    return tuple(definitions)


def _add_field(builder: tantivy.SchemaBuilder, definition: FieldDefinition) -> None:
    """Add one field to the schema builder according to its definition."""
    if definition.kind is FieldKind.TEXT:
        assert definition.tokenizer is not None
        assert definition.index_option is not None
        builder.add_text_field(
            definition.name,
            stored=definition.stored,
            fast=definition.fast,
            tokenizer_name=definition.tokenizer,
            index_option=definition.index_option,
        )
    elif definition.kind is FieldKind.INTEGER:
        builder.add_integer_field(
            definition.name,
            stored=definition.stored,
            indexed=definition.indexed,
            fast=definition.fast,
        )
    elif definition.kind is FieldKind.BYTES:
        builder.add_bytes_field(
            definition.name,
            stored=definition.stored,
            indexed=definition.indexed,
            fast=definition.fast,
        )
    else:
        raise ValueError(f"unknown field kind {definition.kind!r}")


def describe_schema() -> dict[str, object]:
    """Return a JSON-serialisable description of the Tantivy schema.

    Another tool can rebuild the exact schema from it: the fields in schema
    order, the analyzers they name with their pipelines, and the schema tag.
    Options that are not listed are Tantivy's defaults (text fields keep field
    norms, the other fields do not).
    """
    fields = [
        {
            "name": d.name,
            "type": d.kind.value,
            "stored": d.stored,
            "fast": d.fast,
            "indexed": d.indexed,
            "tokenizer": d.tokenizer,
            "index_option": d.index_option,
        }
        for d in get_field_definitions()
    ]
    return {
        "schema_tag": SCHEMA_TAG,
        "fields": fields,
        "analyzers": {name: dict(p) for name, p in ANALYZER_PIPELINES.items()},
    }


def write_schema_description(out_dir: Path) -> Path:
    """Write ``describe_schema()`` as ``schema.json`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / SCHEMA_FILE
    path.write_text(
        json.dumps(describe_schema(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path


def build_index(
    works: Iterable[Work], corpus_hash: CorpusHash, out_dir: Path
) -> TantivyIndex:
    """Build an index from the works of a corpus.

    Parameters
    ----------
    works:
        The works to index.
    corpus_hash:
        Hash of the corpus; stored with the index.
    out_dir:
        Directory in which the index is created.

    Raises
    ------
    CheckError:
        If two works have the same OpenAlex id. Works that share a DOI or an
        arXiv id are allowed, because identity buckets group them later.

    The file with the corpus hash is removed first and written last, so an
    index whose build was interrupted can never be loaded.
    """
    builder = tantivy.SchemaBuilder()
    for definition in get_field_definitions():
        _add_field(builder, definition)
    out_dir.mkdir(parents=True, exist_ok=True)
    hash_path = out_dir / CORPUS_HASH_FILE
    hash_path.unlink(missing_ok=True)
    _OPEN_INDEXES.pop(out_dir.resolve(), None)
    index = tantivy.Index(builder.build(), path=str(out_dir), reuse=False)
    writer = index.writer(heap_size=WRITER_HEAP_BYTES)
    seen_ids: set[OpenAlexId] = set()
    for work in works:
        if work.work_id in seen_ids:
            raise CheckError(f"duplicate work id {work.work_id} in the corpus")
        seen_ids.add(work.work_id)
        writer.add_document(_to_document(work))
    writer.commit()
    writer.wait_merging_threads()
    _write_stamp(out_dir, corpus_hash)
    return TantivyIndex(out_dir, corpus_hash)


_TANTIVY_TYPES = {
    FieldKind.TEXT: "text",
    FieldKind.INTEGER: "i64",
    FieldKind.BYTES: "bytes",
}


def _write_stamp(index_dir: Path, corpus_hash: CorpusHash) -> None:
    """Write the file with the corpus hash and the schema tag, atomically."""
    hash_path = index_dir / CORPUS_HASH_FILE
    temp_path = index_dir / f".{hash_path.name}.{uuid.uuid4().hex}.tmp"
    stamp = {HASH_KEY: corpus_hash, TAG_KEY: SCHEMA_TAG}
    temp_path.write_text(json.dumps(stamp), encoding="utf-8")
    temp_path.replace(hash_path)


def check_index_schema(index_dir: Path) -> None:
    """Check that the schema of an existing index is the one of this code.

    The schema is read from the ``meta.json`` that Tantivy keeps in the index
    directory and compared field by field (names, order, type, stored, fast,
    indexed, tokenizer, index option) with ``get_field_definitions``.

    Raises
    ------
    CheckError:
        If the directory holds no index or the schema differs.
    """
    meta_path = index_dir / "meta.json"
    if not meta_path.is_file() or not tantivy.Index.exists(str(index_dir)):
        raise CheckError(f"no complete index at {index_dir}")
    try:
        built = json.loads(meta_path.read_text(encoding="utf-8"))["schema"]
    except (ValueError, KeyError) as error:
        raise CheckError(f"unreadable meta.json in {index_dir}: {error}") from error
    definitions = get_field_definitions()
    if [b.get("name") for b in built] != [d.name for d in definitions]:
        raise CheckError(f"index {index_dir} has other fields than this code")
    for definition, field_meta in zip(definitions, built, strict=True):
        options = field_meta.get("options", {})
        indexing = options.get("indexing") or {}
        if definition.kind is FieldKind.TEXT:
            actual = (indexing.get("tokenizer"), indexing.get("record"), True)
        else:
            actual = (None, None, options.get("indexed"))
        expected = (definition.tokenizer, definition.index_option, definition.indexed)
        if (
            field_meta.get("type") != _TANTIVY_TYPES[definition.kind]
            or options.get("stored") != definition.stored
            or options.get("fast") != definition.fast
            or actual != expected
        ):
            raise CheckError(
                f"field {definition.name!r} of index {index_dir} differs from "
                "the schema of this code"
            )


def stamp_index(index_dir: Path, corpus_hash: CorpusHash) -> TantivyIndex:
    """Stamp an index that another tool built with the hash of its corpus.

    The stamp is the same file that ``build_index`` writes last, so
    ``load_index`` accepts the index afterwards. The schema is verified first;
    nothing is written if it differs. Any older stamp is replaced.

    Raises
    ------
    CheckError:
        If the directory holds no index or its schema differs (see
        ``check_index_schema``).
    """
    check_index_schema(index_dir)
    _OPEN_INDEXES.pop(index_dir.resolve(), None)
    _write_stamp(index_dir, corpus_hash)
    return TantivyIndex(index_dir, corpus_hash)


def load_index(path: Path, expected_corpus_hash: CorpusHash) -> TantivyIndex:
    """Open an existing index and verify that it matches the corpus.

    Parameters
    ----------
    path:
        Directory of the index.
    expected_corpus_hash:
        Hash of the corpus that the caller is working with.

    Raises
    ------
    CheckError:
        If the index was built from a different corpus, or with a different
        index layout or normalisation than this code uses, or if the
        directory holds no complete index.
    """
    corpus_hash_path = path / CORPUS_HASH_FILE
    if not corpus_hash_path.is_file() or not tantivy.Index.exists(str(path)):
        raise CheckError(f"no complete index at {path}")
    try:
        stamp = Fields(loads_strict(corpus_hash_path.read_text(encoding="utf-8")))
        stored_hash = stamp.get_str(HASH_KEY)
        stored_tag = stamp.get_str(TAG_KEY)
        stamp.finish()
    except ValueError as error:
        raise CheckError(f"unreadable corpus hash file in {path}: {error}") from error
    if stored_hash != expected_corpus_hash:
        raise CheckError(
            f"index {path} was built from corpus {stored_hash}, "
            f"but the corpus at hand is {expected_corpus_hash}"
        )
    if stored_tag != SCHEMA_TAG:
        raise CheckError(
            f"index {path} has the layout {stored_tag!r}, but this code "
            f"expects {SCHEMA_TAG!r}; rebuild the index"
        )
    return TantivyIndex(path, CorpusHash(stored_hash))


def find_all_by_identifier(index: TantivyIndex, identifier: str) -> tuple[Work, ...]:
    """Look up every work with one DOI or arXiv id.

    Resolution by identifier must know whether an identifier is ambiguous,
    so this returns all works that carry it, ordered by work id in
    numeric order. An empty tuple means that the corpus does not contain
    the identifier.
    """
    # A DOI starts with "10." and an arXiv id does not; both are
    # compared in lower case.
    field_name = "doi" if identifier.startswith("10.") else "arxiv_id"
    return _find_all_by_term(index, field_name, identifier.lower())


def tokenise_for_index(text: str) -> list[str]:
    """Split text into the folded words that the index stores.

    These are the words of ``tokenise``; in addition a word that contains ä,
    ö or ü follows with its spelling as ``ae``, ``oe`` or ``ue``, so that the
    index finds Müller by Muller, Mueller and Müller. The query side uses
    ``tokenise`` alone, so a word without an umlaut is never expanded.
    """
    words: list[str] = []
    for raw in NON_WORD.split(text):
        words.extend(tokenise(raw))
        if any(c in "äöü" for c in unicodedata.normalize("NFKC", raw).casefold()):
            words.extend(tokenise(spell_umlauts_out(raw)))
    return words


def search_title_tokens(
    index: TantivyIndex, tokens: Sequence[str], limit: int
) -> tuple[Candidate, ...]:
    """Search the folded titles for the given tokens, best score first.

    Every token is one optional term on the folded title field only, scored
    by BM25. ``tokens`` must already be folded with ``tokenise``. Hits are
    returned in the order of Tantivy; ties are not handled here.

    Raises
    ------
    ValueError:
        If ``limit`` is smaller than 1.
    """
    if limit < 1:
        raise ValueError(f"limit must be at least 1, got {limit}")
    unique = sorted(set(tokens))
    if not unique:
        return ()
    opened = _open(index)
    query = tantivy.Query.boolean_query(
        [
            (
                tantivy.Occur.Should,
                tantivy.Query.term_query(opened.schema, TITLE_TOKENS_FIELD, token),
            )
            for token in unique
        ]
    )
    return _scored_works(opened, query, limit)


def find_by_work_id(index: TantivyIndex, work_id: OpenAlexId) -> Work | None:
    """Look up one work by its OpenAlex id.

    Returns
    -------
    Work | None:
        The full work record, or ``None`` if the corpus does not contain it.
    """
    works = _find_all_by_term(index, "work_id", work_id)
    return works[0] if works else None


def find_by_title_key(index: TantivyIndex, key: str) -> tuple[Work, ...]:
    """Look up every work whose normalised title equals ``key``.

    The retrieval must see every corpus work with the cited title, not
    only the best BM25 hits, so this is a whole-string lookup in the raw
    ``title_key`` field, which holds ``core.text.normalise_title(title)`` of
    each work. The caller passes the key already normalised with the same
    function; it is not normalised again here.

    Parameters
    ----------
    index:
        The index to look in.
    key:
        The normalised title. The empty key never matches (works with an
        empty normalised title are not indexed under any key) and gives ``()``.

    Returns
    -------
    tuple[Work, ...]:
        All works with this key, ordered by work id in numeric order,
        so the answer is deterministic. At most ``MAX_TITLE_KEY_HITS``
        works are returned; if there are more, a warning is logged and the
        result holds only the hits that the index delivered first, still
        sorted.
    """
    if not key:
        return ()
    opened = _open(index)
    query = tantivy.Query.term_query(opened.schema, TITLE_KEY_FIELD, key)
    searcher = opened.searcher()
    # One more than the cap, to see whether the cap cuts.
    hits = searcher.search(query, limit=MAX_TITLE_KEY_HITS + 1).hits
    if len(hits) > MAX_TITLE_KEY_HITS:
        LOGGER.warning(
            "title key %r has more than %d works; only %d are returned",
            key,
            MAX_TITLE_KEY_HITS,
            MAX_TITLE_KEY_HITS,
        )
        hits = hits[:MAX_TITLE_KEY_HITS]
    works = [_from_document(searcher.doc(address)) for _score, address in hits]
    return tuple(sorted(works, key=lambda work: openalex_id_order(work.work_id)))


def find_by_biblio(
    index: TantivyIndex, volume: str, first_page: str, year: int | None
) -> tuple[Work, ...]:
    """Look up every work with this volume and first page.

    The lookup is exact in the raw ``volume`` and ``first_page`` fields,
    which hold ``core.text.normalise_biblio_token`` of the work's values. If
    a year is given, the work's year must lie within ``YEAR_TOLERANCE`` of
    it, and a work without a year is not found.

    Parameters
    ----------
    index:
        The index to look in.
    volume, first_page:
        The cited volume and first page, already normalised with
        ``normalise_biblio_token``; they are not normalised again here. An
        empty value never matches and gives ``()``.
    year:
        The cited year, or ``None`` to ignore the year.

    Returns
    -------
    tuple[Work, ...]:
        The works that match, ordered by work id in numeric order. At most
        ``MAX_BIBLIO_HITS`` works are returned; if there are more, a warning
        is logged.
    """
    if not volume or not first_page:
        return ()
    opened = _open(index)
    schema = opened.schema
    parts = [
        (tantivy.Occur.Must, tantivy.Query.term_query(schema, "volume", volume)),
        (
            tantivy.Occur.Must,
            tantivy.Query.term_query(schema, "first_page", first_page),
        ),
    ]
    if year is not None:
        years = tantivy.Query.range_query(
            schema,
            YEAR_FIELD,
            tantivy.FieldType.Integer,
            year - YEAR_TOLERANCE,
            year + YEAR_TOLERANCE,
            use_inverted_index=True,
        )
        parts.append((tantivy.Occur.Must, years))
    searcher = opened.searcher()
    # One more than the cap, to see whether the cap cuts.
    hits = searcher.search(
        tantivy.Query.boolean_query(parts), limit=MAX_BIBLIO_HITS + 1
    ).hits
    if len(hits) > MAX_BIBLIO_HITS:
        LOGGER.warning(
            "volume %r and page %r have more than %d works; only %d are returned",
            volume,
            first_page,
            MAX_BIBLIO_HITS,
            MAX_BIBLIO_HITS,
        )
        hits = hits[:MAX_BIBLIO_HITS]
    works = [_from_document(searcher.doc(address)) for _score, address in hits]
    return tuple(sorted(works, key=lambda work: openalex_id_order(work.work_id)))


def _scored_works(
    opened: tantivy.Index, query: tantivy.Query, limit: int, count: bool = True
) -> tuple[Candidate, ...]:
    """Run a query and return the hits as candidates, best score first.

    ``count=False`` skips counting the total number of matches, which the
    metadata search does not need.
    """
    searcher = opened.searcher()
    hits = searcher.search(query, limit=limit, count=count).hits
    return tuple(
        Candidate(_from_document(searcher.doc(address)), float(score))
        for score, address in hits
    )


def _open(index: TantivyIndex) -> tantivy.Index:
    """Open the index of a handle, reusing an earlier open of the same path."""
    key = index.path.resolve()
    if key not in _OPEN_INDEXES:
        _OPEN_INDEXES[key] = tantivy.Index.open(str(index.path))
    return _OPEN_INDEXES[key]


def get_index_fields(work: Work) -> dict[str, list[str | int]]:
    """Return the field values of the index document of one work.

    This is the single place that decides which text goes into which field
    of the index. The result maps a field name to the list of its values and
    holds exactly what the Tantivy document of the work receives, so another
    tool can load it without repeating any text logic. Fields without a value
    are left out. The mapping is plain JSON: strings, and integers for the
    year, which stay integers.

    The record field holds the stored work record as a string, the JSON text
    of ``work_to_dict``. That text is always UTF-8 JSON, so no base64 is
    needed; ``_to_document`` encodes it to bytes for the bytes field.

    Parameters
    ----------
    work:
        The work to index.

    Returns
    -------
    fields: dict[str, list[str | int]]
        The values of every field that the work has a value for.
    """
    fields: dict[str, list[str | int]] = {"work_id": [work.work_id]}
    if work.title is not None:
        fields[TITLE_TOKENS_FIELD] = [" ".join(tokenise_for_index(work.title))]
        if title_key := normalise_title(work.title):
            fields[TITLE_KEY_FIELD] = [title_key]
    if work.doi is not None:
        fields["doi"] = [work.doi.lower()]
    if work.arxiv_id is not None:
        fields["arxiv_id"] = [work.arxiv_id.lower()]
    if work.year is not None:
        fields[YEAR_FIELD] = [work.year]
    for name in BIBLIO_FIELDS:
        value = getattr(work, name)
        if value is not None and name in NORMALISED_BIBLIO_FIELDS:
            value = normalise_biblio_token(value)
        if value:
            fields[name] = [value]
    fields[RECORD_FIELD] = [json.dumps(work_to_dict(work), ensure_ascii=False)]
    return fields


# Works whose index documents are hashed by ``get_text_fingerprint``. They cover
# accents, ligatures, LaTeX, name orders, missing fields and identifiers in
# mixed case, so a change of any text preparation changes at least one document.
_PROBE_WORKS = (
    Work(OpenAlexId("W1")),
    Work(
        OpenAlexId("W2"),
        title="Über die Elektrodynamik bewegter Körper: Müller's \u00c9tude",
        authors=("Creutz, M.", "Albert Einstein", "Šimůnek Jiří", "de la Cruz"),
        venue="Annalen der Physik (Leipzig), Vol. 17",
        year=1905,
        doi="10.1002/ANDP.19053221004",
        arxiv_id="HEP-LAT/0001001",
    ),
    Work(OpenAlexId("W3"), title="The \ufb01nal $\\alpha$-decay -- a re-evaluation?"),
    Work(OpenAlexId("W4"), title="   ", authors=("",), venue="---", year=0),
    Work(OpenAlexId("W5"), title="Ǆ ﬃ ½ \u2160 Ａｂｃ", authors=("O'Brien, P. Q.",)),
    Work(OpenAlexId("W6"), authors=("Madonna",), arxiv_id="2101.00001V2"),
    Work(OpenAlexId("W7"), title="Naïve Bayes\tand\nthe  “Quotes”", venue="J. Ünï"),
    Work(OpenAlexId("W8"), title="日本語のタイトル Ελληνικά Кириллица", year=2020),
)


def get_text_fingerprint() -> str:
    """Return a hash of the index documents of a few fixed probe works.

    The cache key of the index contains it, so a change of the text
    preparation (``get_index_fields`` and everything it calls) gives a new key
    without anybody having to raise ``SCHEMA_TAG``.
    """
    digest = hashlib.sha256()
    for work in _PROBE_WORKS:
        fields = get_index_fields(work)
        digest.update(json.dumps(fields, sort_keys=True).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def _to_document(work: Work) -> tantivy.Document:
    """Build the index document of one work from its field values."""
    document = tantivy.Document()
    for name, values in get_index_fields(work).items():
        for value in values:
            if isinstance(value, int):
                document.add_integer(name, value)
            elif name == RECORD_FIELD:
                document.add_bytes(name, value.encode("utf-8"))
            else:
                document.add_text(name, value)
    return document


def _from_document(document: tantivy.Document) -> Work:
    """Rebuild the work that was stored with a document."""
    stored = document.get_first(RECORD_FIELD)
    if not isinstance(stored, bytes):
        raise CheckError("an indexed document has no stored work record")
    return work_from_fields(Fields(loads_strict(stored.decode("utf-8"))))


def _find_all_by_term(
    index: TantivyIndex, field_name: str, value: str
) -> tuple[Work, ...]:
    """Return the works whose identifier field equals ``value``.

    The works are ordered by work id in numeric order.
    """
    opened = _open(index)
    query = tantivy.Query.term_query(opened.schema, field_name, value)
    searcher = opened.searcher()
    hits = searcher.search(query, limit=MAX_IDENTIFIER_DUPLICATES).hits
    works = [_from_document(searcher.doc(address)) for _score, address in hits]
    return tuple(sorted(works, key=lambda work: openalex_id_order(work.work_id)))
