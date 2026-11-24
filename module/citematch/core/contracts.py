"""Shared vocabulary that every citematch component imports.

This module defines the data that flows between the pipeline stages:
identifier types, the exception hierarchy, small enumerations, and the
immutable records (bibliography entries, extracted fields, OpenAlex
works, decisions, gold labels, evaluation rows). It exists so that
no component has to import another component just to name a type, and
so that the type checker can verify every hand-over between stages.

Nothing here performs work. The only behaviour is a small consistency
check in two records that rejects impossible combinations, for example
a successful match that carries no work.

Records are JSONL (see ``storage/jsonl.py``). A candidate is a work and an
optional score. The error types are separate types, with no status
envelope. The set of identifier schemes is a closed enum.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NewType, Protocol

# ---------------------------------------------------------------- IDs

EntryId = NewType("EntryId", str)
"""Identifier of one unarXive bibliography entry: ``<paper_id>#<bib_key>``.

The paper id is the top-level ``paper_id`` of the paper's JSON line and the
bib key is the 40-character hexadecimal key of the entry in the paper's
``bib_entries`` dictionary, e.g. ``1809.10617#`` followed by that key. Build
and split it only with ``make_entry_id`` and ``split_entry_id``.
"""

OpenAlexId = NewType("OpenAlexId", str)
"""Identifier of one OpenAlex work in short form, e.g. ``W2594096834``.

The long URL form is converted to the short form once, when the OpenAlex data
is ingested; no other component sees the long form. This is the primary
key of the corpus.
"""

CorpusHash = NewType("CorpusHash", str)
"""Content hash of a corpus; ties an index to the corpus it indexes."""

BucketId = NewType("BucketId", str)
"""Identifier of one identity bucket (see ``IdentityBucket``)."""

CacheKey = NewType("CacheKey", str)
"""Key of one cached LLM answer: sha256 hex of prompt version and request body.

See ``linking.extract.make_cache_key`` for the exact input of the hash.
"""


def openalex_id_order(work_id: OpenAlexId) -> tuple[int, int, str]:
    """Return the sort key that orders work ids numerically.

    ``W45`` sorts before ``W123``. An id that is not
    ``W`` followed by digits sorts after all numeric ids, in string order, so
    the order stays total and deterministic.
    """
    digits = work_id[1:]
    if work_id[:1] == "W" and digits.isascii() and digits.isdigit():
        return (0, int(digits), "")
    return (1, 0, work_id)


def make_entry_id(paper_id: str, bib_key: str) -> EntryId:
    """Join a paper id and a bibliography key into an entry id.

    Prep and export both use this function, so that the two sides can never
    disagree on the form of the id.

    Parameters
    ----------
    paper_id:
        The ``paper_id`` of the unarXive paper.
    bib_key:
        The key of the entry in the paper's ``bib_entries`` dictionary.

    Returns
    -------
    EntryId:
        ``<paper_id>#<bib_key>``.
    """
    return EntryId(f"{paper_id}#{bib_key}")


def split_entry_id(entry_id: EntryId) -> tuple[str, str]:
    """Split an entry id into its paper id and its bibliography key.

    The split is made at the last ``#`` (``rsplit("#", 1)``), the inverse of
    ``make_entry_id``. An id without ``#`` is not an entry id at all, so the
    function raises ``ValueError``. Readers that call it on a stored line
    wrap that error into a ``RecordFormatError`` that names the file and the
    line, so the caller sees the storage location and not a bare ``ValueError``.

    Returns
    -------
    tuple[str, str]:
        The paper id and the bib key.

    Raises
    ------
    ValueError:
        If the id contains no ``#``.
    """
    paper_id, separator, bib_key = entry_id.rpartition("#")
    if not separator:
        raise ValueError(f"not an entry id, no '#' found: {entry_id!r}")
    return paper_id, bib_key


# ---------------------------------------------------------------- errors


class CitematchError(Exception):
    """Root of the exception hierarchy; every error we raise derives from it."""


class ConfigError(CitematchError):
    """The configuration or a parameter is invalid."""


class CheckError(CitematchError):
    """A consistency check before the work started failed.

    Example: an index was built from a different corpus than the one given.
    """


class StageHaltError(CitematchError):
    """A whole stage must stop, for example because too many items failed.

    The error carries the rows processed so far in ``rows`` (error rows
    included), so that no work is lost. The stage script catches it, writes
    the rows to ``<output>.halted.jsonl``, logs the message, exits with a
    non-zero status and never writes the regular output file, so Snakemake
    sees the job as failed and the halted file cannot be mistaken for a
    finished result.

    Attributes
    ----------
    rows:
        The rows of the items processed before the halt, in item order;
        empty if the halt has no partial result.
    """

    def __init__(self, message: str, rows: Sequence[object] = ()) -> None:
        """Remember the message and the rows processed so far."""
        super().__init__(message)
        self.rows: tuple[object, ...] = tuple(rows)


class InvariantError(CitematchError):
    """A record was constructed in a state that must not exist."""


class ItemError(CitematchError):
    """Processing a single entry failed; the stage continues with the rest.

    The pipeline catches it and writes an error row for that entry.
    """


class TransientItemError(ItemError):
    """The entry failed for a reason that may disappear on retry."""


class PermanentItemError(ItemError):
    """The entry failed for a reason that a retry will not fix."""


class RecordFormatError(CitematchError):
    """A stored record is invalid; the message names the file and line.

    Every typed reader in ``storage`` raises this error when a line has the
    wrong shape, an unknown enum value, a malformed identifier, or breaks
    the invariants of its record type. It is how a mismatch between two
    steps becomes visible at the step that reads the data. The line number
    counts from 1, the first line of the file being line 1.
    """

    def __init__(self, path: Path, line: int, reason: str) -> None:
        """Remember where the problem is and describe it."""
        super().__init__(f"{path}:{line}: {reason}")
        self.path = path
        self.line = line
        self.reason = reason


class MalformedExtractionError(PermanentItemError):
    """The language model answered with missing or wrongly typed fields."""


# ---------------------------------------------------------------- client seam


@dataclass(frozen=True)
class ExtractionAnswer:
    """The answer of one language-model request.

    Attributes
    ----------
    text:
        The content of the first choice of the chat completion.
    model:
        The model name the service reports; stored in the cache line.
    system_fingerprint:
        The fingerprint of the serving system, empty if the service gives
        none. A change of the fingerprint within one run is a reason to
        halt the stage, because the answers are no longer comparable.
    """

    text: str
    model: str
    system_fingerprint: str


class ExtractionClient(Protocol):
    """Sends one request body to the language model and returns its answer.

    This is the seam that lets extraction run without a network: the real
    implementation posts the body to the configured endpoint, a test passes
    a fake. The cache lives outside the client, so a client is only asked
    on a cache miss.
    """

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        """Send ``body`` (see ``linking.extract.build_request_body``).

        Raises
        ------
        TransientItemError:
            If a retry may help (rate limit, server error, timeout).
        PermanentItemError:
            If a retry will not help (rejected request, malformed response).
        """
        ...


# ---------------------------------------------------------------- enums


class KeyScheme(StrEnum):
    """The identifier scheme of a ``WorkKey``."""

    OPENALEX = "openalex"
    DOI = "doi"
    ARXIV = "arxiv"


class ErrorKind(StrEnum):
    """Category of a caught ``ItemError``, stored in the error row."""

    TRANSIENT = "transient"
    PERMANENT = "permanent"
    MALFORMED_EXTRACTION = "malformed_extraction"


class LogLevel(StrEnum):
    """Detail setting that decides how many candidates a result keeps."""

    WARNING = "warning"
    INFO = "info"
    DEBUG = "debug"


class CacheStore(StrEnum):
    """How the answer cache of the extraction step is stored."""

    FILES = "files"
    SQLITE = "sqlite"


class RetrievalMode(StrEnum):
    """How retrieval searches the index for candidates.

    ``TITLE_BM25`` searches the folded title only; it is the default.
    ``EXACT_TITLE`` is the exact-name baseline: it returns every corpus work
    whose normalised title equals the citation's, with no fuzzy search. The
    variants are kept side by side so that a benchmark can compare them.
    ``BIBLIO`` is the exact
    bibliographic lookup: it returns the works that share the volume and first
    page read from the reference text, the year within one year if one was
    extracted, and the surname of the first author. It needs no title.
    """

    TITLE_BM25 = "title_bm25"
    EXACT_TITLE = "exact_title"
    BIBLIO = "biblio"


class RetrievalStatus(StrEnum):
    """What happened when candidates were retrieved for one entry.

    OK means candidates were retrieved (possibly none). SKIPPED means no
    retrieval was needed: the entry was resolved by identifier or has no
    usable title. ERROR means retrieval failed for this entry.
    """

    OK = "ok"
    SKIPPED = "skipped"
    ERROR = "error"


class DecisionStatus(StrEnum):
    """What happened when one entry was matched.

    OK means a work was chosen. NO_MATCH means the entry is not linked:
    it has no usable title, retrieval found no candidates, or the evidence
    is too weak to choose. ERROR means processing the entry failed.
    """

    OK = "ok"
    NO_MATCH = "no_match"
    ERROR = "error"


class ExtractStatus(StrEnum):
    """What happened when fields were extracted for one entry."""

    OK = "ok"
    NO_RESULT = "no_result"
    ERROR = "error"


class Outcome(StrEnum):
    """The outcome of one entry in an evaluation; the values are the output strings."""

    CORRECT = "correct"
    WRONG = "wrong"
    UNLINKED = "unlinked"
    ERROR = "error"


class TitleProblem(StrEnum):
    """Why an extracted title was judged implausible.

    ``AUTHOR_LIST`` means that the title consists of author names, and
    ``VENUE_NUMBERS`` that it consists of venue words and numbers.
    """

    AUTHOR_LIST = "author_list"
    VENUE_NUMBERS = "venue_numbers"


class TitleCheckOutcome(StrEnum):
    """What the corrective request made of an implausible title.

    ``CORRECTED`` means that the second answer has a plausible title, which
    is used. ``DROPPED`` means that it has none, so the entry is title-less.
    """

    CORRECTED = "corrected"
    DROPPED = "dropped"


# ---------------------------------------------------------------- records


@dataclass(frozen=True)
class WorkKey:
    """Identifies a work in any supported scheme.

    The corpus is keyed by OpenAlex ids, but a gold label or a prediction
    may name a work that OpenAlex does not contain (a crosslink), for
    example by DOI or arXiv id. ``value`` is stored in the normal form of
    its scheme; the normal form of each scheme is fixed.

    Attributes
    ----------
    scheme:
        The identifier scheme.
    value:
        The identifier in that scheme, e.g. ``W2594096834`` for OpenAlex.
    """

    scheme: KeyScheme
    value: str


@dataclass(frozen=True)
class ErrorInfo:
    """Description of a failure, stored in an error row instead of a result."""

    kind: ErrorKind
    error_type: str
    message: str


@dataclass(frozen=True)
class BibEntry:
    """One prepared bibliography entry taken from a unarXive paper.

    Attributes
    ----------
    entry_id:
        Identifier of the entry (``paper_id#bib_key``, see ``EntryId``).
    raw:
        The raw reference text exactly as it appears in the paper.
    contained_arxiv_ids:
        The arXiv identifiers that unarXive found in the entry, taken from
        its ``contained_arXiv_ids`` field. unarXive stores a list of
        dictionaries ``{id, text, start, end}`` there; Prep flattens it to
        the ``id`` of each dictionary. ``resolve_ids`` uses them first.
    contained_links:
        The links that unarXive found in the entry, taken from its
        ``contained_links`` field. unarXive stores a list of dictionaries
        ``{url, text, start, end}`` there, where ``url`` may be ``None``;
        Prep flattens it to the ``url`` of each dictionary and drops the
        ``None`` ones.
    """

    entry_id: EntryId
    raw: str
    contained_arxiv_ids: tuple[str, ...]
    contained_links: tuple[str, ...]


@dataclass(frozen=True)
class TitleCheck:
    """The record of a title that failed the plausibility check.

    ``first_title`` is the implausible title of the first answer,
    ``retry_title`` the title of the answer to the corrective request (``None``
    if that answer has no title), and ``retry_cache_key`` the cache key of the
    corrective request.
    """

    problem: TitleProblem
    first_title: str
    retry_title: str | None
    retry_cache_key: CacheKey
    outcome: TitleCheckOutcome


@dataclass(frozen=True)
class Extraction:
    """Bibliographic fields the language model extracted from one entry.

    A field is ``None`` when the model found nothing for it. ``error`` is
    set exactly when ``status`` is ERROR. ``title_check`` is set when the
    title of the first answer failed the plausibility check; the fields then
    come from the answer to the corrective request, while ``cache_key`` stays
    the key of the first request.
    """

    entry_id: EntryId
    status: ExtractStatus = ExtractStatus.OK
    title: str | None = None
    authors: tuple[str, ...] | None = None
    venue: str | None = None
    year: int | None = None
    cache_key: CacheKey | None = None
    error: ErrorInfo | None = None
    title_check: TitleCheck | None = None

    def __post_init__(self) -> None:
        """Check that ``error`` is set exactly when the status is ERROR.

        Raises
        ------
        InvariantError:
            If the status and the error field contradict each other.
        """
        if (self.status is ExtractStatus.ERROR) != (self.error is not None):
            raise InvariantError("error is set exactly when status is ERROR")


@dataclass(frozen=True)
class Work:
    """One OpenAlex work as stored in the corpus.

    Every field except the identifier is ``None`` when OpenAlex has no
    value for it.
    """

    work_id: OpenAlexId
    title: str | None = None
    authors: tuple[str, ...] | None = None
    venue: str | None = None
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    pubmed_id: str | None = None
    pmc_id: str | None = None
    cited_by_count: int | None = None
    volume: str | None = None
    first_page: str | None = None
    last_page: str | None = None
    issn_l: str | None = None


@dataclass(frozen=True)
class Candidate:
    """A work returned by retrieval, with its search score.

    The score is ``None`` if the retrieval step produced none.
    """

    work: Work
    score: float | None = None


@dataclass(frozen=True)
class CandidateSummary:
    """Only the identifier and score of a candidate (kept at INFO level)."""

    work_id: OpenAlexId
    score: float | None = None


@dataclass(frozen=True)
class Decision:
    """The decision for one entry.

    Ties between equally good candidates are resolved inside the retrieve step
    and are not visible here. Which candidate fields are filled depends on
    the configured log level: none at WARNING, ``candidate_summary`` at
    INFO, ``candidates`` at DEBUG.
    """

    entry_id: EntryId
    status: DecisionStatus
    work_id: WorkKey | None = None
    candidates: tuple[Candidate, ...] = ()
    candidate_summary: tuple[CandidateSummary, ...] = ()
    error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        """Reject impossible combinations of fields.

        Raises
        ------
        InvariantError:
            If ``work_id`` is not set exactly when the status is OK, if
            ``error`` is not set exactly when the status is ERROR, or if
            both candidate fields are filled.
        """
        if (self.status is DecisionStatus.OK) != (self.work_id is not None):
            raise InvariantError("work_id is set exactly when status is OK")
        if (self.status is DecisionStatus.ERROR) != (self.error is not None):
            raise InvariantError("error is set exactly when status is ERROR")
        if self.candidates and self.candidate_summary:
            raise InvariantError("candidates and candidate_summary are exclusive")


@dataclass(frozen=True)
class ResolvedWork:
    """An entry whose work was found directly from a DOI or arXiv id.

    Such an entry skips extraction and matching.
    """

    entry_id: EntryId
    work: Work


@dataclass(frozen=True)
class UnarxiveIds:
    """The identifiers of one entry in the format unarXive stores.

    unarXive keeps these six fields in the ``ids`` dictionary of each
    bibliography entry. A field that is not known is the empty string, not
    ``None``; this is the one place where the format of the consumer
    overrides our usual convention of ``None`` for absence.

    Attributes
    ----------
    open_alex_id:
        The full OpenAlex URL, ``https://openalex.org/W...``.
    sem_open_alex_id:
        The matching SemOpenAlex URL, ``https://semopenalex.org/work/W...``.
    pubmed_id, pmc_id, doi, arxiv_id:
        The corresponding identifiers of the work (in the value form of its scheme).
    """

    open_alex_id: str = ""
    sem_open_alex_id: str = ""
    pubmed_id: str = ""
    pmc_id: str = ""
    doi: str = ""
    arxiv_id: str = ""


@dataclass(frozen=True)
class LinkRow:
    """The production output for one entry, as unarXive expects it.

    This is the resource handed to the next unarXive pipeline stage. Every
    input entry has exactly one row. An entry that could not be linked has
    an ``ids`` record whose fields are all empty. The row carries no
    reason for a missing link; reasons are kept only in the decisions
    and the debug output.
    """

    entry_id: EntryId
    ids: UnarxiveIds


@dataclass(frozen=True)
class IdentityBucket:
    """A group of keys that denote the same work.

    A work can be found more than once or under different identifiers (an
    OpenAlex id, a DOI, an arXiv id, duplicate records). The bucket tool
    (``tools/openalex-subset/BuildIdentityBuckets.py``) groups such keys into
    one bucket with its unification technique and writes the buckets next to
    the corpus. Evaluation counts a prediction as correct if prediction and
    gold lie in the same bucket.

    Attributes
    ----------
    bucket_id:
        Identifier of the bucket.
    members:
        All keys that belong to the bucket.
    """

    bucket_id: BucketId
    members: tuple[WorkKey, ...]


@dataclass(frozen=True)
class GoldLabel:
    """The human-verified work for one entry (the benchmark answer).

    The work may be outside OpenAlex, hence a ``WorkKey``.
    """

    entry_id: EntryId
    work_id: WorkKey


@dataclass(frozen=True)
class VersionClass:
    """A gold work together with other versions of the same work.

    A version is a different work record, such as the journal version of a
    preprint. This differs from an ``IdentityBucket``, which groups keys of
    one and the same work. Version classes do not feed into bucket building.

    A prediction counts as correct in the version-aware accuracy (the
    headline metric) if it lies in the identity bucket of the gold work or
    in the identity bucket of any listed member.
    """

    gold: WorkKey
    members: tuple[WorkKey, ...]


@dataclass(frozen=True)
class TantivyIndex:
    """Handle to a built search index on disk.

    The handle lives in the core package so that every step that queries
    the index can name the type without importing another step.

    Attributes
    ----------
    path:
        Directory of the index.
    corpus_hash:
        Hash of the corpus the index was built from.
    """

    path: Path
    corpus_hash: CorpusHash


@dataclass(frozen=True)
class StepTiming:
    """What one step of the retrieval chain did in one chunk.

    ``step`` is the name of the retrieval mode of the step. ``seconds`` is
    the wall time of its search and decision, ``entries_in`` the number of
    entries it worked on, and the three counts say how its decisions came out.
    """

    step: str
    seconds: float
    entries_in: int
    ok: int
    no_match: int
    error: int


@dataclass(frozen=True)
class StepAssignment:
    """Which step of the retrieval chain decided one entry.

    ``decided_by`` is ``resolve_ids`` for an entry resolved by identifier,
    the name of a retrieval mode for an entry that a step linked or that
    failed there, and ``None`` for an entry that no step decided (it had no
    match in every step).
    """

    entry_id: EntryId
    decided_by: str | None


@dataclass(frozen=True)
class RetrievalResult:
    """The candidates retrieved for one entry; the file for the recall evaluations.

    ``error`` is set exactly when ``status`` is ERROR.
    """

    entry_id: EntryId
    status: RetrievalStatus
    candidates: tuple[Candidate, ...] = ()
    error: ErrorInfo | None = None

    def __post_init__(self) -> None:
        """Check that ``error`` is set exactly when the status is ERROR.

        Raises
        ------
        InvariantError:
            If the status and the error field contradict each other.
        """
        if (self.status is RetrievalStatus.ERROR) != (self.error is not None):
            raise InvariantError("error is set exactly when status is ERROR")
