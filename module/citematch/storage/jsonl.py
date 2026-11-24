"""Reading and writing of the files that the steps exchange.

Snakemake connects the steps through files. This module is the only
place that knows the record file formats: one JSONL file per record type and
the configuration file. Keeping all file access here means the steps
themselves work on typed records only. Writers create the file atomically, so
an interrupted run never leaves a half-written output behind. They refuse
numbers that JSON cannot hold (NaN and infinity) with a ``ValueError``.

These readers are also the only check that the output of one step fits the
input of the next. Each reader validates every line on load (shape, enum
values, identifier forms and the invariants of the record) and fails with a
``RecordFormatError`` that names the file and the line. Validation is line
by line, and the first bad line is the one reported; the reader does not
continue past it. Line numbers count from 1. A JSON object that repeats a key
is invalid. A malformed entry id on a line (no ``#``, an empty paper id or an
empty bib key) is reported the same way, as a ``RecordFormatError`` for that
line, even though ``split_entry_id`` itself raises a ``ValueError``.
Records are JSONL, written and read by hand-written parsers, with one file
per record type between steps.
"""

from __future__ import annotations

import dataclasses
import gzip
import io
import json
import os
import uuid
from collections.abc import (
    Callable,
    Generator,
    Hashable,
    Iterable,
    Sequence,
)
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import yaml

from citematch.core.config import ExtractParams, PipelineConfig, RetrievalStep
from citematch.core.constants import (
    DEFAULT_KEEP_TOP_K,
    LEGACY_ABSTAIN_STATUS,
    SNAKEMAKE_PATH_KEYS,
)
from citematch.core.contracts import (
    BibEntry,
    BucketId,
    CacheKey,
    CacheStore,
    Candidate,
    CandidateSummary,
    ConfigError,
    Decision,
    DecisionStatus,
    EntryId,
    ErrorInfo,
    ErrorKind,
    Extraction,
    ExtractStatus,
    GoldLabel,
    IdentityBucket,
    InvariantError,
    KeyScheme,
    LogLevel,
    RecordFormatError,
    ResolvedWork,
    RetrievalMode,
    RetrievalResult,
    RetrievalStatus,
    StepAssignment,
    StepTiming,
    TitleCheck,
    TitleCheckOutcome,
    TitleProblem,
    VersionClass,
    WorkKey,
    split_entry_id,
)
from citematch.storage.records import (
    Fields,
    loads_strict,
    to_short_work_id,
    work_from_fields,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


# Records are written as one JSON object per line, with the field names of
# the dataclasses as keys, and read back by the hand-written parsers below.
# Unknown and missing keys are errors.


class _StrictLoader(yaml.SafeLoader):
    """A safe YAML loader that refuses a mapping with a repeated key."""

    def construct_mapping(
        self, node: yaml.MappingNode, deep: bool = False
    ) -> dict[Hashable, object]:
        """Build a mapping like the base class, but reject duplicate keys."""
        seen: set[Hashable] = set()
        for key_node, _value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise ValueError(f"duplicate key {key!r}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


@contextmanager
def open_atomic_text(
    path: Path, compresslevel: int = 1
) -> Generator[TextIO]:
    """Open a text stream whose content replaces ``path`` only on success.

    The stream writes to a temporary file next to ``path``. If the ``with``
    block ends normally, the temporary file is renamed over ``path``; if it
    raises, the temporary file is removed and any existing ``path`` stays
    untouched. The parent directory must exist. The file gets the permissions
    that the umask allows for a normal file, as if it had been created
    directly. The encoding is UTF-8. If ``path`` ends in ``.gz``, the text is
    compressed with gzip on the fly, at ``compresslevel`` (1 is fastest, 9 is
    smallest). The gzip header holds no time, so equal text gives equal bytes.
    """
    temp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with ExitStack() as stack:
            raw = stack.enter_context(os.fdopen(descriptor, "wb"))
            if path.suffix == ".gz":
                # The header time stays 0, so that the same text always gives
                # the same bytes, whenever the file is written.
                compressed = gzip.GzipFile(
                    fileobj=raw, mode="wb", compresslevel=compresslevel, mtime=0
                )
                stream: TextIO = io.TextIOWrapper(compressed, encoding="utf-8")
            else:
                stream = io.TextIOWrapper(raw, encoding="utf-8")
            # Closing the text layer flushes it; the stack then closes the
            # file below it. The gzip layer does not close ``raw`` itself.
            stack.callback(stream.close)
            yield stream
        temp_path.replace(path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise


def _write_records(path: Path, records: Iterable[DataclassInstance]) -> None:
    """Write one JSON line per record, replacing the file atomically.

    A NaN or infinite number raises ``ValueError`` and leaves any existing
    file untouched.
    """
    with open_atomic_text(path) as stream:
        for record in records:
            row = dataclasses.asdict(record)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False))
            stream.write("\n")


def _read_lines[R](
    path: Path, parse: Callable[[Fields], R], *, allow_unknown_keys: bool = False
) -> list[R]:
    """Read a JSONL file, parsing each line; the first bad line is reported.

    Keys that ``parse`` does not read are an error unless ``allow_unknown_keys``
    is set.
    """
    records: list[R] = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            try:
                fields = Fields(loads_strict(line))
                record = parse(fields)
                if not allow_unknown_keys:
                    fields.finish()
            except (ValueError, InvariantError) as error:
                raise RecordFormatError(path, line_no, str(error)) from error
            records.append(record)
    return records


def _entry_id(fields: Fields) -> EntryId:
    """Read the entry id of a line and check that it has the form of one."""
    value = EntryId(fields.get_str("entry_id"))
    paper_id, bib_key = split_entry_id(value)  # ValueError without '#'
    if not paper_id or not bib_key:
        raise ValueError(f"entry id with an empty part: {value!r}")
    return value


def _parse_key(fields: Fields) -> WorkKey:
    """Read a work key from a nested object.

    An OpenAlex value in the long URL form is stored short; an invalid one is
    rejected. DOI and arXiv values are kept as written: their normalisers
    live in ``linking.resolve_ids``, which this module must not import.
    """
    scheme = fields.get_enum("scheme", KeyScheme)
    value = fields.get_str("value")
    if scheme is KeyScheme.OPENALEX:
        value = to_short_work_id(value)  # ValueError on anything else
    key = WorkKey(scheme, value)
    fields.finish()
    return key


def _opt_work_key(fields: Fields, key: str) -> WorkKey | None:
    """Read a work key that may be ``null``."""
    nested = fields.get_opt_object(key)
    return None if nested is None else _parse_key(nested)


def _error_info(fields: Fields, key: str) -> ErrorInfo | None:
    """Read an error description that may be ``null``."""
    nested = fields.get_opt_object(key)
    if nested is None:
        return None
    info = ErrorInfo(
        nested.get_enum("kind", ErrorKind),
        nested.get_str("error_type"),
        nested.get_str("message"),
    )
    nested.finish()
    return info


def _candidates(fields: Fields, key: str) -> tuple[Candidate, ...]:
    """Read a list of candidates, each with its full work."""
    found = []
    for item in fields.get_objects(key):
        candidate = Candidate(
            work_from_fields(item.get_object("work")), item.get_opt_float("score")
        )
        item.finish()
        found.append(candidate)
    return tuple(found)


def _candidate_summaries(fields: Fields, key: str) -> tuple[CandidateSummary, ...]:
    """Read a list of candidate summaries (identifier and score)."""
    found = []
    for item in fields.get_objects(key):
        summary = CandidateSummary(
            to_short_work_id(item.get_str("work_id")), item.get_opt_float("score")
        )
        item.finish()
        found.append(summary)
    return tuple(found)


def _parse_bib(fields: Fields) -> BibEntry:
    """Parse one bibliography entry."""
    return BibEntry(
        _entry_id(fields),
        fields.get_str("raw"),
        fields.get_str_tuple("contained_arxiv_ids"),
        fields.get_str_tuple("contained_links"),
    )


def _parse_resolved(fields: Fields) -> ResolvedWork:
    """Parse one resolved work."""
    return ResolvedWork(_entry_id(fields), work_from_fields(fields.get_object("work")))


def _parse_extraction(fields: Fields) -> Extraction:
    """Parse one extracted extraction."""
    cache_key = fields.get_opt_str("cache_key")
    return Extraction(
        _entry_id(fields),
        status=fields.get_enum("status", ExtractStatus),
        title=fields.get_opt_str("title"),
        authors=fields.get_opt_str_tuple("authors"),
        venue=fields.get_opt_str("venue"),
        year=fields.get_opt_int("year"),
        cache_key=None if cache_key is None else CacheKey(cache_key),
        error=_error_info(fields, "error"),
        title_check=_title_check(fields),
    )


def _title_check(fields: Fields) -> TitleCheck | None:
    """Read the record of the title plausibility check, which may be absent.

    Extractions written before the check existed have no ``title_check``
    key; they are read as if it were ``null``.
    """
    if not fields.is_present("title_check"):
        return None
    nested = fields.get_opt_object("title_check")
    if nested is None:
        return None
    check = TitleCheck(
        nested.get_enum("problem", TitleProblem),
        nested.get_str("first_title"),
        nested.get_opt_str("retry_title"),
        CacheKey(nested.get_str("retry_cache_key")),
        nested.get_enum("outcome", TitleCheckOutcome),
    )
    nested.finish()
    return check


def _parse_retrieval(fields: Fields) -> RetrievalResult:
    """Parse one retrieval result."""
    return RetrievalResult(
        _entry_id(fields),
        fields.get_enum("status", RetrievalStatus),
        _candidates(fields, "candidates"),
        _error_info(fields, "error"),
    )


def _parse_status(fields: Fields) -> DecisionStatus:
    """Parse the status of one decision.

    Records written before 2026-10-18 hold the status ``abstain``, which was
    merged into ``no_match``; it is read as NO_MATCH so old runs still load.
    """
    status = fields.get_str("status")
    if status == LEGACY_ABSTAIN_STATUS:
        return DecisionStatus.NO_MATCH
    return DecisionStatus(status)


def _parse_result(fields: Fields) -> Decision:
    """Parse one decision."""
    return Decision(
        _entry_id(fields),
        _parse_status(fields),
        _opt_work_key(fields, "work_id"),
        _candidates(fields, "candidates"),
        _candidate_summaries(fields, "candidate_summary"),
        _error_info(fields, "error"),
    )


def _parse_label(fields: Fields) -> GoldLabel:
    """Parse one gold label."""
    return GoldLabel(_entry_id(fields), _parse_key(fields.get_object("work_id")))


def _parse_bucket(fields: Fields) -> IdentityBucket:
    """Parse one identity bucket."""
    return IdentityBucket(
        BucketId(fields.get_str("bucket_id")),
        tuple(_parse_key(item) for item in fields.get_objects("members")),
    )


def _parse_version_class(fields: Fields) -> VersionClass:
    """Parse one version class."""
    return VersionClass(
        _parse_key(fields.get_object("gold")),
        tuple(_parse_key(item) for item in fields.get_objects("members")),
    )


def _get_retrieval_mode(fields: Fields) -> RetrievalMode:
    """Return the ``retrieval`` setting, or the default if the key is absent.

    Raises ``ValueError`` for a value that names no ``RetrievalMode``.
    """
    value = fields.get_if_present("retrieval", fields.get_opt_str, None)
    return RetrievalMode.TITLE_BM25 if value is None else RetrievalMode(value)


def _get_step(fields: Fields) -> RetrievalStep:
    """Read one step of the ``steps`` list; the keys are those of the config."""
    step = RetrievalStep(fields.get_enum("retrieval", RetrievalMode))
    fields.finish()
    return step


def load_config(path: Path) -> PipelineConfig:
    """Load the pipeline config file.

    The file is shared with Snakemake, so the Snakemake path keys
    ``in_dir``, ``out_dir`` and ``openalex`` are ignored here. Every other
    unknown key is an error.
    The optional key ``retrieval`` (``title_bm25``, ``exact_title`` or
    ``biblio``) selects the candidate search; if it is absent,
    ``title_bm25`` is used. The optional boolean
    ``keep_top_k`` (default false) is described in ``PipelineConfig``.
    Instead of the single-step key ``retrieval`` the optional list ``steps``
    defines the retrieval chain; each item has the key ``retrieval``
    (required). ``retrieval`` is then an unknown key at the top level.

    Raises
    ------
    ConfigError:
        If the file is missing, has unknown keys or invalid values.
    """
    try:
        text = path.read_text(encoding="utf-8")
        loaded = yaml.load(text, Loader=_StrictLoader)
        fields = Fields(loaded)
        fields.skip(*SNAKEMAKE_PATH_KEYS)
        extract = fields.get_object("extract")
        params = ExtractParams(
            extract.get_int("prompt_version"),
            extract.get_str("model"),
            Path(extract.get_str("cache_dir")),
            extract.get_if_present("endpoint", extract.get_opt_str, None),
            extract.get_if_present("workers", extract.get_int, ExtractParams.workers),
            extract.get_if_present(
                "cache_store",
                lambda key: extract.get_enum(key, CacheStore),
                ExtractParams.cache_store,
            ),
        )
        extract.finish()
        steps = fields.get_if_present("steps", fields.get_objects, None)

        config = PipelineConfig(
            params,
            fields.get_int("top_k"),
            fields.get_bool("use_resolve_ids"),
            fields.get_float("max_error_ratio"),
            fields.get_enum("log_level", LogLevel),
            RetrievalMode.TITLE_BM25
            if steps is not None
            else _get_retrieval_mode(fields),
            fields.get_if_present("keep_top_k", fields.get_bool, DEFAULT_KEEP_TOP_K),
            () if steps is None else tuple(_get_step(item) for item in steps),
        )
        fields.finish()
    except (OSError, yaml.YAMLError, ValueError) as error:
        raise ConfigError(f"{path}: {error}") from error
    if config.extract.workers < 1:
        raise ConfigError(f"{path}: extract.workers must be at least 1")
    if steps is not None and not steps:
        raise ConfigError(f"{path}: steps must not be empty")
    modes = [step.retrieval for step in config.get_steps()]
    if len(set(modes)) != len(modes):
        raise ConfigError(f"{path}: a retrieval mode may occur once in steps")
    if config.top_k < 1:
        raise ConfigError(f"{path}: top_k must be at least 1")
    if not 0.0 <= config.max_error_ratio <= 1.0:
        raise ConfigError(f"{path}: max_error_ratio must lie between 0 and 1")
    return config


def read_bib_entries(path: Path) -> Sequence[BibEntry]:
    """Read the bibliography entries stored in a JSONL file."""
    return _read_lines(path, _parse_bib)


def write_bib_entries(path: Path, entries: Sequence[BibEntry]) -> None:
    """Write bibliography entries to a JSONL file."""
    _write_records(path, entries)


def read_resolved(path: Path) -> Sequence[ResolvedWork]:
    """Read the resolved works stored in a JSONL file."""
    return _read_lines(path, _parse_resolved)


def write_resolved(path: Path, resolved: Sequence[ResolvedWork]) -> None:
    """Write resolved works to a JSONL file."""
    _write_records(path, resolved)


def read_extractions(path: Path) -> Sequence[Extraction]:
    """Read the extracted fields stored in a JSONL file."""
    return _read_lines(path, _parse_extraction)


def write_extractions(path: Path, extractions: Sequence[Extraction]) -> None:
    """Write extracted fields to a JSONL file."""
    _write_records(path, extractions)


def read_retrievals(path: Path) -> Sequence[RetrievalResult]:
    """Read the retrieved candidates stored in a JSONL file."""
    return _read_lines(path, _parse_retrieval)


def write_retrievals(path: Path, retrievals: Sequence[RetrievalResult]) -> None:
    """Write retrieved candidates to a JSONL file."""
    _write_records(path, retrievals)


def read_decisions(path: Path) -> Sequence[Decision]:
    """Read the decisions stored in a JSONL file."""
    return _read_lines(path, _parse_result)


def write_decisions(path: Path, results: Sequence[Decision]) -> None:
    """Write decisions to a JSONL file."""
    _write_records(path, results)


def write_step_record(
    path: Path,
    timings: Sequence[StepTiming],
    assignments: Sequence[StepAssignment],
) -> None:
    """Write the step record of one chunk (``steps.jsonl``).

    One line per step with ``"kind": "step"`` (in chain order), then one line
    per entry with ``"kind": "entry"``.
    """
    rows = [{"kind": "step", **dataclasses.asdict(item)} for item in timings]
    rows += [{"kind": "entry", **dataclasses.asdict(item)} for item in assignments]
    with open_atomic_text(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False))
            stream.write("\n")


def _parse_step_line(fields: Fields) -> StepTiming | StepAssignment:
    """Parse one line of a step record: a step timing or an entry assignment."""
    kind = fields.get_str("kind")
    if kind == "step":
        return StepTiming(
            step=fields.get_str("step"),
            seconds=fields.get_float("seconds"),
            entries_in=fields.get_int("entries_in"),
            ok=fields.get_int("ok"),
            no_match=fields.get_int("no_match"),
            error=fields.get_int("error"),
        )
    if kind == "entry":
        return StepAssignment(_entry_id(fields), fields.get_opt_str("decided_by"))
    raise ValueError(f"unknown kind {kind!r}")


def read_step_record(
    path: Path,
) -> tuple[Sequence[StepTiming], Sequence[StepAssignment]]:
    """Read the step record of one chunk (written by ``write_step_record``).

    Returns
    -------
    tuple[Sequence[StepTiming], Sequence[StepAssignment]]:
        The step timings in chain order and the assignments in file order.

    Raises
    ------
    RecordFormatError:
        If a line has the wrong shape or an unknown kind.
    """
    timings: list[StepTiming] = []
    assignments: list[StepAssignment] = []
    for record in _read_lines(path, _parse_step_line):
        if isinstance(record, StepTiming):
            timings.append(record)
        else:
            assignments.append(record)
    return timings, assignments


@dataclasses.dataclass(frozen=True)
class ExpectedRecord:
    """One line of ``expected.jsonl``: the gold answer of a synthetic entry.

    ``expected`` is a work id, or ``unlinked`` for an absent entry.
    """

    entry_id: EntryId
    expected: str


@dataclasses.dataclass(frozen=True)
class StrataRecord:
    """One line of ``strata.jsonl``: the strata axes of a synthetic entry."""

    entry_id: EntryId
    type_class: str
    bin: str
    presence: str


@dataclasses.dataclass(frozen=True)
class TwinSourceRecord:
    """One line of ``twins/sources.jsonl``: a twin and the entry it copies."""

    entry_id: EntryId
    source_id: EntryId
    type_class: str


def _parse_expected(fields: Fields) -> ExpectedRecord:
    """Parse one line of ``expected.jsonl``."""
    # The other keys repeat the generator's bookkeeping; the scorer needs none.
    fields.skip("target", "class", "bin", "presence")
    return ExpectedRecord(_entry_id(fields), fields.get_str("expected"))


def _parse_strata(fields: Fields) -> StrataRecord:
    """Parse one line of ``strata.jsonl``."""
    fields.skip("class")
    entry_id = _entry_id(fields)
    axes = fields.get_object("axes")
    axes.skip("era", "discipline")
    record = StrataRecord(
        entry_id,
        axes.get_str("type_class"),
        axes.get_str("bin"),
        axes.get_str("presence"),
    )
    axes.finish()
    return record


def _parse_twin_source(fields: Fields) -> TwinSourceRecord:
    """Parse one line of ``twins/sources.jsonl``."""
    fields.skip("work_id")
    entry_id = _entry_id(fields)
    source = EntryId(fields.get_str("source"))
    return TwinSourceRecord(entry_id, source, fields.get_str("class"))


def read_expected_records(path: Path) -> Sequence[ExpectedRecord]:
    """Read ``expected.jsonl`` of a synthetic set."""
    return _read_lines(path, _parse_expected)


def read_strata_records(path: Path) -> Sequence[StrataRecord]:
    """Read ``strata.jsonl`` of a synthetic set."""
    return _read_lines(path, _parse_strata)


def read_twin_source_records(path: Path) -> Sequence[TwinSourceRecord]:
    """Read ``twins/sources.jsonl`` of a synthetic set."""
    return _read_lines(path, _parse_twin_source)


def read_records[R](path: Path, parse: Callable[[Fields], R]) -> list[R]:
    """Read a JSONL file of a by-hand tool, parsing each line with ``parse``.

    Unlike the typed readers of the pipeline files, it accepts keys that
    ``parse`` does not read, because the files of the dataset tools carry
    bookkeeping keys that the reader of one tool does not need.

    Raises
    ------
    RecordFormatError:
        If a line is not valid JSON or ``parse`` rejects it; the message names
        the file and the line.
    """
    return _read_lines(path, parse, allow_unknown_keys=True)


def write_labels(path: Path, labels: Sequence[GoldLabel]) -> None:
    """Write gold labels to a JSONL file (read by ``read_labels``)."""
    _write_records(path, labels)


def read_labels(path: Path) -> Sequence[GoldLabel]:
    """Read the gold labels stored in a JSONL file."""
    return _read_lines(path, _parse_label)


def write_identity_buckets(path: Path, buckets: Sequence[IdentityBucket]) -> None:
    """Write identity buckets to a JSONL file (read by ``read_identity_buckets``)."""
    _write_records(path, buckets)


def read_identity_buckets(path: Path) -> Sequence[IdentityBucket]:
    """Read the identity buckets written by ``BuildIdentityBuckets.py``."""
    return _read_lines(path, _parse_bucket)


def write_version_classes(path: Path, classes: Sequence[VersionClass]) -> None:
    """Write version classes to a JSONL file (read by ``read_version_classes``)."""
    _write_records(path, classes)


def read_version_classes(path: Path) -> Sequence[VersionClass]:
    """Read the version classes stored in a JSONL file."""
    return _read_lines(path, _parse_version_class)
