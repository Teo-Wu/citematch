"""Contract tests for ``storage/jsonl.py``.

These tests never look at the field names on disk: they write with the writer,
read with the reader, and corrupt a written line only by replacing a whole JSON
value.
"""

import dataclasses
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from builders import bib, entry_id, extraction, work
from citematch.core.config import ExtractParams, PipelineConfig
from citematch.core.contracts import (
    BucketId,
    CacheKey,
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
    KeyScheme,
    RecordFormatError,
    ResolvedWork,
    RetrievalMode,
    RetrievalResult,
    RetrievalStatus,
    TitleCheck,
    TitleCheckOutcome,
    TitleProblem,
    VersionClass,
    WorkKey,
)
from citematch.storage import jsonl

_Reader = Callable[[Path], Sequence[object]]


def _results() -> list[Decision]:
    info = ErrorInfo(ErrorKind.TRANSIENT, "Timeout", "slow")
    key = WorkKey(KeyScheme.DOI, "10.1000/xyz")
    return [
        Decision(entry_id(1), DecisionStatus.OK, work_id=key),
        Decision(
            entry_id(2),
            DecisionStatus.NO_MATCH,
            candidates=(Candidate(work(3), 0.1 + 0.2),),
        ),
        Decision(
            entry_id(3),
            DecisionStatus.NO_MATCH,
            candidate_summary=(CandidateSummary(work(4).work_id, None),),
        ),
        Decision(entry_id(4), DecisionStatus.ERROR, error=info),
    ]


def _extractions() -> list[Extraction]:
    info = ErrorInfo(
        ErrorKind.MALFORMED_EXTRACTION, "MalformedExtractionError", "no title"
    )
    return [
        Extraction(
            entry_id(1),
            title="Ünïcode – title",
            authors=("A. B", "C. D"),
            venue="J",
            year=1999,
        ),
        Extraction(entry_id(2), status=ExtractStatus.NO_RESULT),
        Extraction(entry_id(3), status=ExtractStatus.ERROR, error=info),
        Extraction(
            entry_id(4),
            status=ExtractStatus.NO_RESULT,
            cache_key=CacheKey("a" * 64),
            title_check=TitleCheck(
                TitleProblem.VENUE_NUMBERS,
                "Nature 409, 63",
                None,
                CacheKey("b" * 64),
                TitleCheckOutcome.DROPPED,
            ),
        ),
    ]


def _retrievals() -> list[RetrievalResult]:
    return [
        RetrievalResult(
            entry_id(1),
            RetrievalStatus.OK,
            (Candidate(work(1), 12.5), Candidate(work(2))),
        ),
        RetrievalResult(entry_id(2), RetrievalStatus.OK),
        RetrievalResult(entry_id(3), RetrievalStatus.SKIPPED),
    ]


def _buckets(count: int = 2) -> list[IdentityBucket]:
    """Buckets that each hold one key, so that the member tuple is exercised."""
    return [
        IdentityBucket(BucketId(f"b{n}"), (WorkKey(KeyScheme.OPENALEX, f"W{n}"),))
        for n in range(1, count + 1)
    ]


def _key(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def _labels(count: int = 2) -> list[GoldLabel]:
    return [GoldLabel(entry_id(n), _key(n + 4)) for n in range(1, count + 1)]


def _classes(count: int = 2) -> list[VersionClass]:
    return [VersionClass(_key(n), (_key(n + 6),) * (n % 2)) for n in range(count)]


def test_write_then_read_returns_equal_records(tmp_path: Path) -> None:
    # expects: for every record type read(write(x)) == x, in order, including None
    # fields, non-ASCII text, float scores and empty sequences; a later write
    # replaces the earlier content and leaves no temp file
    path = tmp_path / "out" / "f.jsonl"
    path.parent.mkdir()
    bibs = [bib(1, raw="Müller, “Über” 2001"), bib(2)]
    resolved = [ResolvedWork(entry_id(1), work(9))]
    jsonl.write_bib_entries(path, bibs)
    assert list(jsonl.read_bib_entries(path)) == bibs
    jsonl.write_resolved(path, resolved)
    assert list(jsonl.read_resolved(path)) == resolved
    jsonl.write_extractions(path, _extractions())
    assert list(jsonl.read_extractions(path)) == _extractions()
    jsonl.write_retrievals(path, _retrievals())
    assert list(jsonl.read_retrievals(path)) == _retrievals()
    jsonl.write_decisions(path, _results())
    assert list(jsonl.read_decisions(path)) == _results()
    jsonl.write_identity_buckets(path, _buckets())
    assert list(jsonl.read_identity_buckets(path)) == _buckets()
    jsonl.write_labels(path, _labels())
    assert list(jsonl.read_labels(path)) == _labels()
    jsonl.write_version_classes(path, _classes())
    assert list(jsonl.read_version_classes(path)) == _classes()
    jsonl.write_decisions(path, [])
    assert list(jsonl.read_decisions(path)) == []
    assert [p.name for p in path.parent.iterdir()] == ["f.jsonl"]


_Writer = Callable[[Path], None]
_CASES: list[tuple[str, _Writer, _Reader]] = [
    (
        "bib",
        lambda p: jsonl.write_bib_entries(p, [bib(1), bib(2), bib(3)]),
        jsonl.read_bib_entries,
    ),
    (
        "resolved",
        lambda p: jsonl.write_resolved(
            p, [ResolvedWork(entry_id(n), work(n)) for n in (1, 2, 3)]
        ),
        jsonl.read_resolved,
    ),
    (
        "extractions",
        lambda p: jsonl.write_extractions(
            p, [extraction(1), extraction(2), extraction(3)]
        ),
        jsonl.read_extractions,
    ),
    (
        "retrievals",
        lambda p: jsonl.write_retrievals(
            p, [RetrievalResult(entry_id(n), RetrievalStatus.OK) for n in (1, 2, 3)]
        ),
        jsonl.read_retrievals,
    ),
    (
        "results",
        lambda p: jsonl.write_decisions(p, _results()[:3]),
        jsonl.read_decisions,
    ),
    (
        "buckets",
        lambda p: jsonl.write_identity_buckets(p, _buckets(3)),
        jsonl.read_identity_buckets,
    ),
    ("labels", lambda p: jsonl.write_labels(p, _labels(3)), jsonl.read_labels),
    (
        "version_classes",
        lambda p: jsonl.write_version_classes(p, _classes(3)),
        jsonl.read_version_classes,
    ),
]
_IDS = [c[0] for c in _CASES]


def test_reader_accepts_an_extraction_without_a_title_check(
    tmp_path: Path,
) -> None:
    # expects: an extraction row written before the title check existed, which
    # has no title_check key at all, is read with title_check None (this test
    # names the key on disk, because the old format is defined by its absence)
    path = tmp_path / "old.jsonl"
    jsonl.write_extractions(path, [extraction(1)])
    row = json.loads(path.read_text("utf-8"))
    del row["title_check"]
    path.write_text(json.dumps(row) + "\n", "utf-8")
    assert list(jsonl.read_extractions(path)) == [extraction(1)]


@pytest.mark.parametrize(("name", "write", "read"), _CASES, ids=_IDS)
def test_reader_handles_empty_and_bad_lines(
    tmp_path: Path, name: str, write: _Writer, read: _Reader
) -> None:
    # expects: a file with no lines reads as no records; a line that is not
    # JSON, an empty object or a list raises RecordFormatError with this path and
    # line 3 (lines count from 1); with several bad lines the first is named
    path = tmp_path / f"{name}.jsonl"
    path.write_text("", encoding="utf-8")
    assert list(read(path)) == []
    for bad in ("{this is not json", "{}", "[1, 2]"):
        write(path)
        lines = path.read_text(encoding="utf-8").splitlines()
        lines[2] = bad
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(RecordFormatError) as caught:
            list(read(path))
        assert (caught.value.path, caught.value.line) == (path, 3)
        lines[1] = "{broken"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        with pytest.raises(RecordFormatError) as first:
            list(read(path))
        assert first.value.line == 2


def _replace_string_value(path: Path, line_no: int, old: str, new: str) -> int:
    """Replace every JSON string equal to ``old`` by ``new`` on one line (1-based).

    Returns how many values were replaced, so that a test can check that the
    corruption really happened.
    """
    replaced = 0

    def walk(node: object) -> object:
        nonlocal replaced
        if node == old:
            replaced += 1
            return new
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    lines = path.read_text(encoding="utf-8").splitlines()
    lines[line_no - 1] = json.dumps(walk(json.loads(lines[line_no - 1])))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return replaced


def _result_with_key(path: Path) -> None:
    result = Decision(entry_id(1), DecisionStatus.OK, work_id=_key(7))
    jsonl.write_decisions(path, [result, result])


def _bibs(path: Path) -> None:
    jsonl.write_bib_entries(path, [bib(1), bib(2)])


_Corruption = tuple[Callable[[Path], None], _Reader, str, str, int]
_CORRUPTIONS: dict[str, _Corruption] = {
    "unknown_enum": (_result_with_key, jsonl.read_decisions, "ok", "bogus", 1),
    "broken_invariant": (_result_with_key, jsonl.read_decisions, "ok", "no_match", 1),
    "entry_id_without_separator": (
        _bibs,
        jsonl.read_bib_entries,
        str(entry_id(2)),
        "no-separator",
        2,
    ),
    "entry_id_without_paper": (
        _bibs,
        jsonl.read_bib_entries,
        str(entry_id(2)),
        "#x",
        2,
    ),
    "entry_id_without_key": (_bibs, jsonl.read_bib_entries, str(entry_id(2)), "p#", 2),
    "invalid_openalex_key": (
        _result_with_key,
        jsonl.read_decisions,
        "W7",
        "garbage",
        1,
    ),
}


@pytest.mark.parametrize("name", list(_CORRUPTIONS))
def test_reader_rejects_a_corrupted_value_and_names_its_line(
    tmp_path: Path, name: str
) -> None:
    # expects: a stored line whose value was replaced (unknown enum, a status that
    # contradicts the work, an entry id with a missing part, a garbage OpenAlex
    # key) raises RecordFormatError for that line, not a bare ValueError
    write, read, old, new, line = _CORRUPTIONS[name]
    path = tmp_path / "f.jsonl"
    write(path)
    assert _replace_string_value(path, line, old, new) >= 1
    with pytest.raises(RecordFormatError) as caught:
        list(read(path))
    assert (caught.value.path, caught.value.line) == (path, line)


def test_reader_rejects_a_duplicate_json_key(tmp_path: Path) -> None:
    # expects: a stored line that repeats a JSON key raises RecordFormatError
    # naming that line
    path = tmp_path / "b.jsonl"
    jsonl.write_bib_entries(path, [bib(1), bib(2)])
    lines = path.read_text(encoding="utf-8").splitlines()
    first_key, value = next(iter(json.loads(lines[1]).items()))
    lines[1] = (
        "{" + json.dumps(first_key) + ": " + json.dumps(value) + ", " + lines[1][1:]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RecordFormatError) as caught:
        list(jsonl.read_bib_entries(path))
    assert (caught.value.path, caught.value.line) == (path, 2)


def test_reader_shortens_an_openalex_key_given_as_url(tmp_path: Path) -> None:
    # expects: the value "https://openalex.org/W7" is read as W7
    path = tmp_path / "r.jsonl"
    _result_with_key(path)
    assert _replace_string_value(path, 1, "W7", "https://openalex.org/W7") >= 1
    assert [r.work_id for r in jsonl.read_decisions(path)] == [_key(7)] * 2


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_writers_reject_non_finite_scores(tmp_path: Path, bad: float) -> None:
    # expects: writing a candidate score that is NaN or infinite raises ValueError
    candidates = (Candidate(work(1), bad),)
    path = tmp_path / "f.jsonl"
    retrieval = RetrievalResult(entry_id(1), RetrievalStatus.OK, candidates)
    result = Decision(entry_id(1), DecisionStatus.NO_MATCH, candidates=candidates)
    with pytest.raises(ValueError):
        jsonl.write_retrievals(path, [retrieval])
    with pytest.raises(ValueError):
        jsonl.write_decisions(path, [result])


def test_gzip_output_does_not_depend_on_the_time_of_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: the same text written to a .gz file at two different times gives
    # identical bytes
    first, second = tmp_path / "a.gz", tmp_path / "b.gz"
    monkeypatch.setattr("time.time", lambda: 1_000_000.0)
    with jsonl.open_atomic_text(first) as stream:
        stream.write("same text\n")
    monkeypatch.setattr("time.time", lambda: 2_000_000.0)
    with jsonl.open_atomic_text(second) as stream:
        stream.write("same text\n")
    assert first.read_bytes() == second.read_bytes()


def test_open_atomic_text_writes_whole_or_not_at_all(tmp_path: Path) -> None:
    # expects: on a normal exit the target holds exactly the written UTF-8 text;
    # when the block raises, the exception propagates, an existing target is
    # byte-identical and no temp file remains, also when there was no target
    target = tmp_path / "t.txt"
    target.write_text("old", encoding="utf-8")
    with jsonl.open_atomic_text(target) as stream:
        stream.write("new ä\n")
    assert target.read_bytes() == "new ä\n".encode()
    assert list(tmp_path.iterdir()) == [target]
    with (
        pytest.raises(RuntimeError, match="boom"),
        jsonl.open_atomic_text(target) as stream,
    ):
        stream.write("partial new content\n")
        stream.flush()
        raise RuntimeError("boom")
    assert target.read_bytes() == "new ä\n".encode()
    assert list(tmp_path.iterdir()) == [target]
    fresh = tmp_path / "sub" / "u.txt"
    fresh.parent.mkdir()
    with pytest.raises(RuntimeError), jsonl.open_atomic_text(fresh) as stream:
        stream.write("x")
        raise RuntimeError("boom")
    assert list(fresh.parent.iterdir()) == []


def _valid_config(cache_dir: Path) -> dict[str, object]:
    """A minimal config mapping whose keys are the dataclass field names.

    The key set is checked against the dataclasses, so adding a field to
    ``PipelineConfig`` or ``ExtractParams`` makes this helper fail loudly.
    The layout (nested ``extract`` mapping) is assumed here.
    """
    extract = {
        "prompt_version": 1,
        "model": "m",
        "cache_dir": str(cache_dir),
    }
    required = {
        f.name
        for f in dataclasses.fields(ExtractParams)
        if f.default is dataclasses.MISSING
    }
    assert set(extract) == required
    values: dict[str, object] = {
        "extract": extract,
        "top_k": 5,
        "use_resolve_ids": True,
        "max_error_ratio": 0.5,
        "log_level": "warning",
        "retrieval": "title_bm25",
        "keep_top_k": False,
    }
    # the chain list excludes the single-step keys, so it has its own tests
    fields = {f.name for f in dataclasses.fields(PipelineConfig)} - {"steps"}
    assert set(values) == fields
    return values


def _write_config(path: Path, values: dict[str, object]) -> Path:
    path.write_text(json.dumps(values), encoding="utf-8")  # JSON is valid YAML
    return path


def test_load_config_reads_a_valid_file_and_ignores_snakemake_path_keys(
    tmp_path: Path,
) -> None:
    # expects: a file with every PipelineConfig field loads to those values, also
    # with in_dir, out_dir and openalex added; absent optional keys take their
    # defaults and present ones are read as given
    values = _valid_config(tmp_path / "cache")
    plain = jsonl.load_config(_write_config(tmp_path / "a.yaml", values))
    assert plain.top_k == 5 and plain.max_error_ratio == 0.5
    assert plain.use_resolve_ids is True
    assert plain.extract.cache_dir == tmp_path / "cache"
    paths = {"in_dir": "in", "out_dir": "out/exact", "openalex": "s.jsonl"}
    shared = {**values, **paths}
    assert jsonl.load_config(_write_config(tmp_path / "b.yaml", shared)) == plain

    defaults = {k: v for k, v in values.items() if k not in _OPTIONAL}
    loaded = jsonl.load_config(_write_config(tmp_path / "c.yaml", defaults))
    assert loaded.retrieval is RetrievalMode.TITLE_BM25
    assert loaded.keep_top_k is False
    assert loaded.extract.workers == 8

    extract = {**_extract(values), "workers": 3}
    given = {
        **values,
        "extract": extract,
        "retrieval": "biblio",
        "keep_top_k": True,
    }
    loaded = jsonl.load_config(_write_config(tmp_path / "d.yaml", given))
    assert loaded.retrieval is RetrievalMode.BIBLIO
    assert loaded.keep_top_k is True
    assert loaded.extract.workers == 3


_OPTIONAL = {
    "retrieval",
    "keep_top_k",
}
_INVALID: list[tuple[str, object]] = [
    ("mode", "exact"),
    ("bogus", "exact"),
    ("workers", 0),
    ("retrieval", "bm25"),
    ("retrieval", ""),
    ("retrieval", "BIBLIO"),
    ("retrieval", 3),
    ("keep_top_k", 1),
]


def _extract(values: dict[str, object]) -> dict[str, object]:
    extract = values["extract"]
    assert isinstance(extract, dict)
    return extract


@pytest.mark.parametrize(("key", "bad"), _INVALID)
def test_load_config_rejects_an_invalid_value(
    tmp_path: Path, key: str, bad: object
) -> None:
    # expects: an unknown key (including 'mode'), extract.workers below 1, a
    # ratio outside (0, 1], a cap below 1, a retrieval that names no mode and a
    # non-boolean pool switch each raise ConfigError
    values = _valid_config(tmp_path / "cache")
    if key == "workers":
        values["extract"] = {**_extract(values), key: bad}
    else:
        values[key] = bad
    with pytest.raises(ConfigError):
        jsonl.load_config(_write_config(tmp_path / "c.yaml", values))


def test_load_config_rejects_missing_and_unparsable_files(tmp_path: Path) -> None:
    # expects: a missing file and an unparsable file each raise ConfigError
    with pytest.raises(ConfigError):
        jsonl.load_config(tmp_path / "missing.yaml")
    garbled = tmp_path / "garbled.yaml"
    garbled.write_text("{ not: [valid", encoding="utf-8")
    with pytest.raises(ConfigError):
        jsonl.load_config(garbled)


def test_decision_with_the_legacy_status_abstain_reads_as_no_match(
    tmp_path: Path,
) -> None:
    # expects: a decision line written before the merge, with status abstain, reads as
    # NO_MATCH
    path = tmp_path / "decisions.jsonl"
    jsonl.write_decisions(path, [Decision(entry_id(1), DecisionStatus.NO_MATCH)])
    path.write_text(
        path.read_text().replace('"no_match"', '"abstain"'), encoding="utf-8"
    )
    assert [d.status for d in jsonl.read_decisions(path)] == [DecisionStatus.NO_MATCH]


def _write_twin_lines(path: Path, *lines: dict[str, object]) -> None:
    path.write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )


def _twin_line(twin: str, source: str, type_class: str) -> dict[str, object]:
    return {
        "work_id": "W1",
        "entry_id": twin,
        "source": source,
        "class": type_class,
    }


def test_twin_sources_are_read_in_file_order(tmp_path: Path) -> None:
    # expects: each line gives the twin entry, the real entry it copies and the
    # type class, and the order of the file is kept.
    path = tmp_path / "sources.jsonl"
    _write_twin_lines(
        path,
        _twin_line("twin-0#b1", "7#r2", "thesis"),
        _twin_line("twin-0#b0", "7#r1", "journal"),
    )
    assert jsonl.read_twin_source_records(path) == [
        jsonl.TwinSourceRecord(EntryId("twin-0#b1"), EntryId("7#r2"), "thesis"),
        jsonl.TwinSourceRecord(EntryId("twin-0#b0"), EntryId("7#r1"), "journal"),
    ]


def test_twin_sources_of_an_empty_file_are_empty(tmp_path: Path) -> None:
    # expects: a file with no lines reads as no records.
    path = tmp_path / "sources.jsonl"
    path.write_text("", encoding="utf-8")
    assert list(jsonl.read_twin_source_records(path)) == []


@pytest.mark.parametrize(
    "change",
    [
        {"entry_id": "no-separator"},
        {"entry_id": "twin-0#"},
        {"source": 5},
        {"class": None},
        {"extra": 1},
    ],
    ids=["id-without-hash", "id-empty-key", "source-not-text", "class-null", "extra"],
)
def test_twin_sources_reject_a_bad_line_and_name_it(
    tmp_path: Path, change: dict[str, object]
) -> None:
    # expects: a line with a malformed entry id, a wrongly typed value or an
    # unknown key raises RecordFormatError with the path and line 2.
    path = tmp_path / "sources.jsonl"
    bad = {**_twin_line("twin-0#b1", "7#r2", "thesis"), **change}
    _write_twin_lines(path, _twin_line("twin-0#b0", "7#r1", "journal"), bad)
    with pytest.raises(RecordFormatError) as caught:
        jsonl.read_twin_source_records(path)
    assert (caught.value.path, caught.value.line) == (path, 2)


@pytest.mark.parametrize("missing", ["entry_id", "source", "class"])
def test_twin_sources_reject_a_missing_field(tmp_path: Path, missing: str) -> None:
    # expects: a line without one of the three fields is refused.
    path = tmp_path / "sources.jsonl"
    line = _twin_line("twin-0#b0", "7#r1", "journal")
    del line[missing]
    _write_twin_lines(path, line)
    with pytest.raises(RecordFormatError):
        jsonl.read_twin_source_records(path)
