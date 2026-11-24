"""Contract tests for ``linking/extract.py``; they never use the network.

The extraction stage is tested in four groups: the request body and the cache
key, the cache and the strict reading of answers, the halts of a batch, and the
SDK-backed client. Every config has ``endpoint=None`` and a cache directory below
``tmp_path``, except where the client itself is under test. The shared autouse
fixture in ``conftest.py`` blocks sockets and name lookups and removes the API
key variable. Model answers come from a fake ``ExtractionClient``, or, for the
SDK client, from an ``httpx2`` mock transport. The request cap and the
cache-only configuration are not pinned.
"""

import hashlib
import json
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

import builders as b
import httpx2
import openai
import pytest
from citematch.core.config import ExtractParams, PipelineConfig
from citematch.core.constants import (
    MAX_ANSWER_ATTEMPTS,
    RETRY_BASE_DELAY_SECONDS,
    RETRY_MAX_DELAY_SECONDS,
    RETRY_MAX_TOTAL_WAIT_SECONDS,
)
from citematch.core.contracts import (
    BibEntry,
    CacheKey,
    ConfigError,
    ErrorKind,
    Extraction,
    ExtractionAnswer,
    ExtractStatus,
    MalformedExtractionError,
    PermanentItemError,
    ResolvedWork,
    StageHaltError,
    TitleCheck,
    TitleCheckOutcome,
    TitleProblem,
    TransientItemError,
)
from citematch.linking.extract import (
    API_KEY_ENV,
    MAX_RETRIES,
    PROMPT,
    PROMPT_VERSION,
    TEMPERATURE,
    CachingExtractionClient,
    OpenAIExtractionClient,
    build_correction_body,
    build_request_body,
    extract_batch,
    extract_fields,
    find_title_problem,
    make_cache_key,
    make_http_client,
)
from citematch.storage.jsonl import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_KEYS = Path(__file__).parent / "fixtures" / "linking" / "dev207_cache_keys.jsonl"
GEMMA_CONFIG = REPO_ROOT / "data" / "dev207" / "config.openalex-subset.gemma.yaml"
GEMMA_MODEL = "google/gemma-4-26B-A4B-it"
LLAMA_MODEL = "meta-llama/Llama-3.3-70B-Instruct"

GOOD = json.dumps(
    {"title": "A title", "authors": ["A Author"], "venue": None, "year": 2020}
)


class FakeClient:
    """A fake model: answers from a list (the last answer repeats), counts calls."""

    def __init__(self, *answers: ExtractionAnswer | Exception) -> None:
        self.answers = list(answers)
        self.bodies: list[Mapping[str, object]] = []

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        self.bodies.append(body)
        answer = self.answers[min(len(self.bodies), len(self.answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _answer(
    text: str = GOOD, fingerprint: str = "fp-1", model: str = "model"
) -> ExtractionAnswer:
    """An answer of the model that ``b.config`` names (``"model"``)."""
    return ExtractionAnswer(text, model, fingerprint)


def _object(**fields: object) -> str:
    """The text of a well-formed answer object with some fields replaced."""
    base: dict[str, object] = {
        "title": "A title",
        "authors": ["A Author"],
        "venue": None,
        "year": 2020,
    }
    base.update(fields)
    return json.dumps(base)


def _serial(config: PipelineConfig) -> PipelineConfig:
    """The config with one request thread, for fakes that script answers by call."""
    return replace(config, extract=replace(config.extract, workers=1))


def _parallel(config: PipelineConfig) -> PipelineConfig:
    """The config with four request threads."""
    return replace(config, extract=replace(config.extract, workers=4))


def _cache_file(cache_dir: Path, key: str) -> Path:
    return cache_dir / key[:2] / key


def _write_cache(
    params: ExtractParams, entry: BibEntry, content: bytes | None = None
) -> Path:
    """Create the cache file of ``entry`` with ``content`` and return its path."""
    path = _cache_file(params.cache_dir, make_cache_key(params, entry))
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is not None:
        path.write_bytes(content)
    return path


def _prefill(
    params: ExtractParams,
    entry: BibEntry,
    text: str = GOOD,
    model: str = "model",
    fingerprint: str = "fp-1",
    newline: bool = False,
) -> Path:
    """Write a cache file for ``entry`` in the documented format."""
    line = json.dumps(
        {"text": text, "model": model, "system_fingerprint": fingerprint},
        ensure_ascii=False,
    )
    content = (line + ("\n" if newline else "")).encode("utf-8")
    return _write_cache(params, entry, content)


# ----------------------------------------------------------- request and key


def test_request_body_layout(tmp_path: Path) -> None:
    # expects: the body has the model, float temperature 0.0, disable_fallbacks
    # true, the json_object format, the system PROMPT first and the raw text as
    # the user message
    params = b.config(tmp_path).extract
    body = build_request_body(params, b.bib(1, raw="Some raw reference."))
    assert body["model"] == params.model
    assert isinstance(body["temperature"], float)
    assert isinstance(TEMPERATURE, float)
    assert body["temperature"] == 0.0 == TEMPERATURE
    assert body["disable_fallbacks"] is True
    assert body["response_format"] == {"type": "json_object"}
    assert body["messages"] == [
        {"role": "system", "content": PROMPT},
        {"role": "user", "content": "Some raw reference."},
    ]


def test_cache_key_follows_the_documented_recipe(tmp_path: Path) -> None:
    # expects: the key is the sha256 hex of "<PROMPT_VERSION>\0" plus the
    # sorted-key compact ensure_ascii=False JSON of the request body; it is
    # stable, ignores the entry id, and changes with the model or the raw text
    params = b.config(tmp_path).extract
    entry = b.bib(1, raw="Ünïcode raw, 2020.")
    canonical = json.dumps(
        build_request_body(params, entry),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    expected = hashlib.sha256(f"{PROMPT_VERSION}\0{canonical}".encode()).hexdigest()
    key = make_cache_key(params, entry)
    assert key == expected == make_cache_key(params, entry)
    assert key == make_cache_key(params, b.bib(2, raw="Ünïcode raw, 2020."))
    assert key != make_cache_key(replace(params, model="other"), entry)
    assert key != make_cache_key(params, b.bib(1, raw="Ünïcode raw, 2021."))


def test_keys_name_the_stored_answers_of_the_dev207_entries(tmp_path: Path) -> None:
    # expects: for every raw text of the development set the key of the Llama
    # model equals the file name of the stored answer (the fixture was checked
    # against the files of data/dev207/llm-cache when it was written)
    params = replace(b.config(tmp_path).extract, model=LLAMA_MODEL)
    pairs = [json.loads(line) for line in GOLDEN_KEYS.read_text("utf-8").splitlines()]
    assert len(pairs) == 207
    wrong = [
        p["raw"]
        for p in pairs
        if make_cache_key(params, b.bib(1, p["raw"])) != p["key"]
    ]
    assert wrong == []


def test_the_gemma_config_selects_a_model_that_never_shares_keys_with_llama() -> None:
    # expects: the shipped gemma config names the gemma model and its endpoint;
    # the model reaches the request body, so the cache key differs from the
    # key of the same entry under the Llama model
    gemma = load_config(GEMMA_CONFIG).extract
    assert gemma.model == GEMMA_MODEL
    assert gemma.endpoint == "https://llm.scads.ai/v1"
    assert build_request_body(gemma, b.bib(1))["model"] == GEMMA_MODEL
    llama = replace(gemma, model=LLAMA_MODEL)
    assert make_cache_key(gemma, b.bib(1)) != make_cache_key(llama, b.bib(1))


# ----------------------------------------------------------- cache behaviour


@pytest.mark.parametrize("newline", [False, True])
def test_cache_hit_does_not_call_the_client(tmp_path: Path, newline: bool) -> None:
    # expects: a pre-filled cache line (text, model, system_fingerprint) answers
    # the entry and the client is never called; a trailing newline is tolerated
    params = b.config(tmp_path).extract
    entry = b.bib(1)
    _prefill(params, entry, newline=newline)
    client = FakeClient(AssertionError("client must not be called on a cache hit"))
    extraction = extract_fields(params, entry, client)
    assert client.bodies == []
    assert extraction.status is ExtractStatus.OK
    assert extraction.title == "A title"
    assert extraction.authors == ("A Author",)
    assert extraction.year == 2020
    assert extraction.cache_key == make_cache_key(params, entry)


def test_cache_miss_calls_client_once_and_writes_one_cache_line(
    tmp_path: Path,
) -> None:
    # expects: a miss calls the injected client (endpoint is None) once and
    # caches one line with exactly text/model/system_fingerprint and no trailing
    # newline; a second run is served from the cache
    params = b.config(tmp_path).extract
    assert params.endpoint is None
    entry = b.bib(1)
    client = FakeClient(_answer(fingerprint="fp-9", model=params.model))
    first = extract_fields(params, entry, client)
    assert len(client.bodies) == 1
    assert client.bodies[0] == build_request_body(params, entry)
    path = _cache_file(params.cache_dir, make_cache_key(params, entry))
    assert not path.read_bytes().endswith(b"\n")
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "text": GOOD,
        "model": params.model,
        "system_fingerprint": "fp-9",
    }
    assert extract_fields(params, entry, client) == first
    assert len(client.bodies) == 1


def test_identical_raw_texts_share_one_request(tmp_path: Path) -> None:
    # expects: two entries with the same raw text cause one client call; both get
    # the same fields under their own entry ids
    config = b.config(tmp_path)
    client = FakeClient(_answer())
    entries = [b.bib(1, raw="same raw"), b.bib(2, raw="same raw")]
    extractions = extract_batch(config, entries, [], client)
    assert len(client.bodies) == 1
    assert [c.entry_id for c in extractions] == [b.entry_id(1), b.entry_id(2)]
    assert extractions[0].title == extractions[1].title == "A title"


@pytest.mark.parametrize(
    "reply",
    [_answer('{"title": "A tit'), _answer(""), _answer('{"title": "A", ')],
    ids=["truncated", "empty-text", "cut-after-comma"],
)
def test_cut_off_answer_is_asked_again_and_never_cached(
    tmp_path: Path, reply: ExtractionAnswer
) -> None:
    # expects: a fresh empty or truncated answer is asked again with the identical
    # body up to MAX_ANSWER_ATTEMPTS requests, then raises
    # MalformedExtractionError and leaves no cache file
    params = b.config(tmp_path).extract
    entry = b.bib(1)
    client = FakeClient(reply)
    for run in (1, 2):
        with pytest.raises(MalformedExtractionError):
            extract_fields(params, entry, client)
        assert len(client.bodies) == run * MAX_ANSWER_ATTEMPTS
    assert all(body == client.bodies[0] for body in client.bodies)
    assert not _cache_file(params.cache_dir, make_cache_key(params, entry)).exists()


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"title": "A"}',
        '{"title": 5, "authors": [], "venue": null, "year": null}',
    ],
    ids=["not-json", "wrong-keys", "wrong-type"],
)
def test_well_formed_invalid_answer_is_asked_once_and_never_cached(
    tmp_path: Path, text: str
) -> None:
    # expects: an answer that is complete but invalid raises after one request
    # and leaves no cache file
    params = b.config(tmp_path).extract
    entry = b.bib(1)
    client = FakeClient(_answer(text))
    with pytest.raises(MalformedExtractionError):
        extract_fields(params, entry, client)
    assert len(client.bodies) == 1
    assert not _cache_file(params.cache_dir, make_cache_key(params, entry)).exists()


@pytest.mark.parametrize(
    "first",
    [
        _answer('{"title": "A tit'),
        MalformedExtractionError("the model service sent an empty reply"),
    ],
    ids=["truncated", "empty-reply"],
)
def test_malformed_then_valid_answer_is_used_and_cached(
    tmp_path: Path, first: ExtractionAnswer | Exception
) -> None:
    # expects: after a truncated answer or an empty reply the second, valid
    # answer gives status OK, is cached, and a later call needs no request
    params = b.config(tmp_path).extract
    entry = b.bib(1)
    client = FakeClient(first, _answer())
    assert extract_fields(params, entry, client).status is ExtractStatus.OK
    assert len(client.bodies) == 2
    path = _cache_file(params.cache_dir, make_cache_key(params, entry))
    assert json.loads(path.read_text(encoding="utf-8"))["text"] == GOOD
    assert extract_fields(params, entry, client).status is ExtractStatus.OK
    assert len(client.bodies) == 2


def test_batch_retries_malformed_answers_and_caches_only_valid_ones(
    tmp_path: Path,
) -> None:
    # expects: in a batch, an entry whose answers stay truncated gets an ERROR row
    # of kind MALFORMED_EXTRACTION after MAX_ANSWER_ATTEMPTS requests and no cache
    # file; an entry whose second answer is valid is OK and cached
    config = _serial(b.config(tmp_path, max_error_ratio=1.0))
    params = config.extract
    bad, good = b.bib(1, raw="bad raw"), b.bib(2, raw="good raw")

    class ByRaw:
        def __init__(self) -> None:
            self.calls: dict[str, int] = {}

        def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
            messages = body["messages"]
            assert isinstance(messages, list)
            raw = str(messages[1]["content"])
            self.calls[raw] = self.calls.get(raw, 0) + 1
            if raw == "good raw" and self.calls[raw] > 1:
                return _answer()
            return _answer('{"title": "A tit')

    client = ByRaw()
    rows = extract_batch(config, [bad, good], [], client)
    assert rows[0].status is ExtractStatus.ERROR
    assert rows[0].error is not None
    assert rows[0].error.kind is ErrorKind.MALFORMED_EXTRACTION
    assert rows[1].status is ExtractStatus.OK
    assert client.calls == {"bad raw": MAX_ANSWER_ATTEMPTS, "good raw": 2}
    assert not _cache_file(params.cache_dir, make_cache_key(params, bad)).exists()
    assert _cache_file(params.cache_dir, make_cache_key(params, good)).is_file()


def test_cached_malformed_answer_is_final_without_a_request(tmp_path: Path) -> None:
    # expects: a malformed answer already in the cache raises
    # MalformedExtractionError on every run without a request, and stays in place
    config = b.config(tmp_path, max_error_ratio=1.0)
    entry = b.bib(1)
    path = _prefill(config.extract, entry, text="not json")
    before = path.read_bytes()
    client = FakeClient(_answer())
    with pytest.raises(MalformedExtractionError):
        extract_fields(config.extract, entry, client)
    rows = extract_batch(config, [entry], [], client)
    assert rows[0].error is not None
    assert rows[0].error.kind is ErrorKind.MALFORMED_EXTRACTION
    assert client.bodies == []
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    "failure", [TransientItemError("busy"), PermanentItemError("bad")]
)
def test_client_failures_are_not_cached_and_asked_again(
    tmp_path: Path, failure: Exception
) -> None:
    # expects: a transient or permanent client failure leaves no cache file, so
    # the next call asks the client again and then succeeds
    params = b.config(tmp_path).extract
    entry = b.bib(1)
    client = FakeClient(failure, _answer())
    with pytest.raises(type(failure)):
        extract_fields(params, entry, client)
    assert not _cache_file(params.cache_dir, make_cache_key(params, entry)).exists()
    assert extract_fields(params, entry, client).status is ExtractStatus.OK
    assert len(client.bodies) == 2


CORRUPT = [
    pytest.param(b"\xff\xfe\x00 not utf-8", id="bad-bytes"),
    pytest.param(b"", id="empty"),
    pytest.param(b"not json at all", id="not-json"),
    pytest.param(b"[]", id="a-list"),
    pytest.param(b'{"text": "x"}', id="missing-keys"),
    pytest.param(
        b'{"text":"x","model":"model","system_fingerprint":"f","extra":"y"}',
        id="extra-key",
    ),
    pytest.param(
        b'{"text":1,"model":"model","system_fingerprint":"f"}', id="wrong-type"
    ),
]


@pytest.mark.parametrize("content", CORRUPT)
def test_corrupt_cache_file_is_permanent_and_left_in_place(
    tmp_path: Path, content: bytes
) -> None:
    # expects: a cache file with bad bytes or wrong content raises
    # PermanentItemError (an ERROR row of kind PERMANENT in a batch), the model
    # is not asked and the file is untouched
    config = b.config(tmp_path, max_error_ratio=1.0)
    entry = b.bib(1, "raw")
    path = _write_cache(config.extract, entry, content)
    client = FakeClient(_answer())
    with pytest.raises(PermanentItemError):
        extract_fields(config.extract, entry, client)
    rows = extract_batch(config, [entry], [], client)
    assert rows[0].status is ExtractStatus.ERROR
    assert rows[0].error is not None
    assert rows[0].error.kind is ErrorKind.PERMANENT
    assert client.bodies == []
    assert path.read_bytes() == content


# ----------------------------------------------------------- answer parsing


@pytest.mark.parametrize(
    "text",
    [
        "not json at all",
        "[1, 2]",
        json.dumps({"title": "T", "authors": [], "venue": None}),
        json.dumps({"title": "T"}),
        json.dumps(
            {"title": "T", "authors": [], "venue": None, "year": 1, "extra": 1}
        ),
        _object(year=True),
        _object(year=2020.0),
        _object(year="2020"),
        _object(authors="A Author"),
        _object(authors=["A Author", 7]),
        _object(title=5),
        _object(venue=["Nature"]),
    ],
    ids=[
        "not-json",
        "not-object",
        "missing-key",
        "partial-keys",
        "extra-key",
        "year-bool",
        "year-float",
        "year-string",
        "authors-not-list",
        "author-not-str",
        "title-not-str",
        "venue-not-str",
    ],
)
def test_strict_parsing_rejects_malformed_answers(tmp_path: Path, text: str) -> None:
    # expects: an answer that is no object with exactly the four keys and the
    # documented types raises MalformedExtractionError and gives a
    # MALFORMED_EXTRACTION row
    config = b.config(tmp_path, max_error_ratio=1.0)
    with pytest.raises(MalformedExtractionError):
        extract_fields(config.extract, b.bib(1), FakeClient(_answer(text)))
    other = b.bib(2, raw="another raw")
    extractions = extract_batch(config, [other], [], FakeClient(_answer(text)))
    assert extractions[0].status is ExtractStatus.ERROR
    assert extractions[0].error is not None
    assert extractions[0].error.kind is ErrorKind.MALFORMED_EXTRACTION


def test_null_authors_are_read_as_an_empty_list(tmp_path: Path) -> None:
    # expects: "authors": null parses like an empty author list
    config = b.config(tmp_path)
    extraction = extract_fields(
        config.extract, b.bib(1), FakeClient(_answer(_object(authors=None)))
    )
    assert extraction.status is ExtractStatus.OK
    assert extraction.authors == ()


def test_empty_object_answer_gives_no_result(tmp_path: Path) -> None:
    # expects: the answer "{}" (no field found) is NO_RESULT without any field
    # and without an error, not a malformed answer
    config = b.config(tmp_path)
    extraction = extract_fields(config.extract, b.bib(1), FakeClient(_answer("{}")))
    assert extraction.status is ExtractStatus.NO_RESULT
    assert extraction.title is None
    assert extraction.error is None
    assert not extraction.authors
    assert extraction.venue is None
    assert extraction.year is None


def test_model_mismatch_is_permanent_not_retried_and_not_cached(
    tmp_path: Path,
) -> None:
    # expects: an answer whose model differs from params.model raises
    # PermanentItemError (not Malformed) after one request and is not cached, so
    # the second call asks again; the batch row has kind PERMANENT, and a
    # pre-filled answer of another model is rejected without a request
    config = b.config(tmp_path, max_error_ratio=1.0)
    params = config.extract
    entry = b.bib(1)
    client = FakeClient(_answer(model="substitute", fingerprint="fp"))
    with pytest.raises(PermanentItemError) as fresh:
        extract_fields(params, entry, client)
    assert not isinstance(fresh.value, MalformedExtractionError)
    assert len(client.bodies) == 1
    assert not _cache_file(params.cache_dir, make_cache_key(params, entry)).exists()
    with pytest.raises(PermanentItemError):
        extract_fields(params, entry, client)
    assert len(client.bodies) == 2
    cached_entry = b.bib(2, raw="cached raw")
    _prefill(params, cached_entry, model="substitute")
    rows = extract_batch(config, [cached_entry], [], client)
    assert rows[0].error is not None
    assert rows[0].error.kind is ErrorKind.PERMANENT
    assert len(client.bodies) == 2


# ----------------------------------------------------------- NO_RESULT rules


@pytest.mark.parametrize(
    ("title", "venue"),
    [
        ("", None),
        ("   \t", None),
        (None, "Nature"),
        ("N/A", None),
        ("Unknown", None),
        (" NuLL ", None),
        ("Not Provided", None),
        ("Nature Physics", "Nature Physics"),
        ("Physical Review Letters", "Physical Review Letters 54"),
        ("Phys. Rev. Lett.", "Physical Review Letters"),
        ("Phys. Rev. A 54, 1862", None),
        ("New Journal of Physics", None),
    ],
    ids=[
        "empty",
        "whitespace",
        "null",
        "placeholder-n/a",
        "placeholder-unknown",
        "placeholder-null-string",
        "placeholder-not-provided",
        "venue-equal",
        "title-contained-in-venue",
        "abbreviation-title",
        "abbreviation-extraction",
        "short-journal-name",
    ],
)
def test_answers_without_a_real_title_give_no_result(
    tmp_path: Path, title: str | None, venue: str | None
) -> None:
    # expects: empty/blank/null titles, placeholders, venue-like titles,
    # abbreviation extractions and short journal names give NO_RESULT, no title
    # but the authors, venue and year of the answer
    config = b.config(tmp_path)
    text = _object(title=title, venue=venue)
    extraction = extract_fields(config.extract, b.bib(1), FakeClient(_answer(text)))
    assert extraction.status is ExtractStatus.NO_RESULT
    assert extraction.title is None
    assert extraction.error is None
    assert extraction.authors == ("A Author",)
    assert extraction.venue == venue
    assert extraction.year == 2020


@pytest.mark.parametrize(
    ("title", "venue", "expected"),
    [
        ("Nature of the chemical bond", "Nature", "Nature of the chemical bond"),
        (
            "The Physical Review of Gravity",
            "Physical Review",
            "The Physical Review of Gravity",
        ),
        (
            "Annals of Mathematics and the Nature of Proof",
            "Annals of Mathematics",
            "Annals of Mathematics and the Nature of Proof",
        ),
        (
            " Stratification of the secant variety ",
            "Nature",
            "Stratification of the secant variety",
        ),
    ],
    ids=["nature-of-bond", "venue-in-middle", "venue-as-prefix", "stripped"],
)
def test_a_real_title_stays_ok_and_is_stripped(
    tmp_path: Path, title: str, venue: str, expected: str
) -> None:
    # expects: a title that merely contains the venue as a token, or is no
    # placeholder, venue or journal name, stays OK; surrounding whitespace goes
    text = _object(title=title, venue=venue)
    extraction = extract_fields(
        b.config(tmp_path).extract, b.bib(1), FakeClient(_answer(text))
    )
    assert extraction.status is ExtractStatus.OK
    assert extraction.title == expected


# ----------------------------------------------------------- errors and halts


def test_client_errors_become_error_rows_of_their_kind(tmp_path: Path) -> None:
    # expects: TransientItemError and PermanentItemError from the client give
    # ERROR extractions of kind TRANSIENT and PERMANENT, in entry order
    config = _serial(b.config(tmp_path, max_error_ratio=1.0))
    client = FakeClient(TransientItemError("busy"), PermanentItemError("bad"))
    entries = [b.bib(1, raw="first"), b.bib(2, raw="second")]
    extractions = extract_batch(config, entries, [], client)
    assert [c.status for c in extractions] == [ExtractStatus.ERROR] * 2
    kinds = [c.error.kind for c in extractions if c.error is not None]
    assert kinds == [ErrorKind.TRANSIENT, ErrorKind.PERMANENT]


def test_cache_miss_without_client_or_endpoint_is_permanent(tmp_path: Path) -> None:
    # expects: client=None, endpoint=None and an empty cache raise
    # PermanentItemError (no network); the batch row has kind PERMANENT
    config = b.config(tmp_path, max_error_ratio=1.0)
    assert config.extract.endpoint is None
    with pytest.raises(PermanentItemError):
        extract_fields(config.extract, b.bib(1))
    extractions = extract_batch(config, [b.bib(1)], [])
    assert extractions[0].status is ExtractStatus.ERROR
    assert extractions[0].error is not None
    assert extractions[0].error.kind is ErrorKind.PERMANENT


def test_prompt_version_mismatch_is_a_config_error(tmp_path: Path) -> None:
    # expects: params.prompt_version different from PROMPT_VERSION raises
    # ConfigError (not an item error), also from the batch
    config = b.config(tmp_path, max_error_ratio=1.0)
    stale = replace(
        config, extract=replace(config.extract, prompt_version=PROMPT_VERSION + 1)
    )
    client = FakeClient(_answer())
    with pytest.raises(ConfigError):
        extract_fields(stale.extract, b.bib(1), client)
    with pytest.raises(ConfigError):
        extract_batch(stale, [b.bib(1)], [], client)
    assert client.bodies == []


def test_fingerprint_change_within_a_batch_halts_the_stage(tmp_path: Path) -> None:
    # expects: a system_fingerprint that changes between fresh answers of one
    # batch raises StageHaltError whose rows start with the first extraction
    config = _serial(b.config(tmp_path, max_error_ratio=1.0))
    client = FakeClient(_answer(fingerprint="fp-1"), _answer(fingerprint="fp-2"))
    entries = [b.bib(1, raw="first"), b.bib(2, raw="second"), b.bib(3, raw="third")]
    with pytest.raises(StageHaltError) as caught:
        extract_batch(config, entries, [], client)
    first = caught.value.rows[0]
    assert isinstance(first, Extraction)
    assert first.entry_id == b.entry_id(1)
    assert first.title == "A title"


def test_fingerprint_of_a_cached_answer_counts_against_a_fresh_one(
    tmp_path: Path,
) -> None:
    # expects: a cached answer with fingerprint fp-old followed by a fresh answer
    # with fp-new in one batch raises StageHaltError
    config = b.config(tmp_path, max_error_ratio=1.0)
    cached = b.bib(1, raw="cached raw")
    _prefill(config.extract, cached, fingerprint="fp-old")
    client = FakeClient(_answer(fingerprint="fp-new"))
    with pytest.raises(StageHaltError):
        extract_batch(config, [cached, b.bib(2, raw="fresh raw")], [], client)


def test_client_stage_halt_propagates_with_the_rows_so_far(tmp_path: Path) -> None:
    # expects: a StageHaltError raised by the client (rejected key) for the
    # second entry is not turned into an error row: extract_batch raises that
    # same error, and its rows carry the first extraction
    config = _serial(b.config(tmp_path, max_error_ratio=1.0))
    rejected = StageHaltError("key rejected")
    client = FakeClient(_answer(), rejected)
    entries = [b.bib(n, raw=f"raw {n}") for n in range(1, 4)]
    with pytest.raises(StageHaltError) as caught:
        extract_batch(config, entries, [], client)
    assert caught.value is rejected
    rows = [r for r in caught.value.rows if isinstance(r, Extraction)]
    assert [r.entry_id for r in rows] == [b.entry_id(1)]


def test_batch_skips_resolved_entries_and_needs_no_model(tmp_path: Path) -> None:
    # expects: a fully resolved chunk and an empty chunk both give no extractions
    # and never call the client
    config = b.config(tmp_path)
    client = FakeClient(AssertionError("no model call expected"))
    resolved = [ResolvedWork(b.entry_id(1), b.work(1))]
    assert list(extract_batch(config, [b.bib(1)], resolved, client)) == []
    assert list(extract_batch(config, [], [], client)) == []
    assert client.bodies == []


def test_batch_halts_when_too_many_entries_fail(tmp_path: Path) -> None:
    # expects: StageHaltError when the failed share exceeds max_error_ratio
    # (every entry fails, ratio 0.5)
    config = b.config(tmp_path, max_error_ratio=0.5)
    client = FakeClient(PermanentItemError("bad"))
    entries = [b.bib(1, raw="first"), b.bib(2, raw="second")]
    with pytest.raises(StageHaltError):
        extract_batch(config, entries, [], client)


def test_blank_raw_text_gives_no_result_without_client_call_or_cache(
    tmp_path: Path,
) -> None:
    # expects: an entry with empty or whitespace-only raw text yields NO_RESULT
    # with no request and no cache file, and does not halt a cache-only batch
    # with max_error_ratio 0
    config = b.config(tmp_path)
    client = FakeClient(_answer())
    for raw in ("", "  \n\t"):
        single = extract_fields(config.extract, b.bib(1, raw=raw), client)
        assert (single.status, single.cache_key) == (ExtractStatus.NO_RESULT, None)
    batch = extract_batch(config, [b.bib(2, raw=""), b.bib(3, raw=" ")], [], client)
    assert [c.status for c in batch] == [ExtractStatus.NO_RESULT] * 2
    assert client.bodies == []
    assert not config.extract.cache_dir.exists()
    strict = b.config(tmp_path, max_error_ratio=0.0)
    cache_only = extract_batch(strict, [b.bib(1, raw="")], [])
    assert [c.status for c in cache_only] == [ExtractStatus.NO_RESULT]


# ------------------------------------------------------------- thread pool


class EchoClient:
    """A fake model that answers with the raw text as title; early entries are slow."""

    def __init__(self, fingerprints: Mapping[str, str] | None = None) -> None:
        self.fingerprints = fingerprints or {}
        self.threads: set[int] = set()
        self._lock = threading.Lock()

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        messages = body["messages"]
        assert isinstance(messages, list)
        raw = str(messages[1]["content"])
        with self._lock:
            self.threads.add(threading.get_ident())
        time.sleep(0.05 if raw in {"raw 1", "raw 2"} else 0.0)
        text = _object(title=f"Title of {raw}")
        return _answer(text, fingerprint=self.fingerprints.get(raw, "fp-1"))


class HaltingClient(EchoClient):
    """An echo model whose service rejects the key for one raw text."""

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        messages = body["messages"]
        assert isinstance(messages, list)
        if messages[1]["content"] == "raw 2":
            raise StageHaltError("rejected")
        return super().complete(body)


def _cached(params: ExtractParams, entries: list[BibEntry]) -> list[bool]:
    """Whether each entry has a cache file."""
    return [
        _cache_file(params.cache_dir, make_cache_key(params, e)).exists()
        for e in entries
    ]


def test_parallel_requests_keep_the_entry_order(tmp_path: Path) -> None:
    # expects: with several workers and slow early requests the extractions still
    # come in entry order, one per entry, and no more threads than workers ask
    # the client
    config = _parallel(b.config(tmp_path))
    entries = [b.bib(n, raw=f"raw {n}") for n in range(1, 9)]
    client = EchoClient()
    extractions = extract_batch(config, entries, [], client)
    assert [c.entry_id for c in extractions] == [e.entry_id for e in entries]
    assert [c.title for c in extractions] == [f"Title of raw {n}" for n in range(1, 9)]
    assert len(client.threads) <= 4


def test_fingerprint_pin_follows_entry_order_not_completion_order(
    tmp_path: Path,
) -> None:
    # expects: the first entry (slowest answer, fp-1) pins the fingerprint, so
    # the faster second answer (fp-2) halts the stage and the rows carry the
    # first extraction
    config = _parallel(b.config(tmp_path, max_error_ratio=1.0))
    client = EchoClient({"raw 2": "fp-2"})
    entries = [b.bib(n, raw=f"raw {n}") for n in range(1, 4)]
    with pytest.raises(StageHaltError) as caught:
        extract_batch(config, entries, [], client)
    rows = caught.value.rows
    assert [r.entry_id for r in rows if isinstance(r, Extraction)] == [
        b.entry_id(1)
    ]


@pytest.mark.parametrize(
    ("client", "stored"),
    [
        (EchoClient({"raw 2": "fp-2"}), [True, False, True, True]),
        (EchoClient({"raw 2": "fp-2", "raw 4": "fp-2"}), [True, False, True, False]),
        (HaltingClient(), [True, False, True, True]),
    ],
    ids=["fingerprint-halt", "other-fingerprint-not-stored", "client-halt"],
)
def test_a_halt_stores_the_completed_answers_that_are_still_valid(
    tmp_path: Path, client: EchoClient, stored: list[bool]
) -> None:
    # expects: after a halt at entry 2 the offending answer is not cached; the
    # other completed answers are, unless their fingerprint differs from the
    # pinned one
    config = _parallel(b.config(tmp_path, max_error_ratio=1.0))
    entries = [b.bib(n, raw=f"raw {n}") for n in range(1, 5)]
    with pytest.raises(StageHaltError):
        extract_batch(config, entries, [], client)
    assert _cached(config.extract, entries) == stored


# ------------------------------------------------------------ cache wrapper


def test_caching_client_caches_the_raw_answer_and_never_caches_failures(
    tmp_path: Path,
) -> None:
    # expects: the wrapper asks the inner client once per body, writes the file
    # at the documented path and serves later calls from it; a failure of the
    # inner client leaves no file and the next call asks the inner client again
    params = b.config(tmp_path).extract
    body = build_request_body(params, b.bib(1))
    inner = FakeClient(TransientItemError("busy"), _answer("not even json"))
    wrapper = CachingExtractionClient(params.cache_dir, inner)
    with pytest.raises(TransientItemError):
        wrapper.complete(body)
    assert not any(p.is_file() for p in params.cache_dir.rglob("*"))
    assert wrapper.complete(body) == wrapper.complete(body) == _answer("not even json")
    assert len(inner.bodies) == 2
    assert _cache_file(params.cache_dir, make_cache_key(params, b.bib(1))).is_file()


def test_caching_client_without_inner_client_is_cache_only(tmp_path: Path) -> None:
    # expects: a miss without an inner client raises PermanentItemError, a hit
    # is served
    params = b.config(tmp_path).extract
    entry = b.bib(1)
    body = build_request_body(params, entry)
    wrapper = CachingExtractionClient(params.cache_dir, None)
    with pytest.raises(PermanentItemError):
        wrapper.complete(body)
    _prefill(params, entry)
    assert wrapper.complete(body) == _answer()


# ----------------------------------------------------------------- SDK client

DUMMY_KEY = "dummy-test-key"
ENDPOINT = "https://models.example.invalid/v1"
REQUEST_BODY: dict[str, object] = {
    "model": "m",
    "temperature": 0.0,
    "disable_fallbacks": True,
    "response_format": {"type": "json_object"},
    "messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "raw"},
    ],
}
OK_REPLY = {
    "id": "x",
    "object": "chat.completion",
    "created": 0,
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "hello"},
        }
    ],
    "model": "m",
    "system_fingerprint": "fp",
}

Handler = Callable[[httpx2.Request], httpx2.Response]


class _Service:
    """A scripted service; each call takes the next outcome (the last repeats)."""

    def __init__(
        self, *outcomes: int | dict[str, object] | Exception | httpx2.Response
    ) -> None:
        self.outcomes = list(outcomes)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        index = min(len(self.requests), len(self.outcomes) - 1)
        self.requests.append(request)
        outcome = self.outcomes[index]
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, httpx2.Response):
            return outcome
        if isinstance(outcome, int):
            return httpx2.Response(outcome, json={"error": {"message": "no"}})
        return httpx2.Response(200, json=outcome)


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the SDK's retry waits instead of sleeping."""
    waited: list[float] = []
    monkeypatch.setattr(time, "sleep", waited.append)
    return waited


def _client(service: Handler) -> OpenAIExtractionClient:
    transport = httpx2.MockTransport(service)
    return OpenAIExtractionClient(
        ENDPOINT,
        DUMMY_KEY,
        MAX_RETRIES,
        5.0,
        openai.DefaultHttpxClient(transport=transport, follow_redirects=False),
    )


def _assert_no_key(error: BaseException) -> None:
    assert DUMMY_KEY not in str(error)
    assert DUMMY_KEY not in repr(error)
    assert DUMMY_KEY not in "".join(map(str, error.args))


def test_success_posts_the_body_and_parses_text_model_and_fingerprint(
    sleeps: list[float],
) -> None:
    # expects: a 200 reply gives an ExtractionAnswer with the content, model and
    # fingerprint after one request and no wait; the request is a POST to
    # <endpoint>/chat/completions with the key only in the Authorization header
    # and the JSON body equal to the given one, disable_fallbacks included; a
    # reply without system_fingerprint gives the empty fingerprint
    service = _Service(OK_REPLY)
    answer = _client(service).complete(REQUEST_BODY)
    fields = (answer.text, answer.model, answer.system_fingerprint)
    assert fields == ("hello", "m", "fp")
    assert len(service.requests) == 1
    assert sleeps == []
    request = service.requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"{ENDPOINT}/chat/completions"
    assert request.headers["Authorization"] == f"Bearer {DUMMY_KEY}"
    assert json.loads(request.content) == REQUEST_BODY
    assert DUMMY_KEY not in str(request.url)
    assert DUMMY_KEY.encode() not in request.content
    bare = {k: v for k, v in OK_REPLY.items() if k != "system_fingerprint"}
    assert _client(_Service(bare)).complete(REQUEST_BODY).system_fingerprint == ""


def test_429_then_200_succeeds_after_one_retry(sleeps: list[float]) -> None:
    # expects: status 429 followed by 200 returns the answer after two requests
    # and one wait made by the SDK
    service = _Service(429, OK_REPLY)
    assert _client(service).complete(REQUEST_BODY).text == "hello"
    assert len(service.requests) == 2
    assert len(sleeps) == 1


def test_retry_waits_back_off_exponentially_with_jitter(
    sleeps: list[float],
) -> None:
    # expects: consecutive 429 waits lie in [0.5, 1] times the doubling base
    # delay, capped at the maximum delay
    service = _Service(*([429] * MAX_RETRIES), OK_REPLY)
    assert _client(service).complete(REQUEST_BODY).text == "hello"
    assert len(sleeps) == MAX_RETRIES
    for attempt, wait in enumerate(sleeps):
        top = min(RETRY_BASE_DELAY_SECONDS * 2**attempt, RETRY_MAX_DELAY_SECONDS)
        assert top * 0.5 <= wait <= top


def test_retry_after_header_sets_the_wait(sleeps: list[float]) -> None:
    # expects: a Retry-After value in seconds is the wait, capped at the
    # maximum delay; an unusable value falls back to the backoff
    huge = httpx2.Response(429, headers={"Retry-After": "100000"})
    exact = httpx2.Response(429, headers={"Retry-After": "7"})
    junk = httpx2.Response(503, headers={"Retry-After": "soon"})
    service = _Service(exact, huge, junk, OK_REPLY)
    assert _client(service).complete(REQUEST_BODY).text == "hello"
    assert sleeps[0] == 7.0
    assert sleeps[1] == RETRY_MAX_DELAY_SECONDS
    base = RETRY_BASE_DELAY_SECONDS * 4
    assert 0.5 * base <= sleeps[2] <= base


def test_retrying_stops_when_the_wait_budget_is_spent(
    sleeps: list[float],
) -> None:
    # expects: Retry-After waits of the maximum delay stop the retrying once
    # the total would exceed the budget, ending as TransientItemError
    slow = httpx2.Response(429, headers={"Retry-After": "1000"})
    service = _Service(*([slow] * (MAX_RETRIES + 1)))
    with pytest.raises(TransientItemError):
        _client(service).complete(REQUEST_BODY)
    assert sum(sleeps) <= RETRY_MAX_TOTAL_WAIT_SECONDS
    assert len(service.requests) == len(sleeps) + 1
    assert len(service.requests) < MAX_RETRIES + 1


def test_a_retry_is_logged_without_key_or_headers(
    sleeps: list[float], caplog: pytest.LogCaptureFixture
) -> None:
    # expects: one warning per retry naming status and wait, no key
    service = _Service(429, 503, OK_REPLY)
    with caplog.at_level("WARNING"):
        _client(service).complete(REQUEST_BODY)
    assert len(caplog.records) == 2
    assert "429" in caplog.text and "503" in caplog.text
    assert DUMMY_KEY not in caplog.text


@pytest.mark.parametrize(
    ("code", "error", "requests", "waits"),
    [
        (429, TransientItemError, MAX_RETRIES + 1, MAX_RETRIES),
        (408, TransientItemError, MAX_RETRIES + 1, MAX_RETRIES),
        (503, TransientItemError, MAX_RETRIES + 1, MAX_RETRIES),
        (401, StageHaltError, 1, 0),
        (403, StageHaltError, 1, 0),
        (400, PermanentItemError, 1, 0),
        (404, PermanentItemError, 1, 0),
        (422, PermanentItemError, 1, 0),
        (301, PermanentItemError, 1, 0),
        (308, PermanentItemError, 1, 0),
    ],
)
def test_status_codes_map_to_the_documented_failure(
    sleeps: list[float],
    code: int,
    error: type[Exception],
    requests: int,
    waits: int,
) -> None:
    # expects: 429, 408 and 5xx are retried and end as TransientItemError; 401
    # and 403 halt the stage at once; other 4xx statuses and redirects (which
    # are not followed, so the key cannot reach another address) are permanent
    # after one request; no message contains the key
    service = _Service(code)
    with pytest.raises(error) as caught:
        _client(service).complete(REQUEST_BODY)
    assert len(service.requests) == requests
    assert len(sleeps) == waits
    _assert_no_key(caught.value)


@pytest.mark.parametrize("failure", ["connect", "timeout"])
def test_connection_trouble_and_timeouts_are_transient(
    sleeps: list[float], failure: str
) -> None:
    # expects: a connection error or a timeout on every attempt ends as
    # TransientItemError after MAX_RETRIES + 1 requests, without the key
    def build(request: httpx2.Request) -> Exception:
        if failure == "connect":
            return httpx2.ConnectError("refused", request=request)
        return httpx2.ReadTimeout("slow", request=request)

    attempts: list[httpx2.Request] = []

    def service(request: httpx2.Request) -> httpx2.Response:
        attempts.append(request)
        raise build(request)

    with pytest.raises(TransientItemError) as caught:
        _client(service).complete(REQUEST_BODY)
    assert len(attempts) == MAX_RETRIES + 1
    _assert_no_key(caught.value)


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, json={**OK_REPLY, "choices": []}),
        httpx2.Response(
            200,
            json={
                **OK_REPLY,
                "choices": [{"index": 0, "message": {"role": "assistant"}}],
            },
        ),
        httpx2.Response(200, json={**OK_REPLY, "model": ""}),
        httpx2.Response(
            200, text="<html>gateway</html>", headers={"Content-Type": "text/html"}
        ),
        httpx2.Response(
            200, text="not json at all", headers={"Content-Type": "application/json"}
        ),
        httpx2.Response(200, json={**OK_REPLY, "choices": [{"index": 0}]}),
        httpx2.Response(200, json=["a", "list"]),
    ],
    ids=[
        "no-choice",
        "no-content",
        "no-model",
        "html",
        "json-header-bad-body",
        "choice-without-message",
        "not-an-object",
    ],
)
def test_a_200_reply_without_usable_content_is_permanent(
    sleeps: list[float], response: httpx2.Response
) -> None:
    # expects: a 200 reply with no choice, content or model, or that is HTML,
    # claims JSON but is not, or is no object raises PermanentItemError (no other
    # exception type) after one request, without the key
    service = _Service(response)
    with pytest.raises(PermanentItemError) as caught:
        _client(service).complete(REQUEST_BODY)
    assert len(service.requests) == 1
    _assert_no_key(caught.value)


@pytest.mark.parametrize(
    "endpoint",
    ["http://models.example.invalid/v1", "ftp://x", "models.example.invalid"],
)
@pytest.mark.parametrize("key", [None, DUMMY_KEY], ids=["no-key", "key-set"])
def test_non_https_endpoint_is_refused_before_the_key_is_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, endpoint: str, key: str | None
) -> None:
    # expects: a non-https endpoint raises ConfigError about https whether or not
    # the key variable is set (it is judged before the key), and the error never
    # contains the key
    if key is None:
        monkeypatch.delenv(API_KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(API_KEY_ENV, key)
    with pytest.raises(ConfigError, match="https") as caught:
        make_http_client(ExtractParams(1, "m", tmp_path / "c", endpoint))
    _assert_no_key(caught.value)


def test_make_http_client_needs_an_endpoint_and_a_key_and_builds_the_client(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # expects: ConfigError without an endpoint; ConfigError naming only the
    # variable API_KEY_ENV (SCADS_API_KEY) for an https endpoint without a key;
    # with both, an OpenAIExtractionClient
    assert API_KEY_ENV == "SCADS_API_KEY"
    params = ExtractParams(1, "m", tmp_path / "c", ENDPOINT)
    with pytest.raises(ConfigError):
        make_http_client(replace(params, endpoint=None))
    monkeypatch.delenv(API_KEY_ENV, raising=False)
    with pytest.raises(ConfigError, match=API_KEY_ENV):
        make_http_client(params)
    monkeypatch.setenv(API_KEY_ENV, DUMMY_KEY)
    assert isinstance(make_http_client(params), OpenAIExtractionClient)


def test_lone_surrogate_in_an_answer_becomes_replacement_character() -> None:
    # expects: a lone \ud83d escape turns into U+FFFD in title, authors and
    # venue; a valid pair stays one emoji; the result encodes as UTF-8
    from citematch.core.contracts import CacheKey, EntryId
    from citematch.linking.extract import _citation_from_text

    text = json.dumps(
        {
            "title": "A \\ud83d title \\ud83d\\ude00",
            "authors": ["B\\ud83d"],
            "venue": "V\\ude00",
            "year": 2020,
        }
    ).replace("\\\\", "\\")
    result = _citation_from_text(EntryId("e"), CacheKey("k"), text)
    assert result.title == "A � title \U0001f600"
    assert result.authors == ("B�",)
    assert result.venue == "V�"
    result.title.encode("utf-8")


def _limited(service: Handler, ceiling: int) -> OpenAIExtractionClient:
    transport = httpx2.MockTransport(service)
    return OpenAIExtractionClient(
        ENDPOINT,
        DUMMY_KEY,
        MAX_RETRIES,
        5.0,
        openai.DefaultHttpxClient(transport=transport, follow_redirects=False),
        max_concurrency=ceiling,
    )


def test_a_429_burst_halves_the_limit_once_and_successes_restore_it(
    sleeps: list[float],
) -> None:
    # expects: four parallel first attempts that all get 429 halve the limit
    # once (8 -> 4), not four times; later successes raise it to the ceiling
    barrier = threading.Barrier(4)
    seen: list[int] = []
    lock = threading.Lock()

    def service(request: httpx2.Request) -> httpx2.Response:
        with lock:
            first = len(seen) < 4
            seen.append(1)
        if first:
            barrier.wait(timeout=5)
            return httpx2.Response(429, json={"error": {"message": "no"}})
        return httpx2.Response(200, json=OK_REPLY)

    client = _limited(service, 8)
    limit = client._limit
    assert limit is not None
    threads = [
        threading.Thread(target=client.complete, args=(REQUEST_BODY,))
        for _ in range(4)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    # Halved once (4.0), then four successes added 1/4, 1/4.25, ... each.
    assert 4.0 < limit.limit < 5.0
    for _ in range(40):
        client.complete(REQUEST_BODY)
    assert limit.limit == 8.0


def test_in_flight_requests_never_exceed_the_limit(sleeps: list[float]) -> None:
    # expects: with ceiling 2 and eight threads, at most two requests are in
    # the service at the same time
    state = {"now": 0, "peak": 0}
    lock = threading.Lock()

    def service(request: httpx2.Request) -> httpx2.Response:
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0)
        with lock:
            state["now"] -= 1
        return httpx2.Response(200, json=OK_REPLY)

    client = _limited(service, 2)
    threads = [
        threading.Thread(target=client.complete, args=(REQUEST_BODY,))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert state["peak"] <= 2


# ------------------------------------------------------ title plausibility


TOMADIN_RAW = "A. Tomadin and R. Fazio, J. Opt. Soc. Am. B 27, A130 (2010). Also."
TOMADIN = _object(
    title="A. Tomadin and R. Fazio",
    authors=["A. Tomadin", "R. Fazio"],
    venue="J. Opt. Soc. Am. B",
    year=2010,
)
NATURE = _object(
    title="Nature 409, 63",
    authors=["A. Sørensen", "L.-M. Duan", "J. I. Cirac", "P. Zoller"],
    venue="Nature",
    year=2001,
)


@pytest.mark.parametrize(
    ("title", "authors", "venue", "problem"),
    [
        (
            "A. Tomadin and R. Fazio",
            ("A. Tomadin", "R. Fazio"),
            "J. Opt. Soc. Am. B",
            TitleProblem.AUTHOR_LIST,
        ),
        ("Smith et al.", ("J. Smith", "K. Lee"), None, TitleProblem.AUTHOR_LIST),
        (
            "Nature 409, 63",
            ("A. Sørensen", "P. Zoller"),
            "Nature",
            TitleProblem.VENUE_NUMBERS,
        ),
        # A generic phrase of the reference is out of reach of the cheap rules.
        (
            "Commissioned article",
            ("A. Bassi", "K. Lochan", "H. Ulbricht"),
            "Rev. Mod. Phys.",
            None,
        ),
        ("Rational singularities", ("M. Artin",), "Amer. J. Math.", None),
        ("Semibricks", ("S. Asai",), "Int. Math. Res. Not.", None),
        ("Planck 2018 results", ("N. Aghanim",), "Astron. Astrophys.", None),
        ("A title", (), None, None),
        ("A title", None, None, None),
    ],
)
def test_title_problem_rules(
    title: str,
    authors: tuple[str, ...] | None,
    venue: str | None,
    problem: TitleProblem | None,
) -> None:
    # expects: a title made of author names or of venue words plus numbers is
    # implausible, while short correct titles, titles with a year and the
    # generic "Commissioned article" (a documented limitation) pass
    assert find_title_problem(title, authors, venue) is problem


def test_implausible_title_is_corrected_by_one_follow_up(tmp_path: Path) -> None:
    # expects: an implausible title triggers exactly one corrective request,
    # which is the first request plus the first answer and the named problem;
    # a plausible corrected title is used, the record names the problem, both
    # titles and the corrective key, and cache_key stays the first key
    params = b.config(tmp_path).extract
    entry = b.bib(1, raw=TOMADIN_RAW)
    corrected = _object(
        title="Quantum phase transitions",
        authors=["A. Tomadin", "R. Fazio"],
        venue="J. Opt. Soc. Am. B",
        year=2010,
    )
    client = FakeClient(_answer(TOMADIN), _answer(corrected))
    result = extract_fields(params, entry, client)
    first_body = build_request_body(params, entry)
    retry_body = build_correction_body(
        first_body, TOMADIN, "A. Tomadin and R. Fazio", TitleProblem.AUTHOR_LIST
    )
    assert client.bodies == [first_body, retry_body]
    messages = cast(list[dict[str, str]], retry_body["messages"])
    assert messages[2] == {"role": "assistant", "content": TOMADIN}
    assert messages[3]["role"] == "user"
    assert '"A. Tomadin and R. Fazio"' in messages[3]["content"]
    retry_key = _key_of(retry_body)
    assert result.status is ExtractStatus.OK
    assert result.title == "Quantum phase transitions"
    assert result.cache_key == make_cache_key(params, entry)
    assert result.title_check == TitleCheck(
        TitleProblem.AUTHOR_LIST,
        "A. Tomadin and R. Fazio",
        "Quantum phase transitions",
        retry_key,
        TitleCheckOutcome.CORRECTED,
    )
    # Both answers are cached under their own keys, so a cache-only rerun
    # gives the same result without a request.
    assert _cache_file(params.cache_dir, make_cache_key(params, entry)).exists()
    assert _cache_file(params.cache_dir, retry_key).exists()
    assert extract_fields(params, entry) == result


@pytest.mark.parametrize(
    "retried",
    [NATURE, _object(title=None, authors=["A. Sørensen"], venue="Nature")],
    ids=["still-implausible", "no-title"],
)
def test_title_is_dropped_when_the_follow_up_fails(
    tmp_path: Path, retried: str
) -> None:
    # expects: if the corrective answer again has an implausible title or has
    # none, the entry is title-less (NO_RESULT) with the authors, venue and
    # year of the corrective answer, and the record says DROPPED
    params = b.config(tmp_path).extract
    entry = b.bib(1, raw="A. Sørensen et al., Nature 409, 63 (2001).")
    client = FakeClient(_answer(NATURE), _answer(retried))
    result = extract_fields(params, entry, client)
    expected = json.loads(retried)
    assert len(client.bodies) == 2
    assert result.status is ExtractStatus.NO_RESULT
    assert result.title is None
    assert result.authors == tuple(expected["authors"])
    assert result.venue == expected["venue"]
    assert result.cache_key == make_cache_key(params, entry)
    assert result.title_check is not None
    assert result.title_check.problem is TitleProblem.VENUE_NUMBERS
    assert result.title_check.first_title == "Nature 409, 63"
    assert result.title_check.retry_title == expected["title"]
    assert result.title_check.outcome is TitleCheckOutcome.DROPPED


def test_plausible_title_needs_no_follow_up(tmp_path: Path) -> None:
    # expects: a plausible title costs one request and carries no title check
    params = b.config(tmp_path).extract
    client = FakeClient(_answer(_object(title="Semibricks", authors=["S. Asai"])))
    result = extract_fields(params, b.bib(1, raw="S. Asai, Semibricks, 2020."), client)
    assert len(client.bodies) == 1
    assert result.title == "Semibricks"
    assert result.title_check is None


def test_missing_follow_up_in_cache_only_mode_is_permanent(tmp_path: Path) -> None:
    # expects: with only the first answer cached and no client or endpoint, the
    # missing corrective answer raises PermanentItemError instead of guessing
    params = b.config(tmp_path).extract
    entry = b.bib(1, raw=TOMADIN_RAW)
    _prefill(params, entry, TOMADIN)
    with pytest.raises(PermanentItemError):
        extract_fields(params, entry)


def test_batch_shares_one_follow_up_between_equal_raw_texts(tmp_path: Path) -> None:
    # expects: two entries with the same raw text and an implausible title cost
    # one first request and one corrective request in a batch, and both get
    # the corrected result
    config = _serial(b.config(tmp_path))
    corrected = _object(title="Quantum phase transitions", authors=["A. Tomadin"])
    client = FakeClient(_answer(TOMADIN), _answer(corrected))
    entries = [b.bib(1, raw=TOMADIN_RAW), b.bib(2, raw=TOMADIN_RAW)]
    rows = extract_batch(config, entries, [], client)
    assert len(client.bodies) == 2
    assert [row.title for row in rows] == ["Quantum phase transitions"] * 2
    assert all(row.title_check is not None for row in rows)


def _key_of(body: Mapping[str, object]) -> CacheKey:
    """The cache key of a request body, by the documented recipe."""
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    digest = hashlib.sha256(f"{PROMPT_VERSION}\0{canonical}".encode()).hexdigest()
    return CacheKey(digest)
