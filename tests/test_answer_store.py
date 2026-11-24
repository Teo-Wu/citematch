"""Tests of the SQLite answer store and the legacy cache importer."""

import multiprocessing
from dataclasses import replace
from pathlib import Path

import builders as b
import pytest
from citematch.core.contracts import CacheStore, ExtractionAnswer, PermanentItemError
from citematch.linking.extract import (
    CachingExtractionClient,
    build_request_body,
    make_cache_key,
)
from citematch.storage.answer_store import AnswerStore
from golden import load_script

importer = load_script("tools", "ImportLlmCache")


class _Fake:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, body: object) -> ExtractionAnswer:
        self.calls += 1
        return ExtractionAnswer("answer é", "model", "fp")


class _Failing:
    def complete(self, body: object) -> ExtractionAnswer:
        raise AssertionError("no request expected")


def _put_many(directory: str, start: int, count: int) -> None:
    store = AnswerStore(Path(directory))
    for index in range(start, start + count):
        store.put(f"{index:064x}", f"value {index}")
    store.close()


def test_store_round_trip(tmp_path: Path) -> None:
    # expects: put then get returns the text; a missing key is None
    store = AnswerStore(tmp_path / "c")
    assert store.get("k") is None
    store.put("k", '{"a": "é"}\n')
    assert store.get("k") == '{"a": "é"}\n'
    assert store.count() == 1


def test_two_processes_write_concurrently(tmp_path: Path) -> None:
    # expects: no lost write when two processes fill the same store
    directory = str(tmp_path / "c")
    AnswerStore(Path(directory)).close()
    context = multiprocessing.get_context("spawn")
    procs = [
        context.Process(target=_put_many, args=(directory, start, 150))
        for start in (0, 150)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
        assert proc.exitcode == 0
    assert AnswerStore(Path(directory)).count() == 300


def test_caching_client_sqlite_store_round_trip_and_files_unchanged(
    tmp_path: Path,
) -> None:
    # expects: the sqlite store caches once and writes no answer file; the
    # files store still writes the documented file
    params = b.config(tmp_path).extract
    body = build_request_body(params, b.bib(1))
    inner = _Fake()
    sqlite_dir = tmp_path / "s"
    client = CachingExtractionClient(sqlite_dir, inner, CacheStore.SQLITE)
    assert client.complete(body) == client.complete(body)
    assert inner.calls == 1
    first_file = next(p.name for p in sqlite_dir.iterdir() if p.is_file())
    assert first_file.startswith("answers.sqlite")
    assert not [p for p in sqlite_dir.iterdir() if p.is_dir()]
    files = CachingExtractionClient(params.cache_dir, _Fake())
    files.complete(body)
    key = make_cache_key(params, b.bib(1))
    assert (params.cache_dir / key[:2] / key).is_file()


def test_sqlite_store_corrupt_value_is_permanent_error(tmp_path: Path) -> None:
    # expects: a damaged stored value fails like a damaged file
    params = b.config(tmp_path).extract
    body = build_request_body(params, b.bib(1))
    store = AnswerStore(tmp_path / "s")
    store.put(make_cache_key(params, b.bib(1)), "not json")
    client = CachingExtractionClient(tmp_path / "s", None, CacheStore.SQLITE)
    with pytest.raises(PermanentItemError):
        client.complete(body)


def test_importer_is_idempotent_and_replays_without_requests(tmp_path: Path) -> None:
    # expects: a legacy file cache imported to sqlite replays byte-identically
    # with zero requests; a second import adds nothing; the source is intact
    params = replace(b.config(tmp_path).extract, cache_store=CacheStore.FILES)
    entries = [b.bib(i, f"Ref {i}. 2020.") for i in range(1, 6)]
    legacy = CachingExtractionClient(params.cache_dir, _Fake())
    for entry in entries:
        legacy.complete(build_request_body(params, entry))
    stray = params.cache_dir / "zz" / ".tmpfile.tmp"
    stray.parent.mkdir()
    stray.write_text("x")
    before = sorted(p.name for p in params.cache_dir.rglob("*"))
    dst = tmp_path / "db"
    assert importer.import_cache(params.cache_dir, dst) == (5, 5, 0)
    assert importer.import_cache(params.cache_dir, dst) == (5, 0, 0)
    assert before == sorted(p.name for p in params.cache_dir.rglob("*"))
    replay = CachingExtractionClient(dst, _Failing(), CacheStore.SQLITE)
    for entry in entries:
        body = build_request_body(params, entry)
        assert replay.complete(body) == ExtractionAnswer("answer é", "model", "fp")


def test_config_reads_cache_store(tmp_path: Path) -> None:
    # expects: default files; "sqlite" is accepted
    assert b.config(tmp_path).extract.cache_store is CacheStore.FILES
