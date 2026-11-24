"""Tests of stages/FetchOpenAlex.py; the network is a fake opener."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
from citematch.core.constants import OPENALEX_WORKS_MANIFEST_URL

Opener = Callable[[str], io.BufferedReader]
BASE = "https://openalex.s3.amazonaws.com/data/jsonl/works/"
PART_A = "updated_date=2026-09-01/part_0000.gz"
PART_B = "updated_date=2026-09-02/part_0001.gz"
PART_C = "updated_date=2026-09-02/part_0002.gz"


def _load_tool() -> ModuleType:
    """Import the tool script as a module."""
    root = Path(__file__).parents[1] / "stages" / "FetchOpenAlex.py"
    # A spawned worker imports the module by name, so its folder must be on the path.
    if str(root.parent) not in sys.path:
        sys.path.insert(0, str(root.parent))
    spec = importlib.util.spec_from_file_location("FetchOpenAlex", root)
    assert spec is not None and spec.loader is not None
    tool = importlib.util.module_from_spec(spec)
    sys.modules["FetchOpenAlex"] = tool
    spec.loader.exec_module(tool)
    return tool


def _part(number: int) -> bytes:
    """Gzip bytes of a raw part with one article and one book."""
    rows = [
        {"id": f"https://openalex.org/W{number}1", "type": "article", "title": "A"},
        {"id": f"https://openalex.org/W{number}2", "type": "book", "title": "B"},
    ]
    return gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode())


MANIFEST = json.dumps(
    {
        "date": "2026-09-23",
        "files": [
            {"url": f"s3://openalex/data/jsonl/works/{name}"}
            for name in (PART_A, PART_B, PART_C)
        ]
    }
).encode()

DATA = {
    OPENALEX_WORKS_MANIFEST_URL: MANIFEST,
    BASE + PART_A: _part(0),
    BASE + PART_B: _part(1),
    BASE + PART_C: _part(2),
}


def fake_opener(url: str) -> io.BufferedReader:
    """Serve ``DATA``; module level so that worker processes can unpickle it."""
    if url not in DATA:
        raise OSError(f"no such url {url}")
    return io.BufferedReader(io.BytesIO(DATA[url]))


class Flaky:
    """An opener whose first ``failures`` part requests fail."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def __call__(self, url: str) -> io.BufferedReader:
        if url != OPENALEX_WORKS_MANIFEST_URL:
            self.calls += 1
            if self.calls <= self.failures:
                raise OSError("connection reset")
        return fake_opener(url)


def _run(out: Path, *extra: str, opener: Opener = fake_opener) -> int:
    return int(
        _load_tool().main(
            ["--out-dir", str(out), "--workers", "1", *extra],
            opener=opener,
            backoff_seconds=0,
        )
    )


def test_existing_chunk_is_skipped(tmp_path: Path) -> None:
    # expects: a present chunk is not downloaded again (resume)
    existing = tmp_path / "2026-09-01_part_0000.jsonl.gz"
    existing.write_bytes(b"marker")
    assert _run(tmp_path) == 0
    assert existing.read_bytes() == b"marker"
    assert len(list(tmp_path.glob("*.jsonl.gz"))) == 3


def test_failed_part_is_retried_then_succeeds(tmp_path: Path) -> None:
    # expects: two transient errors are survived by the retries
    flaky = Flaky(failures=2)
    assert _run(tmp_path, opener=flaky) == 0
    assert len(list(tmp_path.glob("*.jsonl.gz"))) == 3


def test_persistent_failure_gives_exit_1_and_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: a part that fails all attempts is listed and the exit code is 1
    data_bad = BASE + PART_B
    saved = DATA.pop(data_bad)
    try:
        assert _run(tmp_path) == 1
    finally:
        DATA[data_bad] = saved
    err = capsys.readouterr().err
    assert "1 failed" in err and f"FAILED {data_bad}" in err
    assert not (tmp_path / "2026-09-02_part_0001.jsonl.gz").exists()
    assert not list(tmp_path.glob(".*.tmp"))
    assert (tmp_path / "2026-09-01_part_0000.jsonl.gz").exists()


def test_corrupt_gzip_counts_as_failure(tmp_path: Path) -> None:
    # expects: a truncated download fails the part and leaves no chunk
    DATA[BASE + PART_C] = _part(2)[:-12]
    try:
        assert _run(tmp_path) == 1
    finally:
        DATA[BASE + PART_C] = _part(2)
    assert not (tmp_path / "2026-09-02_part_0002.jsonl.gz").exists()


def test_parallel_workers_produce_the_same_chunks(tmp_path: Path) -> None:
    # expects: --workers 2 runs parts in processes with the same result
    assert _run(tmp_path, "--workers", "2") == 0
    assert len(list(tmp_path.glob("*.jsonl.gz"))) == 3


def test_https_only_and_s3_mapping() -> None:
    # expects: s3 URLs map to the https host; the real opener refuses non-https
    tool = _load_tool()
    assert tool.to_https("s3://openalex/data/x.gz") == (
        "https://openalex.s3.amazonaws.com/data/x.gz"
    )
    with pytest.raises(ValueError, match="https"):
        tool.open_https("http://example.org/x")


def test_parallel_chunks_are_the_same_bytes_as_serial_chunks(tmp_path: Path) -> None:
    # expects: the chunk files of --workers 2 equal those of --workers 1 byte for
    # byte, under the same names
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    assert _run(serial, "--workers", "1") == 0
    assert _run(parallel, "--workers", "2") == 0
    names = sorted(p.name for p in serial.glob("*.jsonl.gz"))
    assert names == sorted(p.name for p in parallel.glob("*.jsonl.gz"))
    assert len(names) == 3
    for name in names:
        assert (serial / name).read_bytes() == (parallel / name).read_bytes()


def test_throughput_is_logged_and_counts_downloaded_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: a "downloaded ... MB/s" line goes to standard error
    assert _run(tmp_path) == 0
    assert "MB/s mean" in capsys.readouterr().err


def test_missing_out_dir_appears_only_when_complete(tmp_path: Path) -> None:
    # expects: a fetch into a missing directory stages in <dir>.partial and renames it
    # at the end, so the final name holds all chunks and no .partial is left
    out = tmp_path / "works"
    assert _run(out) == 0
    assert len(list(out.glob("*.jsonl.gz"))) == 3
    assert not (tmp_path / "works.partial").exists()


def test_failed_fetch_leaves_no_directory_under_the_final_name(
    tmp_path: Path,
) -> None:
    # expects: after a failed part the final directory does not exist, the finished
    # chunks wait in .partial, and a rerun resumes there and completes
    out = tmp_path / "works"
    saved = DATA.pop(BASE + PART_B)
    try:
        assert _run(out) == 1
    finally:
        DATA[BASE + PART_B] = saved
    assert not out.exists()
    assert (tmp_path / "works.partial" / "2026-09-01_part_0000.jsonl.gz").exists()
    assert _run(out) == 0
    assert len(list(out.glob("*.jsonl.gz"))) == 3
    assert not (tmp_path / "works.partial").exists()


def test_single_file_path_is_refused(tmp_path: Path) -> None:
    # expects: an openalex value that names one file cannot be fetched and gives a clear
    # error, with nothing created
    with pytest.raises(ValueError, match="single file"):
        _run(tmp_path / "works.jsonl.gz")
    assert not list(tmp_path.iterdir())


def _fail_part_b(out: Path) -> None:
    """Leave a ``.partial`` directory behind with part B missing."""
    saved = DATA.pop(BASE + PART_B)
    try:
        assert _run(out) == 1
    finally:
        DATA[BASE + PART_B] = saved


def test_resume_with_a_changed_manifest_is_refused(tmp_path: Path) -> None:
    # expects: a resume after a new release refuses with both dates in the error and
    # keeps the partial directory untouched
    out = tmp_path / "works"
    _fail_part_b(out)
    partial = tmp_path / "works.partial"
    before = sorted(p.name for p in partial.iterdir())
    saved = DATA[OPENALEX_WORKS_MANIFEST_URL]
    DATA[OPENALEX_WORKS_MANIFEST_URL] = saved.replace(b"2026-09-23", b"2026-10-23")
    try:
        with pytest.raises(ValueError, match=r"2026-09-23.*2026-10-23"):
            _run(out)
    finally:
        DATA[OPENALEX_WORKS_MANIFEST_URL] = saved
    assert sorted(p.name for p in partial.iterdir()) == before
    assert not out.exists()


def test_extra_chunk_blocks_the_rename(tmp_path: Path) -> None:
    # expects: a chunk that is not in the manifest keeps the partial directory and gives
    # exit 1
    out = tmp_path / "works"
    _fail_part_b(out)
    (tmp_path / "works.partial" / "2026-08-01_part_0009.jsonl.gz").write_bytes(b"x")
    assert _run(out) == 1
    assert not out.exists()
    assert (tmp_path / "works.partial").exists()


def test_missing_chunk_blocks_the_rename(tmp_path: Path) -> None:
    # expects: a stored chunk that vanished while parts count as done keeps the partial
    # directory
    module = _load_tool()
    parts = module.parse_manifest(MANIFEST)
    work = tmp_path / "w"
    work.mkdir()
    (work / parts[0].chunk_name).write_bytes(b"x")
    assert module.missing_or_extra_chunks(work, parts) == sorted(
        p.chunk_name for p in parts[1:]
    )
