"""Contract tests for ``storage/openalex.py``.

The projection of OpenAlex records to ``Work`` is tested in
``test_storage_openalex_project.py``.
"""

import gzip
import hashlib
import json
from pathlib import Path

import pytest
import xxhash
from citematch.core.contracts import CheckError, OpenAlexId, RecordFormatError, Work
from citematch.storage.openalex import hash_openalex, read_openalex
from citematch.storage.records import work_to_dict


def _line(number: int) -> str:
    """Return one valid line of OpenAlex data for the work ``W<number>``."""
    return json.dumps(work_to_dict(Work(OpenAlexId(f"W{number}"), title="t"))) + "\n"


def test_file_hash_is_the_sha256_over_the_xxh3_digest_of_the_stored_bytes(
    tmp_path: Path,
) -> None:
    # expects: a single file hashes to the SHA-256 of an empty name, NUL, the
    # XXH3-128 hex digest of its bytes and a newline; equal bytes give equal hashes
    # under any file name and one changed byte a different one; hashing twice gives
    # the same non-empty string; a .gz file is hashed as stored, so two compression
    # levels of the same content give two hashes
    a, b, c = (tmp_path / f"{name}.jsonl" for name in "abc")
    a.write_bytes(b'{"x": 1}\n{"x": 2}\n')
    b.write_bytes(b'{"x": 1}\n{"x": 2}\n')
    c.write_bytes(b'{"x": 1}\n{"x": 3}\n')
    assert hash_openalex(a) == hash_openalex(b) != hash_openalex(c)
    single = tmp_path / "single.jsonl"
    single.write_bytes(b'{"x": 1}\n')
    inner = xxhash.xxh3_128(b'{"x": 1}\n').hexdigest()
    assert hash_openalex(single) == hashlib.sha256(f"\0{inner}\n".encode()).hexdigest()
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    assert hash_openalex(empty) and hash_openalex(empty) == hash_openalex(empty)
    fast = tmp_path / "fast.jsonl.gz"
    best = tmp_path / "best.jsonl.gz"
    fast.write_bytes(gzip.compress(b'{"x": 1}\n', compresslevel=1))
    best.write_bytes(gzip.compress(b'{"x": 1}\n', compresslevel=9))
    assert hash_openalex(fast) != hash_openalex(best)


def test_directory_hash_depends_on_chunk_names_and_stored_bytes_only(
    tmp_path: Path,
) -> None:
    # expects: other files in the directory do not matter; renaming a chunk,
    # changing its content or moving bytes between chunks gives a different hash;
    # hashing in several processes gives the same hash as one after the other; a
    # directory without any chunk file is a CheckError
    layouts = {
        "base": {"a.jsonl": b"x\n", "b.jsonl": b"y\n"},
        "readme": {"a.jsonl": b"x\n", "b.jsonl": b"y\n", "README": b"ignored"},
        "renamed": {"a.jsonl": b"x\n", "c.jsonl": b"y\n"},
        "changed": {"a.jsonl": b"x\n", "b.jsonl": b"z\n"},
        "shifted": {"a.jsonl": b"x\ny\n", "b.jsonl": b""},
    }
    hashes = {}
    for label, files in layouts.items():
        directory = tmp_path / label
        directory.mkdir()
        for name, data in files.items():
            (directory / name).write_bytes(data)
        hashes[label] = hash_openalex(directory)
    assert hashes["readme"] == hashes["base"]
    assert len(set(hashes.values())) == 4
    for n in range(5):
        (tmp_path / "base" / f"c{n}.jsonl.gz").write_bytes(
            gzip.compress(f"{n}\n".encode())
        )
    base = tmp_path / "base"
    assert hash_openalex(base, workers=3) == hash_openalex(base)
    nothing = tmp_path / "nothing"
    nothing.mkdir()
    (nothing / "notes.txt").write_text("x", encoding="utf-8")
    with pytest.raises(CheckError):
        hash_openalex(nothing)
    with pytest.raises(CheckError):
        list(read_openalex(nothing))


def test_directory_reads_chunks_sorted_and_ignores_other_files(
    tmp_path: Path,
) -> None:
    # expects: a directory yields the works of all *.jsonl and *.jsonl.gz below it,
    # sorted by relative path; other files are ignored
    (tmp_path / "b.jsonl").write_text(_line(2), encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.jsonl.gz").write_bytes(gzip.compress(_line(3).encode()))
    (tmp_path / "a.jsonl").write_text(_line(1), encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not json", encoding="utf-8")
    works = list(read_openalex(tmp_path))
    assert [w.work_id for w in works] == ["W1", "W2", "W3"]


def test_a_bad_line_names_its_file_and_line(tmp_path: Path) -> None:
    # expects: a line that is not JSON, a work id with non-ASCII digits ("W" and
    # two Arabic-Indic digits), and a bad line in a gzip chunk of a directory raise
    # RecordFormatError naming that file and line
    single = tmp_path / "s.jsonl"
    single.write_text("not json at all\n", encoding="utf-8")
    with pytest.raises(RecordFormatError) as caught:
        list(read_openalex(single))
    assert (caught.value.path, caught.value.line) == (single, 1)
    good = work_to_dict(Work(OpenAlexId("W1"), title="t"))
    bad = {**good, "work_id": "W\u0661\u0662"}
    digits = tmp_path / "d.jsonl"
    lines = json.dumps(good) + "\n" + json.dumps(bad) + "\n"
    digits.write_text(lines, encoding="utf-8")
    with pytest.raises(RecordFormatError) as caught:
        list(read_openalex(digits))
    assert (caught.value.path, caught.value.line) == (digits, 2)
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    (chunks / "a.jsonl").write_text(_line(1), encoding="utf-8")
    gz = chunks / "b.jsonl.gz"
    gz.write_bytes(gzip.compress(_line(2).encode() + b"garbage\n"))
    with pytest.raises(RecordFormatError) as caught:
        list(read_openalex(chunks))
    assert (caught.value.path, caught.value.line) == (gz, 2)
