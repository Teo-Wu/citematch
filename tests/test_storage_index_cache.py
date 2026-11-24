"""Tests of the content-addressed index cache (storage.index_cache)."""

from __future__ import annotations

import gzip
import importlib.metadata
import json
import sys
from pathlib import Path

import pytest
from citematch.core.constants import BUILDER_VERSION, INDEX_HEAP_BYTES_PER_THREAD
from citematch.core.contracts import CheckError, CorpusHash
from citematch.storage import index_cache
from citematch.storage.index_cache import (
    IndexOutcome,
    make_cache_key,
    provide_index,
    read_builder_version,
    run_index_builder,
    write_index_docs,
)
from citematch.storage.index_store import (
    build_index,
    find_by_work_id,
    get_text_fingerprint,
    load_index,
    search_title_tokens,
    tokenise,
)
from citematch.storage.records import work_to_dict
from metadata_helpers import meta_work

ROOT = Path(__file__).parents[1]
MANIFEST = ROOT / "tools" / "index-builder" / "Cargo.toml"
RUST_BINARY = ROOT / "tools" / "index-builder" / "target" / "release" / "index-builder"
HASH = CorpusHash("ab" * 32)
OTHER_HASH = CorpusHash("cd" * 32)
VERSION = "tantivy-0.26.2+builder-1"
WORKS = [
    meta_work(1, "Lattice quantum chromodynamics"),
    meta_work(2, "Gravity waves", authors=("Weber",), venue="Annalen", year=1960),
]


class Builder:
    """A fake builder that counts its calls; it builds with the Python code."""

    def __init__(self, corpus_hash: CorpusHash = HASH) -> None:
        self.calls = 0
        self.corpus_hash = corpus_hash

    def __call__(self, index_dir: Path) -> None:
        self.calls += 1
        build_index(WORKS, self.corpus_hash, index_dir)


def _write_manifest(path: Path, tantivy: str) -> Path:
    path.write_text(
        f'[package]\nname = "x"\n\n[dependencies]\ntantivy = "{tantivy}"\n',
        encoding="utf-8",
    )
    return path


def _entry(cache: Path, version: str = VERSION) -> Path:
    return cache / make_cache_key(HASH, version)


def test_cache_key_and_builder_version_name_every_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: the key is deterministic and changes with corpus hash, schema tag and
    # builder version; the builder version holds the tantivy version of Cargo.toml
    # and BUILDER_VERSION; a manifest without a tantivy dependency, or none at all,
    # is a CheckError; Cargo.toml pins tantivy exactly to the tantivy-py of the venv
    key = make_cache_key(HASH, VERSION)
    assert key == make_cache_key(HASH, VERSION)
    assert len(key) == 64
    assert make_cache_key(OTHER_HASH, VERSION) != key
    assert make_cache_key(HASH, "tantivy-0.27.0+builder-1") != key
    monkeypatch.setattr(index_cache, "SCHEMA_TAG", "v99: other layout")
    assert make_cache_key(HASH, VERSION) != key
    monkeypatch.undo()
    monkeypatch.setattr(index_cache, "get_text_fingerprint", lambda: "other text")
    assert make_cache_key(HASH, VERSION) != key
    monkeypatch.undo()
    assert read_builder_version(MANIFEST).startswith("tantivy-0.26.2+builder-")
    manifest = _write_manifest(tmp_path / "Cargo.toml", "=0.30.1")
    assert read_builder_version(manifest) == f"tantivy-0.30.1+builder-{BUILDER_VERSION}"
    other = _write_manifest(tmp_path / "Other.toml", "0.31")
    assert read_builder_version(other) != read_builder_version(manifest)
    bare = tmp_path / "Bare.toml"
    bare.write_text('[dependencies]\nserde = "1"\n', encoding="utf-8")
    with pytest.raises(CheckError):
        read_builder_version(bare)
    with pytest.raises(CheckError):
        read_builder_version(tmp_path / "missing.toml")
    installed = importlib.metadata.version("tantivy")
    assert 'tantivy = "=' + installed + '"' in MANIFEST.read_text(encoding="utf-8")


def test_provide_index_links_hits_and_builds_misses(tmp_path: Path) -> None:
    # expects: an existing valid entry gives a symlink at out_dir and no build call;
    # a miss builds once, stores a stamped entry, links out_dir, leaves no temp and
    # the next call is a hit; the stamp is written by provide_index, not by the
    # builder (as with the Rust one); a new builder version builds a second entry
    # next to the first; without a cache dir the index is built directly into
    # out_dir, no symlink
    cache = tmp_path / "cache"
    build_index(WORKS, HASH, _entry(cache))
    builder = Builder()
    out_dir = tmp_path / "results" / "index"
    assert provide_index(HASH, VERSION, out_dir, cache, builder) is IndexOutcome.HIT
    assert builder.calls == 0
    assert out_dir.is_symlink() and out_dir.resolve() == _entry(cache).resolve()
    assert find_by_work_id(load_index(out_dir, HASH), WORKS[0].work_id) is not None

    cache = tmp_path / "cache2"
    out_dir = tmp_path / "results" / "index2"
    outcome = provide_index(HASH, VERSION, out_dir, cache, builder)
    assert outcome is IndexOutcome.BUILT_CACHED and builder.calls == 1
    assert [p.name for p in cache.iterdir()] == [_entry(cache).name]
    assert out_dir.is_symlink() and out_dir.resolve() == _entry(cache).resolve()
    loaded = load_index(out_dir, HASH)
    hits = search_title_tokens(loaded, tokenise("lattice quantum"), 5)
    assert [str(h.work.work_id) for h in hits][:1] == ["W1"]
    out_dir.unlink()
    assert provide_index(HASH, VERSION, out_dir, cache, builder) is IndexOutcome.HIT
    assert builder.calls == 1
    other = "tantivy-0.27.0+builder-1"
    provide_index(HASH, other, tmp_path / "other", cache, builder)
    assert builder.calls == 2 and len(list(cache.iterdir())) == 2

    def build_unstamped(index_dir: Path) -> None:
        build_index(WORKS, OTHER_HASH, index_dir)
        (index_dir / "corpus_hash.txt").unlink()

    stamped = tmp_path / "stamped"
    provide_index(HASH, VERSION, stamped, tmp_path / "cache3", build_unstamped)
    assert load_index(stamped, HASH) is not None

    direct = Builder()
    plain = tmp_path / "index"
    outcome = provide_index(HASH, VERSION, plain, None, direct)
    assert outcome is IndexOutcome.BUILT_DIRECT and direct.calls == 1
    assert plain.is_dir() and not plain.is_symlink()
    assert load_index(plain, HASH) is not None


@pytest.mark.parametrize("damage", ["empty", "garbage", "unstamped", "other_hash"])
def test_damaged_entry_is_removed_and_rebuilt(tmp_path: Path, damage: str) -> None:
    # expects: a corrupt or unstamped cache entry is reported, removed and
    # rebuilt (policy: rebuild)
    cache = tmp_path / "cache"
    entry = _entry(cache)
    if damage == "empty":
        entry.mkdir(parents=True)
    elif damage == "garbage":
        entry.mkdir(parents=True)
        (entry / "meta.json").write_text("{", encoding="utf-8")
        (entry / "corpus_hash.txt").write_text("not json", encoding="utf-8")
    else:
        build_index(WORKS, OTHER_HASH if damage == "other_hash" else HASH, entry)
        if damage == "unstamped":
            (entry / "corpus_hash.txt").unlink()
    builder = Builder()
    out_dir = tmp_path / "index"
    outcome = provide_index(HASH, VERSION, out_dir, cache, builder)
    assert outcome is IndexOutcome.BUILT_CACHED and builder.calls == 1
    assert load_index(out_dir, HASH) is not None
    assert [p.name for p in cache.iterdir()] == [entry.name]


def test_provide_index_failures_leave_nothing_behind(tmp_path: Path) -> None:
    # expects: a failing build leaves no entry and no temporary directory; an old
    # symlink at out_dir is replaced; an existing real directory is a CheckError
    cache = tmp_path / "cache"

    def fail(index_dir: Path) -> None:
        index_dir.mkdir()
        raise CheckError("builder exploded")

    with pytest.raises(CheckError, match="exploded"):
        provide_index(HASH, VERSION, tmp_path / "failed", cache, fail)
    assert list(cache.iterdir()) == []
    assert not (tmp_path / "failed").exists()
    out_dir = tmp_path / "index"
    out_dir.symlink_to(tmp_path / "gone", target_is_directory=True)
    provide_index(HASH, VERSION, out_dir, cache, Builder())
    assert out_dir.resolve() == _entry(cache).resolve()
    other = tmp_path / "real"
    other.mkdir()
    with pytest.raises(CheckError, match="already exists"):
        provide_index(HASH, VERSION, other, cache, Builder())


def _write_openalex_dir(path: Path) -> Path:
    path.mkdir()
    lines = "".join(json.dumps(work_to_dict(w)) + "\n" for w in WORKS)
    (path / "a.jsonl").write_text(lines, encoding="utf-8")
    with gzip.open(path / "b.jsonl.gz", "wt", encoding="utf-8") as stream:
        stream.write(lines)
    return path


def test_write_index_docs_writes_resumable_gzip_chunks(tmp_path: Path) -> None:
    # expects: schema.json plus one level-1 .jsonl.gz (XFL byte 4) of
    # {work_id, fields} lines per OpenAlex chunk; a finished chunk is kept as is, a
    # missing one is written and a temp file of a killed run is removed; a spawn
    # pool writes the same chunks as the sequential path
    docs = tmp_path / "docs"
    openalex = _write_openalex_dir(tmp_path / "openalex")
    write_index_docs(openalex, docs)
    assert sorted(p.name for p in docs.iterdir()) == [
        "a.jsonl.gz",
        "b.jsonl.gz",
        "schema.json",
    ]
    with gzip.open(docs / "a.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assert [r["work_id"] for r in rows] == ["W1", "W2"]
    assert "fields" in rows[0]
    assert (docs / "a.jsonl.gz").read_bytes()[8] == 4
    kept = (docs / "a.jsonl.gz").read_bytes()
    (docs / "b.jsonl.gz").unlink()
    stale = docs / ".b.jsonl.gz.0123abcd.tmp"
    stale.write_bytes(b"half a chunk")
    write_index_docs(openalex, docs)
    assert (docs / "a.jsonl.gz").read_bytes() == kept
    assert (docs / "b.jsonl.gz").exists()
    assert not stale.exists()
    write_index_docs(openalex, tmp_path / "two", 2)
    for name in ("a.jsonl.gz", "b.jsonl.gz"):
        one = gzip.decompress((docs / name).read_bytes())
        assert one == gzip.decompress((tmp_path / "two" / name).read_bytes())
    schema = "schema.json"
    assert (docs / schema).read_bytes() == (tmp_path / "two" / schema).read_bytes()


def test_write_index_docs_reports_bad_line_with_position(tmp_path: Path) -> None:
    # expects: an invalid line of the OpenAlex data is a CheckError naming file and line
    openalex = tmp_path / "s.jsonl"
    openalex.write_text('{"title": "no id"}\n', encoding="utf-8")
    with pytest.raises(CheckError, match=r"s\.jsonl.*RecordFormatError.*s\.jsonl:1"):
        write_index_docs(openalex, tmp_path / "docs")


def _fake_builder(tmp_path: Path, body: str) -> Path:
    """An executable Python script that stands in for the Rust index builder."""
    fake = tmp_path / "fake-builder"
    fake.write_text(f"#!{sys.executable}\nimport json, sys\n{body}", encoding="utf-8")
    fake.chmod(0o755)
    return fake


def test_run_index_builder_reports_failures_and_passes_arguments_and_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: a failing builder gives a CheckError with its exit code and stderr,
    # a missing one too; the progress lines of a successful builder appear on our
    # stderr; it gets --docs, --out-dir, --threads and a heap of
    # INDEX_HEAP_BYTES_PER_THREAD per thread
    failing = _fake_builder(tmp_path, "print('boom', file=sys.stderr)\nsys.exit(3)\n")
    with pytest.raises(CheckError, match=r"exit 3.*boom"):
        run_index_builder(failing, tmp_path, tmp_path / "out", 1)
    with pytest.raises(CheckError, match="cannot run"):
        run_index_builder(tmp_path / "none", tmp_path, tmp_path / "out", 1)
    log = tmp_path / "argv.json"
    fake = _fake_builder(
        tmp_path,
        "print('pass 1: 2 read', file=sys.stderr)\n"
        f"open({str(log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n",
    )
    run_index_builder(fake, tmp_path / "d", tmp_path / "o", 3)
    assert "pass 1: 2 read" in capsys.readouterr().err
    argv = json.loads(log.read_text(encoding="utf-8"))
    assert argv == [
        "--docs",
        str(tmp_path / "d"),
        "--out-dir",
        str(tmp_path / "o"),
        "--threads",
        "3",
        "--heap-bytes",
        str(3 * INDEX_HEAP_BYTES_PER_THREAD),
    ]


@pytest.mark.skipif(not RUST_BINARY.is_file(), reason="index-builder not built")
def test_real_builder_through_the_cache(tmp_path: Path) -> None:
    # expects: docs + Rust binary + stamp give a cached index that load_index accepts
    docs = tmp_path / "docs"
    write_index_docs(_write_openalex_dir(tmp_path / "openalex"), docs)

    def build(index_dir: Path) -> None:
        run_index_builder(RUST_BINARY, docs, index_dir, 1)

    out_dir = tmp_path / "index"
    cache = tmp_path / "cache"
    outcome = provide_index(HASH, VERSION, out_dir, cache, build)
    assert outcome is IndexOutcome.BUILT_CACHED
    hits = search_title_tokens(
        load_index(out_dir, HASH), tokenise("lattice quantum"), 5
    )
    assert [str(h.work.work_id) for h in hits][:1] == ["W1"]


def test_text_fingerprint_is_pinned() -> None:
    # expects: the fingerprint of the text preparation equals the value of the
    # schema v7 layout, which the production index is built with; a failure means
    # the preparation changed, so the cached indexes no longer match its output
    assert get_text_fingerprint() == (
        "9f7b3955c0eeb8d621f4b2d55ed4dd1ecb5ff52d922b4b73cf2b50329f99a569"
    )
