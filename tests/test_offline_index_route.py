"""The full-scale index route, run on tiny raw OpenAlex data.

The route is: FetchOpenAlex (the network is a fake opener that serves
``tests/fixtures/tools/openalex``) projects the raw parts into OpenAlex chunks;
HashCorpus and ``write_index_docs`` process them in two worker processes; the
BuildIndex stage writes the documents, runs the Rust builder and stamps the
index; ``load_index`` opens it and answers lookups. The raw records hold one
case of every projection rule.
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

import pytest
from citematch.core.constants import OPENALEX_WORKS_MANIFEST_URL
from citematch.core.contracts import CorpusHash, OpenAlexId
from citematch.storage.index_cache import write_index_docs
from citematch.storage.index_store import (
    find_by_work_id,
    get_index_fields,
    load_index,
    search_title_tokens,
    tokenise,
)
from citematch.storage.openalex import hash_openalex, read_corpus_hash, read_openalex
from citematch.storage.records import work_to_dict
from golden import (
    BUILDER_MANIFEST,
    RUST_BINARY,
    assert_golden,
    load_script,
    run_main,
)

RAW = Path(__file__).parent / "fixtures" / "tools" / "openalex"
EXPECTED = RAW / "expected_works.jsonl"
HTTPS_HOST = "https://openalex.s3.amazonaws.com/"
PARTS = ("part_0000", "part_0001", "part_0002")
CHUNKS = [
    "2026-09-01_part_0000.jsonl.gz",
    "2026-09-02_part_0001.jsonl.gz",
    "2026-09-02_part_0002.jsonl.gz",
]


def _served() -> dict[str, bytes]:
    """The manifest and the gzipped raw parts, by URL."""
    manifest = (RAW / "manifest.json").read_bytes()
    served = {OPENALEX_WORKS_MANIFEST_URL: manifest}
    files = json.loads(manifest)["files"]
    for entry, name in zip(files, PARTS, strict=True):
        url = entry["url"].replace("s3://openalex/", HTTPS_HOST)
        served[url] = gzip.compress((RAW / f"{name}.jsonl").read_bytes())
    return served


def _opener(url: str) -> io.BufferedReader:
    """Serve the fixture; a URL it does not hold is a network error."""
    return io.BufferedReader(io.BytesIO(_served()[url]))


@pytest.fixture(scope="module")
def chunks(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The OpenAlex chunks that FetchOpenAlex writes for articles."""
    out = tmp_path_factory.mktemp("openalex")
    fetch = load_script("stages", "FetchOpenAlex")
    code = fetch.main(
        ["--out-dir", str(out), "--type", "article", "--workers", "1"],
        opener=_opener,
    )
    assert code == 0
    return out


def test_fetch_projects_the_raw_records_into_named_chunks(chunks: Path) -> None:
    # expects: one chunk per part, named by its updated date; the works that the
    # projection rules keep, as committed; and a few rules named outright
    assert sorted(p.name for p in chunks.glob("*.jsonl.gz")) == CHUNKS
    manifest = json.loads((chunks / "manifest_2026-09-23.json").read_text())
    assert manifest["citematch_workers"] == 1
    works = {str(w.work_id): w for w in read_openalex(chunks)}
    assert_golden(EXPECTED, [work_to_dict(w) for w in read_openalex(chunks)])
    # the book is filtered; deleted, id-less and non-work records are skipped
    assert not {"W105", "W108", "W111"} & set(works)
    assert works["W102"].arxiv_id == "1602.03837"
    assert works["W103"].arxiv_id == "hep-th/9901001"
    assert works["W104"].arxiv_id == "1706.03762"
    assert works["W104"].venue == "Proceedings of NeurIPS"
    assert works["W106"].title == "Shown Instead of Title"
    assert works["W107"].authors is None
    assert works["W109"].venue is None
    assert works["W110"].year is None


def test_two_workers_give_the_serial_hash_and_documents(
    chunks: Path, tmp_path: Path
) -> None:
    # expects: HashCorpus with two workers writes the hash of the serial reading,
    # and write_index_docs with two workers writes the index fields of every work
    hash_file = tmp_path / "corpus_hash.txt"
    argv = ["--openalex", chunks, "--out", hash_file, "--workers", 2]
    assert run_main("stages", "HashCorpus", argv) == 0
    assert read_corpus_hash(hash_file) == hash_openalex(chunks)
    docs = tmp_path / "docs"
    write_index_docs(chunks, docs, 2)
    assert sorted(p.name for p in docs.glob("*.jsonl.gz")) == CHUNKS
    expected = [
        {"work_id": w.work_id, "fields": get_index_fields(w)}
        for w in read_openalex(chunks)
    ]
    actual = []
    for name in CHUNKS:
        with gzip.open(docs / name, "rt", encoding="utf-8") as stream:
            actual += [json.loads(line) for line in stream]
    assert actual == expected
    assert (docs / "schema.json").is_file()


@pytest.mark.rust
@pytest.mark.skipif(not RUST_BINARY.is_file(), reason="index-builder not built")
def test_build_index_stage_gives_a_stamped_index_that_answers_lookups(
    chunks: Path, tmp_path: Path
) -> None:
    # expects: the BuildIndex stage builds the index of the chunk directory with
    # the Rust builder and two processes, stamps it with the corpus hash, and
    # the loaded index looks works up by id and finds them by title words
    hash_file = tmp_path / "corpus_hash.txt"
    hash_argv = ["--openalex", chunks, "--out", hash_file]
    assert run_main("stages", "HashCorpus", hash_argv) == 0
    index = tmp_path / "index"
    build = [
        "--openalex", chunks,
        "--corpus-hash-file", hash_file,
        "--out-dir", index,
        "--builder", RUST_BINARY,
        "--builder-manifest", BUILDER_MANIFEST,
        "--cache-dir=",
        "--threads", 2,
    ]  # fmt: skip
    assert run_main("stages", "BuildIndex", build) == 0
    loaded = load_index(index, CorpusHash(read_corpus_hash(hash_file)))
    found = find_by_work_id(loaded, OpenAlexId("W113"))
    assert found is not None
    assert found.title == "Protein Folding Kinetics in Living Cells"
    hits = search_title_tokens(loaded, tokenise("lattice quantum chromodynamics"), 5)
    assert [str(h.work.work_id) for h in hits][:1] == ["W101"]
