"""Tests of the by-hand tool ``tools/openalex/ExtendCorpus.py``.

The tool is loaded by path because nothing may import a tool by name. Its run
over an index is tested in ``test_tools_golden.py``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from builders import entry_id, work
from citematch.core.contracts import (
    CorpusHash,
    GoldLabel,
    InvariantError,
    KeyScheme,
    OpenAlexId,
    VersionClass,
    Work,
    WorkKey,
)
from citematch.storage import index_store
from citematch.storage.jsonl import write_labels, write_version_classes
from citematch.storage.records import work_to_dict
from golden import load_script

tool = load_script("tools", "openalex/ExtendCorpus")


def _key(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def test_collect_openalex_ids_keeps_order_and_skips_other_schemes() -> None:
    # expects: distinct OpenAlex ids in first-seen order; DOI keys are skipped
    keys = [_key(2), WorkKey(KeyScheme.DOI, "10.1/x"), _key(1), _key(2)]
    assert tool.collect_openalex_ids(keys) == [OpenAlexId("W2"), OpenAlexId("W1")]


def _extend_args(tmp_path: Path, subset: list[Work], indexed: list[Work]) -> list[str]:
    corpus_hash = "a" * 64
    index_store.build_index(indexed, CorpusHash(corpus_hash), tmp_path / "idx")
    (tmp_path / "hash.txt").write_text(corpus_hash, encoding="utf-8")
    (tmp_path / "subset.jsonl").write_text(
        "".join(json.dumps(work_to_dict(w)) + "\n" for w in subset), encoding="utf-8"
    )
    (tmp_path / "decisions.jsonl").write_text("", encoding="utf-8")
    write_labels(tmp_path / "labels.jsonl", [GoldLabel(entry_id(0), _key(1))])
    write_version_classes(tmp_path / "classes.jsonl", [VersionClass(_key(1), ())])
    return [
        "--corpus", str(tmp_path / "subset.jsonl"),
        "--index-dir", str(tmp_path / "idx"),
        "--corpus-hash-file", str(tmp_path / "hash.txt"),
        "--decisions", str(tmp_path / "decisions.jsonl"),
        "--labels", str(tmp_path / "labels.jsonl"),
        "--classes", str(tmp_path / "classes.jsonl"),
        "--out", str(tmp_path / "out.jsonl"),
    ]  # fmt: skip


def test_a_subset_of_another_release_is_refused_or_taken_from_the_index(
    tmp_path: Path,
) -> None:
    # expects: a subset work whose arXiv id differs from the index record, or that the
    # index lacks, raises InvariantError; with --from-index the output holds the index
    # record and drops the absent work
    old = replace(work(1), arxiv_id="1234.5678")
    new = work(1)
    gone = work(2)
    args = _extend_args(tmp_path, [old, gone], [new])
    with pytest.raises(InvariantError, match="different releases"):
        tool.main(args)
    assert not (tmp_path / "out.jsonl").exists()
    assert tool.main([*args, "--from-index"]) == 0
    written = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in written] == [work_to_dict(new)]


def test_a_subset_of_the_same_release_passes_unchanged(tmp_path: Path) -> None:
    # expects: identical subset and index records give no error and the subset in the
    # output
    args = _extend_args(tmp_path, [work(1)], [work(1)])
    assert tool.main(args) == 0
    written = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in written] == [work_to_dict(work(1))]
