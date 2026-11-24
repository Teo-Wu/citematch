"""Smoke tests of the conversion tools in ``tools/provenance``.

The tools were used to bring the corpus and the version classes of the first
development runs into the current formats and are kept for reproducibility.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from citematch.core.contracts import KeyScheme, WorkKey
from citematch.storage.jsonl import read_version_classes
from citematch.storage.openalex import read_openalex
from golden import run_main

DIRECTORY = "tools/provenance"


def _write_gz(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def test_corpus_conversion_maps_fields_and_keeps_order(tmp_path: Path) -> None:
    # expects: prefix stripped, empty title null, pubmed id from the raw subset
    # without its URL, order kept
    subset = tmp_path / "subset.jsonl.gz"
    _write_gz(
        subset,
        [
            {"key": "openalex:W2", "title": "", "authors": ["A"], "venue": None,
             "year": 2010, "doi": "10.1/x", "arxiv_id": None, "cited_by_count": 3},
            {"key": "openalex:W1", "title": "T", "authors": None, "venue": "V",
             "year": None, "doi": None, "arxiv_id": "quant-ph/0304203",
             "cited_by_count": 0},
        ],
    )  # fmt: skip
    raw = tmp_path / "raw"
    _write_gz(
        raw / "updated_date=2026-01-01" / "part_0000.gz",
        [{"id": "https://openalex.org/W1",
          "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/123"}}],
    )  # fmt: skip
    out = tmp_path / "works.jsonl"
    argv = ["--subset", subset, "--out", out, "--raw-openalex-dir", raw]
    assert run_main(DIRECTORY, "ConvertLegacyCorpus", argv) == 0
    works = list(read_openalex(out))
    assert [w.work_id for w in works] == ["W2", "W1"]
    assert works[0].title is None and works[0].authors == ("A",)
    assert works[1].pubmed_id == "123" and works[1].arxiv_id == "quant-ph/0304203"


def test_version_class_conversion_drops_provenance_and_verdicts(
    tmp_path: Path,
) -> None:
    # expects: keys become openalex work keys; provenance and verdicts are gone
    legacy = tmp_path / "legacy.jsonl"
    row = {
        "gold": "openalex:W1",
        "members": [
            {"key": "openalex:W1", "provenance": "adjudicated"},
            {"key": "openalex:W2", "provenance": "adjudicated"},
        ],
        "verdicts": [{"candidate": "openalex:W2", "verdict": "same_work"}],
    }
    legacy.write_text(json.dumps(row) + "\n", encoding="utf-8")
    out = tmp_path / "classes.jsonl"
    argv = ["--legacy", legacy, "--out", out]
    assert run_main(DIRECTORY, "ConvertLegacyVersionClasses", argv) == 0
    (version_class,) = read_version_classes(out)
    assert version_class.gold == WorkKey(KeyScheme.OPENALEX, "W1")
    assert [m.value for m in version_class.members] == ["W1", "W2"]
