"""Prep and Export on a small slice of the real unarXive open subset.

The fixture ``fixtures/unarxive_real/mixed/sample.jsonl`` holds four whole
papers, copied unchanged from the unarXive 2022 open subset: one with 17
bibliography entries, one with 12 and two with none. Unlike the hand-built
chunks of ``test_integration_prep_export.py``, these lines have the full
field set of the real corpus (``body_text``, ``metadata``, ``ids`` and more).
"""

import dataclasses
import json
from pathlib import Path
from typing import Any

from citematch.core.contracts import EntryId, LinkRow, UnarxiveIds, make_entry_id
from citematch.integration import export, prep

SAMPLE = Path(__file__).parent / "fixtures" / "unarxive_real" / "mixed" / "sample.jsonl"
PAPER_IDS = ["physics/0005017", "nlin/0510069", "cond-mat/0611200", "math/0309068"]
ENTRY_COUNTS = [17, 0, 12, 0]


def _read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def _rows(
    papers: list[dict[str, Any]], ids_of: dict[EntryId, UnarxiveIds]
) -> list[LinkRow]:
    """One link row per entry, with the ids of ``ids_of`` or all-empty ids."""
    return [
        LinkRow(
            make_entry_id(paper["paper_id"], key),
            ids_of.get(make_entry_id(paper["paper_id"], key), UnarxiveIds()),
        )
        for paper in papers
        for key in paper["bib_entries"]
    ]


def test_prepare_chunk_reads_real_papers_in_file_order() -> None:
    # expects: the fixture has the four papers in the stated order, and Prep gives one
    # entry per bib entry, grouped by paper in file order and in bib-key order, with the
    # raw text of the file
    papers = _read(SAMPLE)
    assert [p["paper_id"] for p in papers] == PAPER_IDS
    assert [len(p["bib_entries"]) for p in papers] == ENTRY_COUNTS
    entries = list(prep.prepare_chunk(SAMPLE))
    expected = [
        (make_entry_id(p["paper_id"], key), entry["bib_entry_raw"])
        for p in papers
        for key, entry in p["bib_entries"].items()
    ]
    assert [(e.entry_id, e.raw) for e in entries] == expected
    assert all(e.raw for e in entries)


def test_write_chunk_with_the_original_ids_reproduces_the_file_bytes(
    tmp_path: Path,
) -> None:
    # expects: link rows that carry exactly the ids already in the real file give an
    # output that is byte-identical to the input, so Export changes nothing but ids
    papers = _read(SAMPLE)
    ids_of = {
        make_entry_id(p["paper_id"], key): UnarxiveIds(**entry["ids"])
        for p in papers
        for key, entry in p["bib_entries"].items()
    }
    assert any(ids.open_alex_id for ids in ids_of.values())
    out = tmp_path / "out" / "mixed" / "sample.jsonl"
    export.write_chunk(SAMPLE, _rows(papers, ids_of), out)
    assert out.read_bytes() == SAMPLE.read_bytes()


def test_write_chunk_fills_only_the_ids_of_the_real_papers(tmp_path: Path) -> None:
    # expects: same papers in the same order; new ids on the linked entry, all-empty ids
    # on every other entry; every other field of every paper and entry equals the input
    papers = _read(SAMPLE)
    first_key = next(iter(papers[0]["bib_entries"]))
    linked = make_entry_id(PAPER_IDS[0], first_key)
    new_ids = UnarxiveIds(open_alex_id="https://openalex.org/W1", doi="10.1/x")
    out = tmp_path / "sample.jsonl"
    export.write_chunk(SAMPLE, _rows(papers, {linked: new_ids}), out)
    written = _read(out)
    assert [p["paper_id"] for p in written] == PAPER_IDS
    for before, after in zip(papers, written, strict=True):
        assert list(after) == list(before)
        assert list(after.get("bib_entries", {})) == list(before["bib_entries"])
        for key, entry in before["bib_entries"].items():
            ids = (
                new_ids
                if make_entry_id(before["paper_id"], key) == linked
                else UnarxiveIds()
            )
            assert after["bib_entries"][key]["ids"] == dataclasses.asdict(ids)
            assert {
                k: v for k, v in after["bib_entries"][key].items() if k != "ids"
            } == {k: v for k, v in entry.items() if k != "ids"}
        assert {k: v for k, v in after.items() if k != "bib_entries"} == {
            k: v for k, v in before.items() if k != "bib_entries"
        }
