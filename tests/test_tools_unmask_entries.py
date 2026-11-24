"""Tests of ``tools/dataset/UnmaskEntries.py``, loaded by path."""

import json
from pathlib import Path

import pytest
from golden import load_script

tool = load_script("tools", "dataset/UnmaskEntries")

IDS = {"open_alex_id": "", "doi": "", "arxiv_id": ""}


def entry(raw: str) -> dict[str, object]:
    """Return an input entry with the given text."""
    return {
        "bib_entry_raw": raw,
        "contained_arXiv_ids": [],
        "contained_links": [],
        "ids": IDS,
    }


def write_lines(path: Path, rows: list[dict[str, object]]) -> None:
    """Write JSONL rows, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def make_set(tmp_path: Path) -> tuple[Path, Path]:
    """Write a two-chunk input and its gold file; return (in dir, gold file)."""
    in_dir = tmp_path / "in"
    write_lines(
        in_dir / "2005" / "s.jsonl",
        [{"paper_id": "p1", "bib_entries": {"k1": entry("A. B, T. (2004)")}}],
    )
    write_lines(
        in_dir / "2012" / "s.jsonl",
        [{"paper_id": "p2", "bib_entries": {"k2": entry("C. D, U. 2012")}}],
    )
    gold = tmp_path / "gold.jsonl"
    write_lines(
        gold,
        [
            {"paper_id": "p1", "bib_key": "k1", "bib_entry_raw": "A. B, T. arXiv:1"},
            {"paper_id": "p2", "bib_key": "k2", "bib_entry_raw": "C. D, U. doi:10/x"},
        ],
    )
    return in_dir, gold


def test_unmask_replaces_text_only(tmp_path: Path) -> None:
    """Only the text changes; paths and order are kept."""
    in_dir, gold = make_set(tmp_path)
    out = tmp_path / "out"
    assert tool.unmask_tree(in_dir, gold, out) == (2, 2)
    paper = json.loads((out / "2005" / "s.jsonl").read_text())
    assert paper["bib_entries"]["k1"] == entry("A. B, T. arXiv:1")
    assert json.loads((out / "2012" / "s.jsonl").read_text())["paper_id"] == "p2"


def test_gold_entry_missing_from_input_stops(tmp_path: Path) -> None:
    """A gold entry that the input lacks is an error."""
    in_dir, gold = make_set(tmp_path)
    with gold.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps({"paper_id": "p3", "bib_key": "k3", "bib_entry_raw": "x"}) + "\n"
        )
    with pytest.raises(SystemExit, match="not in the input"):
        tool.unmask_tree(in_dir, gold, tmp_path / "out")


def test_input_entry_without_gold_stops(tmp_path: Path) -> None:
    """An input entry that is not gold cannot be unmasked."""
    in_dir, gold = make_set(tmp_path)
    write_lines(
        in_dir / "2018" / "s.jsonl",
        [{"paper_id": "p9", "bib_entries": {"k9": entry("z")}}],
    )
    with pytest.raises(SystemExit, match="not in the gold file"):
        tool.unmask_tree(in_dir, gold, tmp_path / "out")


def test_unmask_paper_returns_new_text() -> None:
    """The paper comes back with the new text and the key marked as used."""
    paper: dict[str, object] = {"paper_id": "p1", "bib_entries": {"k1": entry("a")}}
    used: set[tuple[str, str]] = set()
    new = tool.unmask_paper(paper, {("p1", "k1"): "b"}, used)
    assert new["bib_entries"]["k1"]["bib_entry_raw"] == "b"
    assert used == {("p1", "k1")}


def test_duplicate_gold_entry_stops(tmp_path: Path) -> None:
    """A gold entry twice in the gold file is an error."""
    row = {"paper_id": "p1", "bib_key": "k1", "bib_entry_raw": "x"}
    gold = tmp_path / "g.jsonl"
    write_lines(gold, [row, row])
    with pytest.raises(SystemExit, match="twice"):
        tool.read_gold_texts(gold)
