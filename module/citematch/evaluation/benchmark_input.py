"""The input chunks and gold labels of a local benchmark.

A gold entry is one bibliography entry with its gold OpenAlex id. The
functions here turn gold entries and their masked texts into unarXive-style
paper records, and write those records and the gold labels in the layout that
``integration/prep.py`` and the evaluation read. They are shared by
``tools/openalex-subset/BuildBenchmarkInput.py`` and
``tools/dataset/BuildSilverSet.py``.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import (
    EntryId,
    GoldLabel,
    KeyScheme,
    RecordFormatError,
    WorkKey,
    make_entry_id,
)
from citematch.storage.jsonl import open_atomic_text, write_labels


@dataclasses.dataclass(frozen=True)
class GoldEntry:
    """One gold entry as the benchmark needs it.

    Attributes
    ----------
    paper_id:
        The unarXive ``paper_id`` of the citing paper.
    year:
        The year of the citing paper, which decides the input directory.
    bib_key:
        The key of the entry in the paper's ``bib_entries``.
    openalex_id:
        The gold OpenAlex id in short form.
    """

    paper_id: str
    year: int
    bib_key: str
    openalex_id: str

    @property
    def entry_id(self) -> EntryId:
        """The entry id ``<paper_id>#<bib_key>``."""
        return make_entry_id(self.paper_id, self.bib_key)


def build_papers(
    entries: Sequence[GoldEntry], masked: dict[EntryId, str]
) -> dict[int, list[dict[str, object]]]:
    """Group the gold entries into unarXive-style paper records by year.

    Papers keep the order of their first entry in the gold file. Contained
    identifiers and links are empty and the ``ids`` of every entry carry
    all six keys as empty strings.

    Raises
    ------
    RecordFormatError:
        If any entry has no masked text; all missing entries are listed.
    """
    missing = [str(e.entry_id) for e in entries if e.entry_id not in masked]
    if missing:
        raise RecordFormatError(
            Path("<masked>"), 0, f"{len(missing)} entries lack masked text: {missing}"
        )
    papers: dict[str, dict[str, object]] = {}
    years: dict[str, int] = {}
    for entry in entries:
        if years.setdefault(entry.paper_id, entry.year) != entry.year:
            raise RecordFormatError(
                Path("<gold>"), 0, f"paper {entry.paper_id} has two years"
            )
        paper = papers.setdefault(
            entry.paper_id, {"paper_id": entry.paper_id, "bib_entries": {}}
        )
        bib_entries = paper["bib_entries"]
        assert isinstance(bib_entries, dict)
        bib_entries[entry.bib_key] = {
            "bib_entry_raw": masked[entry.entry_id],
            "contained_arXiv_ids": [],
            "contained_links": [],
            "ids": {
                key: ""
                for key in (
                    "open_alex_id",
                    "sem_open_alex_id",
                    "pubmed_id",
                    "pmc_id",
                    "doi",
                    "arxiv_id",
                )
            },
        }
    by_year: dict[int, list[dict[str, object]]] = {}
    for paper_id, paper in papers.items():
        by_year.setdefault(years[paper_id], []).append(paper)
    return by_year


def write_benchmark(
    out: Path,
    split: str,
    entries: Sequence[GoldEntry],
    by_year: dict[int, list[dict[str, object]]],
) -> None:
    """Write the input chunks and the gold labels below ``out``."""
    for year, papers in sorted(by_year.items()):
        chunk = out / "in" / str(year) / f"{split}.jsonl"
        chunk.parent.mkdir(parents=True, exist_ok=True)
        with open_atomic_text(chunk) as stream:
            for paper in papers:
                stream.write(json.dumps(paper, ensure_ascii=False) + "\n")
    labels = [
        GoldLabel(e.entry_id, WorkKey(KeyScheme.OPENALEX, e.openalex_id))
        for e in entries
    ]
    labels_path = out / "gold" / "labels.jsonl"
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    write_labels(labels_path, labels)
