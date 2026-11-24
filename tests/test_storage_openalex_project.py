"""Tests of the OpenAlex-to-``Work`` projection in ``storage/openalex.py``.

The rules of the projection (arXiv id from DOI or URL, title fallback, author and
venue choice, skipped records) are pinned by one table: the raw records of
``tests/fixtures/openalex/raw.jsonl`` and the works they must give.
"""

import gzip
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from citematch.core.contracts import RecordFormatError, Work
from citematch.storage.openalex import (
    OpenAlexCounts,
    iter_stream_records,
    iter_works,
    project_openalex_work,
    read_openalex,
)
from citematch.storage.records import Fields, work_from_fields

FIXTURE = Path(__file__).parent / "fixtures" / "openalex"


def _project(
    paths: list[Path],
    work_types: frozenset[str] | None = None,
    counts: OpenAlexCounts | None = None,
) -> Iterator[Work]:
    """Stream the raw records of the part files through ``iter_works``."""

    def records() -> Iterator[dict[str, object]]:
        for path in paths:
            with path.open("rb") as binary:
                yield from iter_stream_records(binary, str(path))

    return iter_works(records(), work_types, counts or OpenAlexCounts())


def _write_gz(path: Path, records: list[dict[str, object]]) -> Path:
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record) + "\n")
    return path


def test_raw_records_project_to_the_expected_works() -> None:
    # expects: the sixteen works come out as in expected_works.jsonl, in input
    # order and field by field; a record without id, with an empty id, with an
    # author id or flagged deleted is skipped and counted
    counts = OpenAlexCounts()
    works = list(_project([FIXTURE / "raw.jsonl"], counts=counts))
    assert works == list(read_openalex(FIXTURE / "expected_works.jsonl"))
    assert (counts.read, counts.skipped_no_id, counts.filtered, counts.projected) == (
        20,
        4,
        0,
        16,
    )


def test_iter_reads_gz_in_path_order_and_plain_text(tmp_path: Path) -> None:
    # expects: works from all files come in path order, gzip and plain text are
    # told apart without a flag, blank lines are skipped, the counts add up
    first = _write_gz(tmp_path / "a.gz", [{"id": "https://openalex.org/W42"}, {"t": 1}])
    plain = tmp_path / "b.jsonl"
    plain.write_text('{"id": "https://openalex.org/W43"}\n\n', encoding="utf-8")
    counts = OpenAlexCounts()
    works = list(_project([first, plain], counts=counts))
    assert [w.work_id for w in works] == ["W42", "W43"]
    assert (counts.read, counts.skipped_no_id, counts.filtered, counts.projected) == (
        3,
        1,
        0,
        2,
    )


def test_iter_filters_by_type(tmp_path: Path) -> None:
    # expects: only the matching type passes; the rest, a record without a
    # type included, is counted as filtered
    records: list[dict[str, object]] = [
        {"id": f"https://openalex.org/W{n}", "type": kind}
        for n, kind in [(1, "article"), (2, "book"), (3, "article"), (4, None)]
    ]
    path = _write_gz(tmp_path / "a.gz", records)
    counts = OpenAlexCounts()
    works = list(_project([path], work_types=frozenset({"article"}), counts=counts))
    assert [w.work_id for w in works] == ["W1", "W3"]
    assert counts.filtered == 2 and counts.projected == 2


def test_iter_bad_line_names_file_and_line(tmp_path: Path) -> None:
    # expects: a line that is not JSON, and a line that is JSON but not an object,
    # each raise RecordFormatError with the path and the line number
    path = tmp_path / "w.jsonl"
    for bad in ("not json", "[1, 2]"):
        good = '{"id": "https://openalex.org/W1"}\n'
        path.write_text(good + bad + "\n", encoding="utf-8")
        with pytest.raises(RecordFormatError) as caught:
            list(_project([path]))
        assert (caught.value.path, caught.value.line) == (path, 2)


def test_biblio_and_issn_l_are_projected_from_the_venue_source() -> None:
    # expects: volume and pages come from biblio; issn_l from the source that
    # gives the venue (a repository primary source is skipped for it as well)
    record: dict[str, object] = {
        "id": "https://openalex.org/W7",
        "biblio": {"volume": "54", "first_page": "1862", "last_page": "1868"},
        "primary_location": {"source": {"type": "repository", "issn_l": "0000-0001"}},
        "locations": [
            {"source": {"type": "journal", "display_name": "J", "issn_l": "2469-9926"}}
        ],
    }
    work = project_openalex_work(record)
    assert work is not None
    assert (work.volume, work.first_page, work.last_page) == ("54", "1862", "1868")
    assert (work.venue, work.issn_l) == ("J", "2469-9926")
    bare = project_openalex_work({"id": "https://openalex.org/W8"})
    assert bare is not None and bare.volume is None and bare.issn_l is None


def test_a_stored_work_without_biblio_fields_still_loads() -> None:
    # expects: a record in the format before the fields existed loads with None
    old = {"work_id": "W1", "title": "T", "authors": None, "venue": None,
           "year": None, "doi": None, "arxiv_id": None, "pubmed_id": None,
           "pmc_id": None, "cited_by_count": None}
    work = work_from_fields(Fields(old))
    assert work.volume is None and work.first_page is None
