"""Tests for the exact bibliographic lookup: index lookup, retrieval, decision.

Covers ``find_by_biblio`` (``storage/index_store.py``) and
``retrieve_biblio_candidates``, ``decide_biblio_entry`` and the batch steps in
the ``biblio`` variant (``linking/retrieve.py``).
"""

from dataclasses import replace
from pathlib import Path

import builders as b
import pytest
from citematch.core.config import PipelineConfig
from citematch.core.contracts import (
    BibEntry,
    DecisionStatus,
    ErrorInfo,
    ErrorKind,
    Extraction,
    ExtractStatus,
    OpenAlexId,
    RetrievalMode,
    RetrievalStatus,
    TantivyIndex,
    Work,
)
from citematch.linking.retrieve import (
    decide_batch,
    retrieve_batch,
    retrieve_biblio_candidates,
    retrieve_candidates,
)
from citematch.storage.index_store import find_by_biblio
from linking_helpers import make_index, work_ids

RAW = "A. Creutz, Phys. Rev. A 54, 1862 (1996)."


def _article(
    n: int,
    title: str = "Lattice gauge theory",
    authors: tuple[str, ...] | None = ("Creutz, M.",),
    volume: str | None = "54",
    first_page: str | None = "1862",
    year: int | None = 1996,
) -> Work:
    return Work(
        OpenAlexId(f"W{n}"),
        title=title,
        authors=authors,
        year=year,
        volume=volume,
        first_page=first_page,
    )


def _index(tmp_path: Path) -> TantivyIndex:
    """W1 is the target; the others each differ in exactly one respect."""
    return make_index(
        tmp_path,
        [
            _article(1),
            _article(2, authors=("Weber, W.",)),
            _article(3, volume="55"),
            _article(4, first_page="1863"),
            _article(5, year=1999),
            _article(6, year=None),
            _article(7, volume="0054", first_page="01862", year=1997),
            _article(8, authors=("Creutz, M.",), volume=None),
        ],
    )


def _cite(
    authors: tuple[str, ...] | None = ("Creutz",),
    venue: str | None = "Phys. Rev. A",
    year: int | None = 1996,
    title: str | None = None,
    status: ExtractStatus = ExtractStatus.NO_RESULT,
) -> Extraction:
    return Extraction(
        b.entry_id(1),
        status=status,
        title=title,
        authors=authors,
        venue=venue,
        year=year,
    )


def _entry(raw: str = RAW) -> BibEntry:
    return b.bib(1, raw)


def _config(tmp_path: Path) -> PipelineConfig:
    return replace(b.config(tmp_path), retrieval=RetrievalMode.BIBLIO)


def test_find_by_biblio_matches_volume_page_and_year_within_one(
    tmp_path: Path,
) -> None:
    # expects: both numbers must match in normalised form and the year may differ by
    # one; other volumes, pages and years are not found
    found = find_by_biblio(_index(tmp_path), "54", "1862", 1996)
    assert [work.work_id for work in found] == ["W1", "W2", "W7"]


def test_find_by_biblio_without_a_year_ignores_the_year(tmp_path: Path) -> None:
    # expects: with no year given, works of any year or without a year are found
    found = find_by_biblio(_index(tmp_path), "54", "1862", None)
    assert [work.work_id for work in found] == ["W1", "W2", "W5", "W6", "W7"]


def test_find_by_biblio_gives_nothing_for_an_empty_value(tmp_path: Path) -> None:
    # expects: an empty volume or page finds nothing
    index = _index(tmp_path)
    assert find_by_biblio(index, "", "1862", None) == ()
    assert find_by_biblio(index, "54", "", None) == ()


def test_retrieval_keeps_only_the_works_of_the_first_author(tmp_path: Path) -> None:
    # expects: of the works with the volume and page, only those whose first author has
    # the cited surname remain
    found = retrieve_biblio_candidates(_index(tmp_path), _entry(), _cite())
    assert found is not None
    assert work_ids(found) == ["W1", "W7"]


@pytest.mark.parametrize(
    ("raw", "extraction"),
    [
        ("A. Creutz, Some Journal (1996).", _cite()),
        (RAW, _cite(authors=None)),
        (RAW, _cite(authors=("",))),
        ("A. Creutz, Nothing here.", _cite(venue=None)),
    ],
    ids=["no-volume-or-page", "no-authors", "blank-author", "no-venue-no-location"],
)
def test_retrieval_cannot_look_up_without_location_or_author(
    tmp_path: Path, raw: str, extraction: Extraction
) -> None:
    # expects: a reference without a readable volume and page, or without a first
    # author, is not looked up at all
    assert retrieve_biblio_candidates(_index(tmp_path), _entry(raw), extraction) is None


def test_retrieval_cannot_look_up_a_reference_with_two_locations(
    tmp_path: Path,
) -> None:
    # expects: a reference string that holds two distinct locations is not looked up, so
    # it is NO_MATCH
    raw = RAW + " B. Roe, Phys. Rev. B 412, 313 (2001)."
    assert retrieve_biblio_candidates(_index(tmp_path), _entry(raw), _cite()) is None


def test_retrieval_looks_up_a_location_that_is_repeated(tmp_path: Path) -> None:
    # expects: the same location named twice is one location, so the lookup still runs
    raw = RAW + " See also Phys. Rev. A 54, 1862."
    found = retrieve_biblio_candidates(_index(tmp_path), _entry(raw), _cite())
    assert found is not None
    assert work_ids(found) == ["W1", "W7"]


def test_retrieval_looks_up_without_a_known_venue(tmp_path: Path) -> None:
    # expects: an abbreviated venue in the text is enough to read the location when the
    # extraction gave no venue
    found = retrieve_biblio_candidates(_index(tmp_path), _entry(), _cite(venue=None))
    assert found is not None
    assert work_ids(found) == ["W1", "W7"]


def test_retrieval_looks_up_when_the_venue_ends_in_the_volume(
    tmp_path: Path,
) -> None:
    # expects: a venue that itself ends in the volume still gives the volume and page of
    # the text
    raw = "P. Kuchment, Analysis on Graphs, Proc. Symp. Pure. Math. 77, 291 (2008)"
    index = make_index(
        tmp_path,
        [
            _article(
                1, authors=("Kuchment, P.",), volume="77", first_page="291", year=2008
            )
        ],
    )
    extraction = _cite(
        authors=("Kuchment",), venue="Proc. Symp. Pure. Math. 77", year=2008
    )
    found = retrieve_biblio_candidates(index, _entry(raw), extraction)
    assert found is not None
    assert work_ids(found) == ["W1"]


def test_retrieve_candidates_refuses_the_biblio_mode(tmp_path: Path) -> None:
    # expects: the title-based entry point raises ValueError for the biblio variant
    with pytest.raises(ValueError, match="biblio"):
        retrieve_candidates(_index(tmp_path), _cite(title="T"), 5, RetrievalMode.BIBLIO)


def test_batch_skips_what_cannot_be_looked_up_and_decides_the_rest(
    tmp_path: Path,
) -> None:
    # expects: an entry with one passing work is linked, an error extraction and an
    # unreadable reference are skipped and NO_MATCH
    config = _config(tmp_path)
    index = _index(tmp_path)
    entries = [b.bib(1, RAW), b.bib(2, "A. Creutz, Nothing here."), b.bib(3, RAW)]
    extractions = [
        Extraction(
            b.entry_id(1),
            ExtractStatus.NO_RESULT,
            authors=("Weber",),
            venue="Phys. Rev. A",
            year=1996,
        ),
        Extraction(b.entry_id(2), ExtractStatus.NO_RESULT, authors=("Creutz",)),
        Extraction(
            b.entry_id(3),
            ExtractStatus.ERROR,
            error=ErrorInfo(ErrorKind.PERMANENT, "PermanentItemError", "x"),
        ),
    ]
    retrievals = retrieve_batch(config, entries, extractions, [], index)
    assert [r.status for r in retrievals] == [
        RetrievalStatus.OK,
        RetrievalStatus.SKIPPED,
        RetrievalStatus.SKIPPED,
    ]
    decisions = decide_batch(config, entries, extractions, [], retrievals)
    assert [d.status for d in decisions] == [
        DecisionStatus.OK,
        DecisionStatus.NO_MATCH,
        DecisionStatus.ERROR,
    ]
    assert decisions[0].work_id is not None
    assert decisions[0].work_id.value == "W2"


def _decide(
    tmp_path: Path, index: TantivyIndex, extraction: Extraction
) -> DecisionStatus:
    config = _config(tmp_path)
    entries = [_entry()]
    retrievals = retrieve_batch(config, entries, [extraction], [], index)
    return decide_batch(config, entries, [extraction], [], retrievals)[0].status


def test_decision_links_a_single_work_and_declines_otherwise(tmp_path: Path) -> None:
    # expects: exactly one passing work is linked, two or no passing works make the
    # entry NO_MATCH
    index = _index(tmp_path)
    assert _decide(tmp_path, index, _cite(year=1999)) == DecisionStatus.OK
    assert _decide(tmp_path, index, _cite(year=1996)) == DecisionStatus.NO_MATCH
    assert (
        _decide(tmp_path, index, _cite(authors=("Nobody",))) == DecisionStatus.NO_MATCH
    )


def test_decision_ignores_the_extracted_title(tmp_path: Path) -> None:
    # expects: the single passing work is linked whatever the extracted title is,
    # dissimilar, similar or missing
    index = _index(tmp_path)
    one = _cite(year=1999)
    for title in ("Quantum cats", "Lattice gauge theory", None):
        assert _decide(tmp_path, index, replace(one, title=title)) == (
            DecisionStatus.OK
        )


def test_retrieval_treats_an_umlaut_and_its_spelled_out_form_alike(
    tmp_path: Path,
) -> None:
    # expects: a cited Mueller finds a work by Müller and a cited Müller finds a work by
    # Mueller, both with the same volume and page
    index = make_index(
        tmp_path,
        [
            _article(1, authors=("Müller, H.",)),
            _article(2, authors=("Mueller, H.",), first_page="1900"),
        ],
    )
    first = retrieve_biblio_candidates(index, _entry(), _cite(authors=("Mueller",)))
    assert first is not None
    assert work_ids(first) == ["W1"]
    raw = "H. Müller, Phys. Rev. A 54, 1900 (1996)."
    second = retrieve_biblio_candidates(index, _entry(raw), _cite(authors=("Müller",)))
    assert second is not None
    assert work_ids(second) == ["W2"]


# Pairs of one cited first author and one work first author that name the same
# surname in different orders and formats: (id, cited, work).
SAME_SURNAME = [
    ("comma-vs-initials-first", "Creutz, M.", "M. Creutz"),
    ("initials-first-vs-full", "M. Creutz", "Michael A. Creutz"),
    ("comma-vs-full", "Creutz, M.", "Michael Creutz"),
    ("surname-first-no-comma", "Creutz M.", "Michael Creutz"),
    ("surname-first-initials-block", "Creutz MA", "Michael A. Creutz"),
    ("et-al", "M. Creutz et al.", "Michael Creutz"),
    ("et-al-dotted", "Creutz et. al.", "M. Creutz"),
    ("suffix", "M. Creutz Jr.", "Michael Creutz"),
    ("suffix-before-comma", "Creutz Jr., M.", "M. Creutz"),
    ("suffix-after-comma", "Creutz, M., III", "Michael Creutz"),
    ("all-capitals", "M. CREUTZ", "Michael Creutz"),
]

# Pairs whose surnames differ, even if they look alike: (id, cited, work).
OTHER_SURNAME = [
    ("prefix", "Xu, M.", "Ming Xue"),
    ("longer", "Smith, J.", "John Smithson"),
    ("forename-only-shared", "John Smith", "John Doe"),
    ("short-surname-is-not-initials", "Ming Li", "Li Zhou"),
    ("all-capitals-surname-after-given-name", "Wei LIU", "Zhang Wei"),
    ("all-capitals-surname-after-initial", "J. LIU", "John Jones"),
]


def _match_index(tmp_path: Path, work_author: str) -> TantivyIndex:
    """Return an index with one work at the volume and page of ``RAW``."""
    return make_index(tmp_path, [_article(1, authors=(work_author,))])


@pytest.mark.parametrize(
    ("cited", "work"), [v[1:] for v in SAME_SURNAME], ids=[v[0] for v in SAME_SURNAME]
)
def test_retrieval_matches_the_surname_in_any_order_and_format(
    tmp_path: Path, cited: str, work: str
) -> None:
    # expects: the work is kept when its first author has the cited surname, whatever
    # the name order and format
    index = _match_index(tmp_path, work)
    found = retrieve_biblio_candidates(index, _entry(), _cite(authors=(cited,)))
    assert found is not None
    assert work_ids(found) == ["W1"]


@pytest.mark.parametrize(
    ("cited", "work"),
    [v[1:] for v in OTHER_SURNAME],
    ids=[v[0] for v in OTHER_SURNAME],
)
def test_retrieval_does_not_match_a_different_surname(
    tmp_path: Path, cited: str, work: str
) -> None:
    # expects: the work is dropped when its first author has another surname, even a
    # similar one
    index = _match_index(tmp_path, work)
    found = retrieve_biblio_candidates(index, _entry(), _cite(authors=(cited,)))
    assert found == ()
