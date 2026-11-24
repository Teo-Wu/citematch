"""Contract tests for ``linking/retrieve.py``.

Relied on: the query is built from the distinct tokens of the folded title,
ties are exact-equal scores of identical records ordered by numeric work id,
works with the cited title are always candidates, and the two retrieval
variants (title search, exact title) share these rules. Matching of
the candidates is tested in ``test_linking_decide.py``.
"""

import logging
from dataclasses import replace
from pathlib import Path
from typing import Any

import builders as b
import pytest
from citematch.core.constants import EXACT_TITLE_SCORE
from citematch.core.contracts import (
    CheckError,
    ErrorInfo,
    ErrorKind,
    Extraction,
    ExtractStatus,
    OpenAlexId,
    ResolvedWork,
    RetrievalMode,
    RetrievalStatus,
    TantivyIndex,
    Work,
    openalex_id_order,
)
from citematch.linking.retrieve import (
    MAX_TIE_EXPANSION,
    retrieve_batch,
    retrieve_candidates,
)
from linking_helpers import make_index, titled_work, work_ids

QUERY = "quantum chromodynamics lattice"
TITLE = "The study of quantum y"
GARBLED = "Kwantum kromodynamix lattis"
RANKED = "Lattice quantum chromodynamics"


def _index(tmp_path: Path) -> TantivyIndex:
    """W1 matches the query fully, W2 and W3 are identical twins matching partly."""
    return make_index(
        tmp_path,
        [
            titled_work(1, "Quantum chromodynamics on the lattice"),
            titled_work(2, "Quantum"),
            titled_work(3, "Quantum"),
            titled_work(4, "Gravity waves"),
        ],
    )


def _study_index(tmp_path: Path) -> TantivyIndex:
    """W50 and W9 have the cited title; short works with "y" outrank them in BM25."""
    works = [titled_work(n, "y") for n in range(1, 4)]
    works += [titled_work(100 + n, "the study of quantum") for n in range(20)]
    works += [
        titled_work(50, "The Study of Quantum: Y!"),
        titled_work(9, "the study of quantum y"),
    ]
    return make_index(tmp_path, works)


# --------------------------------------------------------------- title search


def test_returns_best_first_and_keeps_every_work_tied_at_the_cut(
    tmp_path: Path,
) -> None:
    # expects: the full title match comes first, scores never increase and
    # unrelated works are absent; top_k=2 cuts between two equal-score works, so
    # both tied works are returned (3 candidates, not 2); a title sharing no word
    # with any work, or no word at all, gives an empty tuple, not an error
    index = _index(tmp_path)
    found = retrieve_candidates(index, b.extraction(1, QUERY), top_k=4)
    assert work_ids(found)[0] == "W1"
    scores = [c.score for c in found if c.score is not None]
    assert scores == sorted(scores, reverse=True)
    assert "W4" not in work_ids(found)
    tied = retrieve_candidates(index, b.extraction(1, QUERY), top_k=2)
    assert work_ids(tied)[0] == "W1"
    assert set(work_ids(tied)) == {"W1", "W2", "W3"}
    assert tied[1].score == tied[2].score
    assert retrieve_candidates(index, b.extraction(1, "zzzz yyyy"), top_k=3) == ()
    assert retrieve_candidates(index, b.extraction(1, "???"), top_k=3) == ()


def test_larger_top_k_never_loses_candidates(tmp_path: Path) -> None:
    # expects: property: raising top_k only adds candidates (result sets grow
    # monotonically) and at least min(top_k, matches) are returned
    index = _index(tmp_path)
    previous: set[str] = set()
    for top_k in range(1, 6):
        found = set(work_ids(retrieve_candidates(index, b.extraction(1, QUERY), top_k)))
        assert previous <= found
        assert len(found) >= min(top_k, 3)
        previous = found


@pytest.mark.parametrize(
    ("title", "top_k"),
    [(RANKED, 0), (None, 3), ("", 3), ("  \t ", 3)],
)
def test_retrieve_candidates_rejects_bad_input(
    tmp_path: Path, title: str | None, top_k: int
) -> None:
    # expects: top_k below 1 and a missing, empty or blank title each raise
    # ValueError
    with pytest.raises(ValueError):
        retrieve_candidates(
            _index(tmp_path), b.extraction(1, title), top_k, RetrievalMode.TITLE_BM25
        )


def test_batch_gives_one_record_per_entry_with_skips(tmp_path: Path) -> None:
    # expects: one record per entry in entries order: resolved -> SKIPPED,
    # no/blank title -> SKIPPED, failed extraction -> SKIPPED, usable title -> OK
    # with candidates; top_k flows from the config (1 gives only the best work)
    config = replace(b.config(tmp_path), top_k=1)
    entries = [b.bib(i) for i in range(1, 6)]
    resolved = [ResolvedWork(b.entry_id(1), b.work(1))]
    failed = Extraction(
        b.entry_id(5),
        status=ExtractStatus.ERROR,
        error=ErrorInfo(ErrorKind.PERMANENT, "PermanentItemError", "x"),
    )
    extractions = [
        b.extraction(2, None),
        b.extraction(3, "   "),
        b.extraction(4, QUERY),
        failed,
    ]
    records = retrieve_batch(config, entries, extractions, resolved, _index(tmp_path))
    assert [r.entry_id for r in records] == [e.entry_id for e in entries]
    assert [r.status for r in records] == [
        *[RetrievalStatus.SKIPPED] * 3,
        RetrievalStatus.OK,
        RetrievalStatus.SKIPPED,
    ]
    skipped = [r for r in records if r.status is RetrievalStatus.SKIPPED]
    assert all(r.candidates == () for r in skipped)
    assert work_ids(records[3].candidates) == ["W1"]


def test_batch_rejects_duplicate_and_missing_citation_rows(tmp_path: Path) -> None:
    # expects: an unresolved entry with no extraction row raises CheckError for the
    # chunk (resolved entries need none); two extractions with the same entry id
    # raise CheckError even if no entry needs the duplicate
    config = b.config(tmp_path)
    index = _index(tmp_path)
    resolved = [ResolvedWork(b.entry_id(1), b.work(1))]
    records = retrieve_batch(config, [b.bib(1)], [], resolved, index)
    assert [r.status for r in records] == [RetrievalStatus.SKIPPED]
    with pytest.raises(CheckError):
        retrieve_batch(config, [b.bib(1), b.bib(2)], [], resolved, index)
    extractions = [b.extraction(1, "A title"), b.extraction(1, "Another title")]
    with pytest.raises(CheckError):
        retrieve_batch(config, [b.bib(1)], extractions, [], index)


def test_only_the_title_is_searched(tmp_path: Path) -> None:
    # expects: a query word that occurs only in an author or the venue (in no
    # title) gives no hit; the same word in a title does
    only_meta = Work(
        OpenAlexId("W1"), title="Alpha", authors=("Zebra Quokka",), venue="Narwhal"
    )
    index = make_index(tmp_path, [only_meta, titled_work(2, "Zebra stripes")])
    assert retrieve_candidates(index, b.extraction(1, "narwhal"), top_k=5) == ()
    assert retrieve_candidates(index, b.extraction(1, "quokka"), top_k=5) == ()
    zebra = retrieve_candidates(index, b.extraction(1, "zebra"), top_k=5)
    assert work_ids(zebra) == ["W2"]


@pytest.mark.parametrize("query", ["evolution", "Évolution", "ÉVOLUTION"])
def test_accents_and_case_are_folded(tmp_path: Path, query: str) -> None:
    # expects: an accented title word matches its unaccented spelling in both
    # directions and regardless of case
    for indexed in ("Évolution of stars", "Evolution of stars"):
        works = [titled_work(1, indexed), titled_work(2, "Unrelated")]
        index = make_index(tmp_path / indexed[:2], works)
        assert work_ids(retrieve_candidates(index, b.extraction(1, query), 3)) == ["W1"]


def test_tied_works_are_ordered_by_numeric_work_id(tmp_path: Path) -> None:
    # expects: identical titles tie; for every top_k all are kept at the cut and
    # ordered by the numeric order of the work id (W2 before W10); W45 sorts
    # before W123 and ids that are not W plus digits come last
    works = [titled_work(n, "Quantum lattice") for n in (3, 10, 2)]
    index = make_index(tmp_path, [*works, titled_work(4, "Quantum")])
    for top_k in (1, 2, 3):
        found = retrieve_candidates(index, b.extraction(1, "quantum lattice"), top_k)
        assert work_ids(found) == ["W2", "W3", "W10"]
    ids = [OpenAlexId(i) for i in ("W123", "abc", "W45", "W9x", "W7")]
    assert sorted(ids, key=openalex_id_order) == ["W7", "W45", "W123", "W9x", "abc"]


def test_tie_expansion_is_capped_with_a_warning_only_when_it_truncates(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # expects: 15 tied works with top_k=1 give 10*top_k scored candidates and one
    # logged warning about the cap; 5 tied works fit under the cap and log nothing
    many = [titled_work(n, "Same title") for n in range(1, 16)]
    index = make_index(tmp_path / "a", many)
    with caplog.at_level(logging.WARNING, logger="citematch.linking.retrieve"):
        found = retrieve_candidates(index, b.extraction(1, "same title"), top_k=1)
    assert len(found) == MAX_TIE_EXPANSION * 1
    assert all(c.score is not None for c in found)
    ids = work_ids(found)
    assert ids == sorted(ids, key=lambda i: openalex_id_order(OpenAlexId(i)))
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "cap" in warnings[0].getMessage()
    caplog.clear()
    few = make_index(tmp_path / "b", many[:5])
    with caplog.at_level(logging.WARNING, logger="citematch.linking.retrieve"):
        assert (
            len(retrieve_candidates(few, b.extraction(1, "same title"), top_k=1)) == 5
        )
    assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []


# ----------------------------------------------------------------- title key


def test_a_work_with_the_cited_title_outside_top_k_is_not_added(
    tmp_path: Path,
) -> None:
    # expects: the equal-title works W50 and W9 are not among the top_k=1 hits of
    # the search and are not added afterwards: every candidate has a score
    index = _study_index(tmp_path)
    found = retrieve_candidates(index, b.extraction(1, TITLE), top_k=1)
    assert {"W9", "W50"}.isdisjoint(work_ids(found))
    assert all(c.score is not None for c in found)


def test_a_work_that_is_already_a_candidate_is_not_added_again(
    tmp_path: Path,
) -> None:
    # expects: with a large top_k the equal-title works are ranked hits, keep
    # their score and appear exactly once
    found = retrieve_candidates(
        _study_index(tmp_path), b.extraction(1, TITLE), top_k=100
    )
    ids = work_ids(found)
    assert len(ids) == len(set(ids))
    scores = {str(c.work.work_id): c.score for c in found}
    assert scores["W9"] is not None and scores["W50"] is not None


# --------------------------------------------------------------- exact title


def test_exact_title_returns_only_the_works_with_the_cited_title(
    tmp_path: Path,
) -> None:
    # expects: exactly the two equal-title works (case and punctuation are
    # normalised), in numeric id order, once each, all with EXACT_TITLE_SCORE, and
    # both kept at top_k=1; a title that is not exactly present or normalises to
    # nothing gives no candidates
    index = _study_index(tmp_path)

    def find(title: str, top_k: int = 50) -> tuple[Any, ...]:
        return retrieve_candidates(
            index, b.extraction(1, title), top_k, mode=RetrievalMode.EXACT_TITLE
        )

    found = find(TITLE)
    assert work_ids(found) == ["W9", "W50"]
    assert [c.score for c in found] == [EXACT_TITLE_SCORE] * 2
    assert work_ids(find(TITLE, top_k=1)) == ["W9", "W50"]
    assert find("quantum y") == ()
    assert find("???") == ()


def test_exact_title_batch_gives_the_equal_title_candidates(tmp_path: Path) -> None:
    # expects: with config.retrieval=EXACT_TITLE a usable title gives an OK
    # record with the equal-title works and a skipped entry stays SKIPPED
    config = replace(b.config(tmp_path), top_k=5, retrieval=RetrievalMode.EXACT_TITLE)
    entries = [b.bib(1), b.bib(2)]
    extractions = [b.extraction(1, None), b.extraction(2, TITLE)]
    records = retrieve_batch(config, entries, extractions, [], _study_index(tmp_path))
    assert [r.status for r in records] == [RetrievalStatus.SKIPPED, RetrievalStatus.OK]
    assert work_ids(records[1].candidates) == ["W9", "W50"]
