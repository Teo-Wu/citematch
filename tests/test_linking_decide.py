"""Tests for the decision of ``linking/retrieve.py`` (``decide_batch``).

The retrieval step itself is tested in ``test_linking_retrieve.py``.
"""

from pathlib import Path

import builders as b
import pytest
from citematch.core.contracts import (
    Candidate,
    CheckError,
    Decision,
    DecisionStatus,
    ErrorInfo,
    ErrorKind,
    Extraction,
    ExtractStatus,
    KeyScheme,
    LogLevel,
    OpenAlexId,
    ResolvedWork,
    RetrievalResult,
    RetrievalStatus,
    Work,
    WorkKey,
)
from citematch.linking.retrieve import decide_batch


def _cand(n: int, score: float | None, title: str = "A title") -> Candidate:
    return Candidate(Work(OpenAlexId(f"W{n}"), title=title, year=2020), score)


def _key(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def _decide_one(
    tmp_path: Path,
    candidates: tuple[Candidate, ...],
    title: str | None = "A title",
) -> Decision:
    """Decide entry 1 with the given candidates and extracted title."""
    retrieval = RetrievalResult(b.entry_id(1), RetrievalStatus.OK, candidates)
    results = decide_batch(
        b.config(tmp_path),
        [b.bib(1)],
        [b.extraction(1, title)],
        [],
        [retrieval],
    )
    return results[0]


def test_links_the_best_candidate_whatever_its_title(tmp_path: Path) -> None:
    # expects: the best-scored candidate is linked even if its title differs from the
    # extracted one
    candidates = (_cand(1, 9.0, "Something else entirely"), _cand(2, 3.0))
    result = _decide_one(tmp_path, candidates)
    assert result.status is DecisionStatus.OK
    assert result.work_id == _key(1)


def test_links_the_best_candidate_when_the_titles_agree(tmp_path: Path) -> None:
    # expects: the best-scored candidate is linked
    candidates = (_cand(1, 2.0), _cand(2, 9.5), _cand(3, 4.0))
    result = _decide_one(tmp_path, candidates)
    assert result.status is DecisionStatus.OK
    assert result.work_id == _key(2)


def test_tied_top_scores_prefer_the_published_version(tmp_path: Path) -> None:
    # expects: among tied top works the published version wins over a preprint,
    # whatever the order of the candidates
    preprint = Candidate(Work(OpenAlexId("W1"), title="A title", year=2020), 5.0)
    published = Candidate(
        Work(OpenAlexId("W9"), title="A title", year=2020, doi="10.1/x", venue="J"),
        5.0,
    )
    for candidates in ((preprint, published), (published, preprint)):
        result = _decide_one(tmp_path, candidates)
        assert result.work_id == _key(9)


def test_tied_equal_titles_fall_back_to_the_smaller_work_id(tmp_path: Path) -> None:
    # expects: two equally good works that differ only by id give the smaller id
    candidates = (_cand(30, 5.0), _cand(4, 5.0), _cand(12, 5.0))
    assert _decide_one(tmp_path, candidates).work_id == _key(4)


def test_no_match_without_scored_candidates(tmp_path: Path) -> None:
    # expects: candidates without a score give NO_MATCH
    assert _decide_one(tmp_path, (_cand(1, None),)).status is DecisionStatus.NO_MATCH


def test_every_kind_of_entry_gets_one_result_in_entry_order(tmp_path: Path) -> None:
    # expects: resolved -> OK, failed extraction -> ERROR with its error, no title
    # or no result, or no candidates -> NO_MATCH, a linked candidate -> OK;
    # one result per entry in the order of the entries
    info = ErrorInfo(ErrorKind.PERMANENT, "PermanentItemError", "upstream")
    entries = [b.bib(n) for n in range(1, 8)]
    extractions = [
        Extraction(b.entry_id(2), status=ExtractStatus.ERROR, error=info),
        b.extraction(3, None),
        Extraction(b.entry_id(4), status=ExtractStatus.NO_RESULT),
        b.extraction(5),
        b.extraction(6),
        b.extraction(7),
    ]
    resolved = [ResolvedWork(b.entry_id(1), b.work(100))]
    skipped = RetrievalStatus.SKIPPED
    retrievals = [
        RetrievalResult(b.entry_id(1), skipped),
        RetrievalResult(b.entry_id(2), skipped),
        RetrievalResult(b.entry_id(3), skipped),
        RetrievalResult(b.entry_id(4), skipped),
        RetrievalResult(b.entry_id(5), RetrievalStatus.OK),
        RetrievalResult(b.entry_id(6), RetrievalStatus.OK, (_cand(6, 3.0),)),
        RetrievalResult(b.entry_id(7), RetrievalStatus.OK, (_cand(7, 3.0),)),
    ]
    results = decide_batch(
        b.config(tmp_path), entries, extractions, resolved, retrievals
    )
    assert [r.entry_id for r in results] == [b.entry_id(n) for n in range(1, 8)]
    assert [r.status for r in results] == [
        DecisionStatus.OK,
        DecisionStatus.ERROR,
        DecisionStatus.NO_MATCH,
        DecisionStatus.NO_MATCH,
        DecisionStatus.NO_MATCH,
        DecisionStatus.OK,
        DecisionStatus.OK,
    ]
    assert results[0].work_id == _key(100)
    assert results[1].error == info
    assert results[5].work_id == _key(6)


def test_candidate_detail_follows_the_log_level(tmp_path: Path) -> None:
    # expects: DEBUG keeps the candidates, INFO a summary, WARNING nothing; an
    # ERROR result and a resolved entry keep none
    candidates = (_cand(1, 2.0), _cand(2, 1.0))
    retrievals = [
        RetrievalResult(b.entry_id(1), RetrievalStatus.OK, candidates),
        RetrievalResult(b.entry_id(2), RetrievalStatus.SKIPPED),
    ]
    info = ErrorInfo(ErrorKind.PERMANENT, "PermanentItemError", "upstream")
    extractions = [
        b.extraction(1),
        Extraction(b.entry_id(2), status=ExtractStatus.ERROR, error=info),
    ]
    entries = [b.bib(1), b.bib(2)]
    for level in LogLevel:
        config = b.config(tmp_path, log_level=level)
        first, second = decide_batch(config, entries, extractions, [], retrievals)
        assert bool(first.candidates) is (level is LogLevel.DEBUG)
        assert bool(first.candidate_summary) is (level is LogLevel.INFO)
        assert not second.candidates and not second.candidate_summary


@pytest.mark.parametrize("title", [None, "", "   "])
def test_extraction_without_a_usable_title_is_no_match(
    tmp_path: Path, title: str | None
) -> None:
    # expects: an extracted title that is null, empty or blank is NO_MATCH even if
    # candidates exist
    candidates = (_cand(1, 5.0, "Unknown"),)
    result = _decide_one(tmp_path, candidates, title)
    assert result.status is DecisionStatus.NO_MATCH


def test_a_failed_retrieval_is_an_error_result(tmp_path: Path) -> None:
    # expects: a retrieval with status ERROR gives an ERROR result with its error, and
    # no candidate detail
    info = ErrorInfo(ErrorKind.PERMANENT, "PermanentItemError", "index")
    retrieval = RetrievalResult(b.entry_id(1), RetrievalStatus.ERROR, error=info)
    config = b.config(tmp_path)
    result = decide_batch(config, [b.bib(1)], [b.extraction(1)], [], [retrieval])[0]
    assert result.status is DecisionStatus.ERROR
    assert result.error == info and not result.candidates


def test_missing_or_duplicate_rows_fail_with_a_check_error(tmp_path: Path) -> None:
    # expects: an unresolved entry without extraction row or without retrieval row, and
    # a duplicate entry id in any input, raise CheckError naming the entry
    config = b.config(tmp_path)
    retrieval = RetrievalResult(b.entry_id(1), RetrievalStatus.OK)
    bib, extraction = b.bib(1), b.extraction(1)
    with pytest.raises(CheckError, match="no extraction row"):
        decide_batch(config, [bib], [], [], [retrieval])
    with pytest.raises(CheckError, match="no retrieval row"):
        decide_batch(config, [bib], [extraction], [], [])
    with pytest.raises(CheckError, match="duplicate entry id"):
        decide_batch(config, [bib, bib], [extraction], [], [retrieval])
    with pytest.raises(CheckError, match="duplicate entry id"):
        decide_batch(config, [bib], [extraction, extraction], [], [retrieval])
    with pytest.raises(CheckError, match="duplicate entry id"):
        decide_batch(config, [bib], [extraction], [], [retrieval, retrieval])
