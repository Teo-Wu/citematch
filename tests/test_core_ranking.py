"""Tests for ``core/ranking.py``."""

import builders as b
from citematch.core.contracts import (
    Candidate,
    CandidateSummary,
    LogLevel,
    OpenAlexId,
    Work,
)
from citematch.core.ranking import (
    group_by_score,
    is_published,
    tie_preference,
    trim_candidates,
)


def test_trim_candidates_by_detail_level() -> None:
    # expects: WARNING keeps nothing, INFO only an id+score summary, DEBUG the full
    # candidates (one candidate; uncapped, all candidates)
    cands = (Candidate(b.work(7), 2.5),)
    assert trim_candidates(cands, LogLevel.WARNING) == ((), ())
    assert trim_candidates(cands, LogLevel.INFO) == (
        (),
        (CandidateSummary(b.work(7).work_id, 2.5),),
    )
    assert trim_candidates(cands, LogLevel.DEBUG) == (cands, ())


def _group_ids(items: list[Candidate]) -> list[list[str]]:
    """Return the work ids of the groups that ``group_by_score`` builds."""
    groups = group_by_score(
        items, lambda c: c.score or 0.0, lambda c: c
    )
    return [[c.work.work_id for c in group] for group in groups]


def test_group_by_score_chains_ties_with_the_predecessor() -> None:
    # expects: 1.0, 1.0 - 0.6e-5 and 1.0 - 1.2e-5 form one group (each tied with its
    # predecessor) although the first and last differ by more than the tolerance; 0.5 is
    # a second group
    scores = [1.0, 1.0 - 0.6e-5, 1.0 - 1.2e-5, 0.5]
    items = [
        Candidate(b.work(n, "t"), s)
        for n, s in zip((1, 2, 3, 4), scores, strict=True)
    ]
    assert _group_ids(items) == [["W1", "W2", "W3"], ["W4"]]


def test_group_by_score_orders_a_group_numerically_and_ignores_input_order() -> None:
    # expects: tied items come out as W45 before W123 whatever the input order; the
    # better score is the first group
    items = [
        Candidate(b.work(123, "t"), 2.0),
        Candidate(b.work(45, "t"), 2.0),
        Candidate(b.work(9, "t"), 3.0),
    ]
    expected = [["W9"], ["W45", "W123"]]
    assert _group_ids(items) == expected
    assert _group_ids(items[::-1]) == expected


def test_is_published_rules() -> None:
    # expects: published = a DOI that is not 10.48550/ and a venue without "arxiv" (any
    # case); no DOI, arXiv DOI (any case, URL form) or arXiv venue is a preprint; a
    # missing venue is fine
    def pub(doi: str | None, venue: str | None) -> bool:
        return is_published(Work(OpenAlexId("W1"), doi=doi, venue=venue))

    assert pub("10.1000/x", "Nature")
    assert pub("10.1000/x", None)
    assert not pub(None, "Nature")
    assert not pub("", "Nature")
    assert not pub("10.48550/arXiv.2001.1", "Nature")
    assert not pub("https://doi.org/10.48550/arxiv.1", None)
    assert not pub("10.1000/x", "arXiv (Cornell University)")
    assert not pub("10.1000/x", "ARXIV")


def test_tie_preference_orders_published_citations_id() -> None:
    # expects: sorting by tie_preference puts published first, then more citations, then
    # the numerically smaller id; None citations count as 0
    def w(n: int, doi: str | None, cited: int | None) -> Work:
        return Work(OpenAlexId(f"W{n}"), doi=doi, cited_by_count=cited)

    works = [
        w(1, None, 999),
        w(123, "10.1/a", 5),
        w(45, "10.1/b", 5),
        w(7, "10.1/c", None),
        w(2, None, 999),
    ]
    ordered = sorted(works, key=tie_preference)
    assert [x.work_id for x in ordered] == ["W45", "W123", "W7", "W1", "W2"]
