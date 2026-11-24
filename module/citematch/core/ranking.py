"""Ranking of retrieved candidates and the candidate detail of results.

The retrieval step picks the cited work among the candidates of an entry
(see ``linking.retrieve``). This module holds what that choice and the
results share: the ordering of candidates by score with tied scores grouped,
the preference among tied works, and the candidate detail that a result keeps.

Among tied candidates the published version beats a preprint, then more
citations, then the smaller numeric work id (see ``tie_preference``). The
order is total, so the choice does not depend on the order of the candidates.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, assert_never

from citematch.core.config import PipelineConfig
from citematch.core.constants import (
    ARXIV_DOI_PREFIX,
    ARXIV_VENUE_WORD,
    DOI_URL_PREFIX,
    TIE_TOLERANCE,
)
from citematch.core.contracts import (
    Candidate,
    CandidateSummary,
    Decision,
    DecisionStatus,
    LogLevel,
    RetrievalResult,
    Work,
    openalex_id_order,
)

if TYPE_CHECKING:
    from _typeshed import SupportsRichComparison


def is_published(work: Work) -> bool:
    """Tell whether the work is a published version and not a preprint.

    A work is published if it has a DOI that is not an arXiv DOI (prefix
    ``10.48550/``, any letter case, with or without a resolver URL) and its
    venue does not contain "arxiv" (any case; a missing venue is not an arXiv
    venue). Every other work is a preprint.
    """
    if not work.doi:
        return False
    doi = DOI_URL_PREFIX.sub("", work.doi.strip()).lower()
    if doi.startswith(ARXIV_DOI_PREFIX):
        return False
    return ARXIV_VENUE_WORD not in (work.venue or "").lower()


def tie_preference(work: Work) -> tuple[bool, int, tuple[int, int, str]]:
    """Return the sort key that puts the preferred tied work first.

    The order: a published work before a preprint (``is_published``), then
    the larger ``cited_by_count`` (``None`` counts as 0), then the smaller
    numeric part of the OpenAlex id (``W45`` before ``W123``). The key
    is total, so the choice does not depend on the order of the candidates.
    """
    return (
        not is_published(work),
        -(work.cited_by_count or 0),
        openalex_id_order(work.work_id),
    )


def id_order(work: Work) -> tuple[int, int, str]:
    """Return the sort key that orders works by numeric OpenAlex id."""
    return openalex_id_order(work.work_id)


def group_by_score[T](
    items: Sequence[T],
    score: Callable[[T], float],
    candidate: Callable[[T], Candidate],
    tie_key: Callable[[Work], SupportsRichComparison] = id_order,
) -> list[list[T]]:
    """Order items by descending score and group runs of tied scores.

    Two scores are tied if their relative gap is at most ``TIE_TOLERANCE``;
    each score is compared with its predecessor in the run. Inside a group
    the items are ordered by ``tie_key`` of their work, by default the numeric
    OpenAlex id, smallest first; ``rank_by_score`` passes
    ``tie_preference``. The key must be total, so the result does not
    depend on the order of ``items``. The first group holds the best items.
    """
    ordered = sorted(items, key=score, reverse=True)
    groups: list[list[T]] = []
    previous = 0.0
    for item in ordered:
        current = score(item)
        if groups and abs(previous - current) <= TIE_TOLERANCE * max(
            abs(previous), abs(current)
        ):
            groups[-1].append(item)
        else:
            groups.append([item])
        previous = current
    for group in groups:
        group.sort(key=lambda item: tie_key(candidate(item).work))
    return groups


def candidate_score(candidate: Candidate) -> float:
    """Return the score of a candidate that is known to have one."""
    assert candidate.score is not None
    return candidate.score


def rank_by_score(candidates: Sequence[Candidate]) -> list[list[Candidate]]:
    """Group the scored candidates by descending score, best group first.

    Candidates without a score are left out, so the result is empty if none
    has one. Tied scores form one group (see ``group_by_score``) and inside a
    group ``tie_preference`` decides, so ``result[0][0]`` is the top
    candidate.
    """
    scored = [c for c in candidates if c.score is not None]
    return group_by_score(scored, candidate_score, lambda c: c, tie_preference)


def trim_candidates(
    candidates: tuple[Candidate, ...], detail: LogLevel
) -> tuple[tuple[Candidate, ...], tuple[CandidateSummary, ...]]:
    """Reduce the candidates according to the configured detail level.

    Returns
    -------
    tuple:
        The pair ``(candidates, candidate_summary)``: nothing at WARNING,
        the summary at INFO, the full candidates at DEBUG.
    """
    match detail:
        case LogLevel.WARNING:
            return (), ()
        case LogLevel.INFO:
            summary = tuple(
                CandidateSummary(candidate.work.work_id, candidate.score)
                for candidate in candidates
            )
            return (), summary
        case LogLevel.DEBUG:
            return candidates, ()
        case _:
            assert_never(detail)


def apply_candidate_detail(
    result: Decision, retrieval: RetrievalResult, config: PipelineConfig
) -> Decision:
    """Attach the candidate detail that ``config.log_level`` asks for.

    The source is the retrieved candidates of the entry. An ERROR result
    keeps none.
    """
    source = () if result.status is DecisionStatus.ERROR else retrieval.candidates
    kept, summary = trim_candidates(source, config.log_level)
    return replace(result, candidates=kept, candidate_summary=summary)
