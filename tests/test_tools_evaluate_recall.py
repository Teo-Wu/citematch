"""Tests of the by-hand tool ``tools/evaluation/EvaluateRecall.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

from __future__ import annotations

import pytest
from builders import entry_id
from citematch.core.contracts import (
    BucketId,
    Candidate,
    Decision,
    DecisionStatus,
    GoldLabel,
    IdentityBucket,
    InvariantError,
    KeyScheme,
    RetrievalResult,
    RetrievalStatus,
    VersionClass,
    WorkKey,
)
from golden import load_script
from metadata_helpers import meta_work

tool = load_script("tools", "evaluation/EvaluateRecall")


def _key(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def _retrieval(entry: int, *works: int) -> RetrievalResult:
    candidates = tuple(Candidate(meta_work(n, f"T{n}")) for n in works)
    return RetrievalResult(entry_id(entry), RetrievalStatus.OK, candidates)


def _judge() -> object:
    """Entry 1 has gold W1 (W2 is a version, W3 a duplicate); entry 2 has W5."""
    labels = [GoldLabel(entry_id(1), _key(1)), GoldLabel(entry_id(2), _key(5))]
    classes = [VersionClass(_key(1), (_key(1), _key(2)))]
    buckets = [IdentityBucket(BucketId("W1"), (_key(1), _key(3)))]
    return tool.Judge(labels, classes, buckets)


def test_ranks_use_buckets_and_version_classes() -> None:
    # expects: the version member at place 1 gives a version-aware rank 1, the
    # duplicate of the gold work at place 3 gives a strict rank 3; an entry
    # without a retrieval has no rank
    rows = tool.rank_entries(
        [entry_id(1), entry_id(2)], [_retrieval(1, 2, 9, 3)], _judge()
    )
    assert [(r.rank_strict, r.rank_version, r.n_candidates) for r in rows] == [
        (3, 1, 3),
        (None, None, 0),
    ]


def test_decision_given_recall_splits_by_retrieval() -> None:
    # expects: a correct answer counts as given-retrieved only if the list held
    # the gold work; a correct answer outside the list is counted apart
    judge = _judge()
    rows = tool.rank_entries(
        [entry_id(1), entry_id(2)], [_retrieval(1, 3), _retrieval(2, 9)], judge
    )
    ok = DecisionStatus.OK
    results = [
        Decision(entry_id(1), ok, _key(1)),
        Decision(entry_id(2), ok, _key(5)),
    ]
    given = tool.decision_given_recall(rows, results, judge)
    assert (given.gold_retrieved, given.correct_given_retrieved) == (1, 1)
    assert given.correct_without_retrieved == 1
    not_linked = [Decision(entry_id(1), DecisionStatus.NO_MATCH)]
    assert (
        tool.decision_given_recall(rows, not_linked, judge).correct_given_retrieved == 0
    )


def test_two_retrievals_for_one_entry_are_rejected() -> None:
    # expects: a repeated retrieval is an InvariantError
    with pytest.raises(InvariantError, match="two retrievals"):
        tool.rank_entries([entry_id(1)], [_retrieval(1, 1), _retrieval(1, 2)], _judge())
