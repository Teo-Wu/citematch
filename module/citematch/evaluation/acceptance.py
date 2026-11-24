"""Acceptance rules for the links of the BM25 title step, evaluated offline.

The BM25 title step links its best candidate without a minimum score. This
module asks what a rule that rejects some of these links would gain (wrong
links removed) and what it would cost (correct links lost). It changes no
pipeline code: it reads the stored outputs of a chain run (decisions, step
assignments, retrievals and extractions) and judges the links with the
scoring rule of ``citematch.evaluation.scoring``.

A link is an entry that the chain decided with the step ``title_bm25``. Its
score is the BM25 score of the chosen work in the stored retrieval. The rules
are:

* ``R1`` accepts a link whose BM25 score is at least ``t``.
* ``R2`` accepts a link whose title similarity is at least ``s``. The
  similarity is the Jaccard similarity of the content words of the extracted
  title and of the candidate title (``core.text.get_content_words``).
* ``R3`` accepts a link if the folded surname of the first extracted author is
  one of the surnames of any author of the candidate, compared as the
  metadata step compares them (``core.text.get_surname_spellings``).
* ``R4`` accepts a link if the extracted year and the candidate year differ by
  at most one year.
* ``R3_OR_R4`` and ``R3_AND_R4`` combine the two.

``R3`` and ``R4`` have no free parameter. They can only judge a link if both
sides have the datum; if the extraction or the candidate has no author (no
year), the rule accepts the link, because nothing speaks against it.

A rejected link would fall through to the metadata step. Where the outcome of
the metadata step alone for the same extraction is known (``fallback``), a
rejected link takes that outcome; otherwise the entry counts as unlinked. The
metadata step alone is run on all entries and does not see the entries that
the exact-title step has already decided, which does not matter here: only
entries of the BM25 step are rejected.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path

from citematch.core.contracts import (
    Decision,
    DecisionStatus,
    EntryId,
    Extraction,
    InvariantError,
    KeyScheme,
    Outcome,
    RetrievalResult,
    Work,
    WorkKey,
)
from citematch.core.text import (
    get_content_words,
    get_jaccard,
    get_surname_spellings,
)
from citematch.storage.jsonl import (
    read_decisions,
    read_extractions,
    read_retrievals,
    read_step_record,
)

BM25_STEP = "title_bm25"

# The scoring rule: (strict, version-aware) correctness of a work for an entry.
JudgeFunction = Callable[[EntryId, WorkKey], tuple[bool, bool]]
MAX_YEAR_DIFFERENCE = 1


class RuleName(StrEnum):
    """The name of an acceptance rule; the values are used in the output."""

    SCORE = "R1_score"
    TITLE = "R2_title_similarity"
    AUTHOR = "R3_author"
    YEAR = "R4_year"
    AUTHOR_OR_YEAR = "R3_or_R4"
    AUTHOR_AND_YEAR = "R3_and_R4"


@dataclass(frozen=True)
class Bm25Link:
    """One link of the BM25 title step.

    Attributes
    ----------
    entry_id:
        The linked entry.
    score:
        The BM25 score of the chosen work.
    extraction:
        What the extractor found for the entry.
    work:
        The chosen work.
    outcome:
        ``correct`` or ``wrong`` (version-aware).
    fallback:
        The outcome if the link were rejected: the outcome of the metadata
        step alone, or ``unlinked``.
    """

    entry_id: EntryId
    score: float
    extraction: Extraction
    work: Work
    outcome: Outcome
    fallback: Outcome


@dataclass(frozen=True)
class Rule:
    """An acceptance rule with its parameter (``None`` if it has none)."""

    name: RuleName
    parameter: float | None
    accepts: Callable[[Bm25Link], bool]


@dataclass(frozen=True)
class Effect:
    """What one rule does to a set of BM25 links.

    ``rejected`` counts the rejected links by what they were and what they
    become: the key ``correct>unlinked`` is a correct link that would end
    unlinked.
    """

    name: RuleName
    parameter: float | None
    n_links: int
    correct_kept: int
    correct_lost: int
    wrong_kept: int
    wrong_removed: int
    rejected: Mapping[str, int] = field(default_factory=dict)


# ------------------------------------------------------------------ rules


def get_title_similarity(link: Bm25Link) -> float:
    """Return the Jaccard similarity of the extracted and the candidate title."""
    first = get_content_words(link.extraction.title)
    second = get_content_words(link.work.title)
    return get_jaccard(first, second)


def is_author_match(link: Bm25Link) -> bool:
    """Tell whether the first extracted author is an author of the candidate.

    A link without an extracted or without a candidate author is accepted.
    """
    extracted, authors = link.extraction.authors, link.work.authors
    if not extracted or not authors:
        return True
    cited = get_surname_spellings(extracted[0])
    return any(cited & get_surname_spellings(author) for author in authors)


def is_year_match(link: Bm25Link) -> bool:
    """Tell whether the years differ by at most one; accepted if one is missing."""
    extracted, found = link.extraction.year, link.work.year
    if extracted is None or found is None:
        return True
    return abs(extracted - found) <= MAX_YEAR_DIFFERENCE


def _has_score(link: Bm25Link, minimum: float) -> bool:
    """Tell whether the BM25 score of the link is at least ``minimum``."""
    return link.score >= minimum


def _has_similarity(link: Bm25Link, minimum: float) -> bool:
    """Tell whether the title similarity of the link is at least ``minimum``."""
    return get_title_similarity(link) >= minimum


def build_rules(
    score_grid: Sequence[float], similarity_grid: Sequence[float]
) -> list[Rule]:
    """Return every rule: R1 and R2 over their grids, then R3, R4 and the pairs."""
    rules = [
        Rule(RuleName.SCORE, t, partial(_has_score, minimum=t)) for t in score_grid
    ]
    rules += [
        Rule(RuleName.TITLE, s, partial(_has_similarity, minimum=s))
        for s in similarity_grid
    ]
    rules += [
        Rule(RuleName.AUTHOR, None, is_author_match),
        Rule(RuleName.YEAR, None, is_year_match),
        Rule(
            RuleName.AUTHOR_OR_YEAR,
            None,
            lambda link: is_author_match(link) or is_year_match(link),
        ),
        Rule(
            RuleName.AUTHOR_AND_YEAR,
            None,
            lambda link: is_author_match(link) and is_year_match(link),
        ),
    ]
    return rules


def evaluate_rule(links: Iterable[Bm25Link], rule: Rule) -> Effect:
    """Count what the rule keeps and rejects among the links.

    Raises
    ------
    InvariantError:
        If a link is neither correct nor wrong.
    """
    counts = {"correct_kept": 0, "correct_lost": 0, "wrong_kept": 0, "wrong_removed": 0}
    rejected: dict[str, int] = {}
    n_links = 0
    for link in links:
        if link.outcome not in (Outcome.CORRECT, Outcome.WRONG):
            raise InvariantError(f"link {link.entry_id} is {link.outcome}")
        n_links += 1
        correct = link.outcome is Outcome.CORRECT
        if rule.accepts(link):
            counts["correct_kept" if correct else "wrong_kept"] += 1
        else:
            counts["correct_lost" if correct else "wrong_removed"] += 1
            key = f"{link.outcome}>{link.fallback}"
            rejected[key] = rejected.get(key, 0) + 1
    return Effect(rule.name, rule.parameter, n_links, rejected=rejected, **counts)


# ----------------------------------------------------------------- reading


def get_outcome(decision: Decision, judge: JudgeFunction, has_gold: bool) -> Outcome:
    """Return the version-aware outcome of one decision.

    An entry without gold work (an absent reference) is wrong if linked.
    """
    if decision.status is DecisionStatus.ERROR:
        return Outcome.ERROR
    if decision.work_id is None:
        return Outcome.UNLINKED
    if not has_gold:
        return Outcome.WRONG
    return (
        Outcome.CORRECT
        if judge(decision.entry_id, decision.work_id)[1]
        else Outcome.WRONG
    )


def read_outcomes(
    decision_files: Iterable[Path],
    judge: JudgeFunction,
    gold: Mapping[EntryId, object],
) -> dict[EntryId, Outcome]:
    """Read the outcome of every entry in the decision files.

    Raises
    ------
    InvariantError:
        If an entry has two decisions.
    """
    outcomes: dict[EntryId, Outcome] = {}
    for path in decision_files:
        for decision in read_decisions(path):
            if decision.entry_id in outcomes:
                raise InvariantError(f"entry {decision.entry_id} has two decisions")
            outcomes[decision.entry_id] = get_outcome(
                decision, judge, decision.entry_id in gold
            )
    return outcomes


def read_bm25_links(
    pipeline: Path,
    judge: JudgeFunction,
    gold: Mapping[EntryId, object],
    chain: str = "chain_exact_title+title_bm25+biblio",
    entry_ids: Callable[[EntryId], bool] | None = None,
    fallback: Mapping[EntryId, Outcome] | None = None,
) -> list[Bm25Link]:
    """Read the links that the chain run in ``pipeline`` decided by BM25.

    Parameters
    ----------
    pipeline:
        The pipeline directory with ``<chain>/<year>/<chunk>/`` and
        ``extract/<year>/<chunk>/extractions.jsonl``.
    judge:
        The scoring rule.
    gold:
        The entries that have a gold work; any other entry is absent.
    chain:
        The name of the chain directory.
    entry_ids:
        Keeps the entries for which it returns true; default all.
    fallback:
        The outcome of the metadata step alone by entry; an entry not in it
        counts as unlinked if its link is rejected.

    Raises
    ------
    InvariantError:
        If a link has no extraction or no stored candidate for its work.
    """
    extractions = {
        x.entry_id: x
        for path in sorted((pipeline / "extract").glob("*/*/extractions.jsonl"))
        for x in read_extractions(path)
    }
    links: list[Bm25Link] = []
    for steps_path in sorted((pipeline / chain).glob("*/*/steps.jsonl")):
        folder = steps_path.parent
        deciders = {a.entry_id: a.decided_by for a in read_step_record(steps_path)[1]}
        retrievals = {
            r.entry_id: r for r in read_retrievals(folder / "retrievals.jsonl")
        }
        for decision in read_decisions(folder / "decisions.jsonl"):
            entry_id = decision.entry_id
            if deciders.get(entry_id) != BM25_STEP:
                continue
            if entry_ids is not None and not entry_ids(entry_id):
                continue
            links.append(
                _make_link(
                    decision,
                    extractions,
                    retrievals,
                    get_outcome(decision, judge, entry_id in gold),
                    (fallback or {}).get(entry_id, Outcome.UNLINKED),
                )
            )
    return links


def _make_link(
    decision: Decision,
    extractions: Mapping[EntryId, Extraction],
    retrievals: Mapping[EntryId, RetrievalResult],
    outcome: Outcome,
    fallback: Outcome,
) -> Bm25Link:
    """Join one BM25 decision with its extraction and its stored candidate."""
    entry_id = decision.entry_id
    chosen = decision.work_id
    retrieval = retrievals.get(entry_id)
    candidates = retrieval.candidates if retrieval is not None else ()
    if chosen is None or entry_id not in extractions:
        raise InvariantError(f"link {entry_id} has no work or no extraction")
    for candidate in candidates:
        if (
            WorkKey(KeyScheme.OPENALEX, candidate.work.work_id) == chosen
            and candidate.score is not None
        ):
            return Bm25Link(
                entry_id,
                candidate.score,
                extractions[entry_id],
                candidate.work,
                outcome,
                fallback,
            )
    raise InvariantError(f"link {entry_id} has no stored candidate for its work")
