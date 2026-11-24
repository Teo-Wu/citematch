"""Candidate retrieval from the index, and the decision for every entry.

Matching an extraction against millions of works is not feasible, so the
index first narrows the corpus to a short list of plausible works. This
step builds a search query from the extracted fields and keeps the
best-scoring works in ranked order.

Three search variants exist, selected by ``PipelineConfig.retrieval``. The
default ``title_bm25`` searches the folded title only (parity with the old
pipeline). ``exact_title`` is the exact-name baseline:
its candidates are exactly the works whose normalised title equals the
extraction's. Ties and ``top_k`` work the same in both. ``biblio`` is
the exact bibliographic lookup (``retrieve_biblio_candidates``) and stands
apart: it needs no title and has no ranking.
If several works share the score of the last place in the list, all of them
are kept, so that the tie rule, and not the cut-off, decides between equally
good works. Entries that need no retrieval (resolved by identifier, without
a usable title except in the biblio variant, or whose extraction failed) get
a record with status SKIPPED.

Decision. ``decide_batch`` turns the candidates into one ``Decision`` per
entry: the best candidate (``choose_top``) is linked, or the entry is NO_MATCH.

Bibliographic lookup. The ``biblio`` variant reads the volume and first page
from the raw reference text (``core.biblio``) and looks up the works that
carry both, with the year within one year if one was extracted. A candidate
must also share the surname of the first author. The entry is linked only if
exactly one work passes (``decide_biblio_entry``).

The candidate lists themselves are written only if the
config key ``keep_top_k`` is true, for the recall evaluations.

Chain. ``run_chain`` runs the steps of ``PipelineConfig.get_steps`` in order.
Each step searches and decides with its own mode; the next step
retries only the entries that are still NO_MATCH. An ERROR
decision is final. A chain of one step is exactly ``retrieve_batch`` followed
by ``decide_batch``. The chain also records which step decided each entry and
how long each step took.

Input: entries, extractions, resolved works and the index. Output: one
``RetrievalResult`` per entry from ``retrieve_batch`` and one ``Decision``
per entry from ``decide_batch``.

The query is the distinct tokens of the folded title, and scores tie within
a relative tolerance.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import assert_never

from citematch.core.biblio import parse_biblio_location, parse_biblio_locations
from citematch.core.config import PipelineConfig, RetrievalStep
from citematch.core.constants import (
    BIBLIO_SCORE,
    EXACT_TITLE_SCORE,
    TIE_EXPANSION_GROWTH,
    TIE_TOLERANCE,
)
from citematch.core.constants import MAX_TIE_EXPANSION as MAX_TIE_EXPANSION
from citematch.core.contracts import (
    BibEntry,
    Candidate,
    CheckError,
    Decision,
    DecisionStatus,
    EntryId,
    ErrorInfo,
    Extraction,
    ExtractStatus,
    KeyScheme,
    ResolvedWork,
    RetrievalMode,
    RetrievalResult,
    RetrievalStatus,
    StepAssignment,
    StepTiming,
    TantivyIndex,
    WorkKey,
)
from citematch.core.ranking import (
    apply_candidate_detail,
    group_by_score,
    rank_by_score,
)
from citematch.core.text import (
    get_surname_spellings,
    normalise_title,
    tokenise,
)
from citematch.storage.index_store import (
    find_by_biblio,
    find_by_title_key,
    search_title_tokens,
)

LOGGER = logging.getLogger(__name__)


def retrieve_candidates(
    index: TantivyIndex,
    extraction: Extraction,
    top_k: int,
    mode: RetrievalMode = RetrievalMode.TITLE_BM25,
) -> tuple[Candidate, ...]:
    """Return the best candidates for one extraction.

    The search variant is chosen by ``mode``. ``TITLE_BM25`` is the
    default and searches the folded title only. ``EXACT_TITLE`` is described
    in ``_retrieve_by_exact_title``. Both handle ties and ``top_k`` in the
    same way.

    Parameters
    ----------
    index:
        The index to search.
    extraction:
        The extracted fields that form the query.
    top_k:
        How many top-ranked works to return, before adding ties.
    mode:
        Which search variant runs.

    Returns
    -------
    tuple[Candidate, ...]:
        The ``top_k`` best candidates, best first, plus every further hit
        whose score equals the score at the cut, then every other work
        whose normalised title equals the extraction's, without score, by
        numeric work id.

    Raises
    ------
    ValueError:
        If ``top_k`` is below 1, or if the extraction has no title that is
        non-empty after removing whitespace. Callers skip such entries
        before calling this function.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be at least 1, got {top_k}")
    if extraction.title is None or not extraction.title.strip():
        raise ValueError("the extraction has no title to search for")
    return _search_candidates(index, extraction, top_k, mode)


def _search_candidates(
    index: TantivyIndex,
    extraction: Extraction,
    top_k: int,
    mode: RetrievalMode,
) -> tuple[Candidate, ...]:
    """Run the search variant of ``mode``; the title is known to be non-blank."""
    match mode:
        case RetrievalMode.TITLE_BM25:
            return _retrieve_by_title_bm25(index, extraction, top_k)
        case RetrievalMode.EXACT_TITLE:
            return _retrieve_by_exact_title(index, extraction, top_k)
        case RetrievalMode.BIBLIO:
            raise ValueError(
                "the biblio variant needs the reference text; "
                "use retrieve_biblio_candidates"
            )
        case _:
            assert_never(mode)


def _retrieve_by_title_bm25(
    index: TantivyIndex, extraction: Extraction, top_k: int
) -> tuple[Candidate, ...]:
    """Return the ``top_k`` best works by BM25 on the title, plus ties at the cut.

    The query is the distinct tokens of the title (``tokenise``), each an
    optional term on the folded title field only, as in the old pipeline.
    """
    tokens = tokenise(extraction.title or "")
    if not tokens:
        return ()
    return _top_with_ties(
        lambda limit: search_title_tokens(index, tokens, limit), top_k
    )


def _top_with_ties(
    search: Callable[[int], tuple[Candidate, ...]], top_k: int
) -> tuple[Candidate, ...]:
    """Return the ``top_k`` best hits of ``search`` plus all hits tied at the cut.

    ``search`` takes a limit and returns that many best hits, best first; both
    search variants share this loop, so ties and ``top_k`` behave alike.
    """
    # Scores tie if they differ by at most a relative 1e-5. One hit more
    # than ``top_k`` is asked for, to see whether the work after the cut ties
    # with the last place; the limit doubles while it does, up to a cap.
    cap = MAX_TIE_EXPANSION * top_k
    limit = top_k + 1
    while True:
        ranked = _rank_with_ties(search(limit))
        if len(ranked) <= top_k:
            return tuple(ranked)
        cut_score = _score(ranked[top_k - 1])
        complete = len(ranked) < limit or not _is_tie(_score(ranked[-1]), cut_score)
        if complete or limit >= cap:
            if not complete:
                LOGGER.warning(
                    "more than %d works tie at the cut of top_k=%d; "
                    "the ties beyond the cap are dropped",
                    cap,
                    top_k,
                )
            return tuple(
                hit
                for i, hit in enumerate(ranked)
                if i < top_k or _is_tie(_score(hit), cut_score)
            )
        limit = min(TIE_EXPANSION_GROWTH * limit, cap)


def _retrieve_by_exact_title(
    index: TantivyIndex, extraction: Extraction, top_k: int
) -> tuple[Candidate, ...]:
    """Return every work whose normalised title equals the extraction's.

    The exact-name baseline. The candidate set is exactly the corpus works
    for which ``normalise_title(work.title)`` equals
    ``normalise_title(extraction.title)``; it is the set that unarXive's
    database lookup and the exact-title lookup use. There is no fuzzy search
    and no text ranking, so every hit is an equal-title match: it gets the constant
    score ``EXACT_TITLE_SCORE`` and keeps the numeric work-id order of
    ``find_by_title_key``. A title that normalises to the empty string
    has no key and returns no candidates, like the exact-title lookup.
    """
    key = normalise_title(extraction.title or "")
    if not key:
        return ()
    hits = tuple(
        Candidate(work, EXACT_TITLE_SCORE) for work in find_by_title_key(index, key)
    )
    return _top_with_ties(lambda _limit: hits, top_k)


def retrieve_biblio_candidates(
    index: TantivyIndex, entry: BibEntry, extraction: Extraction
) -> tuple[Candidate, ...] | None:
    """Return the works that the volume and first page of the entry identify.

    The volume and first page are read from the raw reference text after the
    extracted venue (``parse_biblio_location``). The works with both are
    looked up with the extracted year within one year (``find_by_biblio``);
    of these only those stay whose first author has the same folded surname
    as the first cited author, where "Müller" and "Mueller" count as the same
    (``get_surname_spellings``). All candidates share ``BIBLIO_SCORE``.

    Returns
    -------
    tuple[Candidate, ...] | None:
        The candidates, possibly none, ordered by numeric work id; or
        ``None`` if the entry cannot be looked up, because no volume and
        page can be read, the text holds more than one distinct location (a
        reference that cites several works, so the first one may not be the
        cited one) or the extraction has no author.
    """
    location = parse_biblio_location(entry.raw, extraction.venue)
    if len(parse_biblio_locations(entry.raw, extraction.venue)) > 1:
        return None
    cited = (
        get_surname_spellings(extraction.authors[0]) if extraction.authors else set()
    )
    if location is None or not cited:
        return None
    works = find_by_biblio(
        index, location.volume, location.first_page, extraction.year
    )
    return tuple(
        Candidate(work, BIBLIO_SCORE)
        for work in works
        if work.authors and cited & get_surname_spellings(work.authors[0])
    )


def _score(candidate: Candidate) -> float:
    """Return the score of a candidate that came from the index."""
    if candidate.score is None:
        raise CheckError(f"candidate {candidate.work.work_id} has no score")
    return candidate.score


def _is_tie(first: float, second: float) -> bool:
    """Return whether two scores are equal up to ``TIE_TOLERANCE`` (relative)."""
    return abs(first - second) <= TIE_TOLERANCE * max(abs(first), abs(second))


def _rank_with_ties(hits: Sequence[Candidate]) -> list[Candidate]:
    """Order by score, best first; runs of tied scores are ordered by work id.

    The order inside a tie must not depend on the order in which Tantivy
    returns equal hits (numeric order of the work id).
    """
    groups = group_by_score(hits, _score, lambda hit: hit)
    return [hit for group in groups for hit in group]


def retrieve_batch(
    config: PipelineConfig,
    entries: Sequence[BibEntry],
    extractions: Sequence[Extraction],
    resolved: Sequence[ResolvedWork],
    index: TantivyIndex,
) -> Sequence[RetrievalResult]:
    """Retrieve candidates for the entries of one chunk.

    Parameters
    ----------
    config:
        Supplies ``top_k`` and the search variant ``retrieval``.
    entries:
        The entries of one chunk; each gets exactly one record.
    extractions:
        The extracted fields of the unresolved entries.
    resolved:
        Entries that were resolved by identifier and are skipped.
    index:
        The opened index of the corpus.

    Returns
    -------
    Sequence[RetrievalResult]:
        One record per entry, in the order of ``entries``. An entry whose
        extraction is ERROR gets a record with status SKIPPED and no
        candidates, because the decision reports that error once,
        from the extraction. This function raises no per-entry ``ItemError``
        and isolates none.

    Raises
    ------
    CheckError:
        If an unresolved entry has no extraction row.

    Index or I/O failures are not per-entry problems. They propagate
    unchanged to the caller.
    """
    resolved_ids = {item.entry_id for item in resolved}
    by_entry = {extraction.entry_id: extraction for extraction in extractions}
    if len(by_entry) != len(extractions):
        raise CheckError("the extracted fields contain a duplicate entry id")
    records: list[RetrievalResult] = []
    for entry in entries:
        if entry.entry_id in resolved_ids:
            records.append(RetrievalResult(entry.entry_id, RetrievalStatus.SKIPPED))
            continue
        extraction = by_entry.get(entry.entry_id)
        if extraction is None:
            raise CheckError(f"entry {entry.entry_id} has no extracted extraction")
        if config.retrieval is RetrievalMode.BIBLIO:
            looked_up = (
                None
                if extraction.status is ExtractStatus.ERROR
                else retrieve_biblio_candidates(index, entry, extraction)
            )
            if looked_up is None:
                records.append(RetrievalResult(entry.entry_id, RetrievalStatus.SKIPPED))
                continue
            found = looked_up
        elif extraction.status is ExtractStatus.OK and _has_title(extraction):
            found = retrieve_candidates(
                index,
                extraction,
                config.top_k,
                config.retrieval,
            )
        else:
            records.append(RetrievalResult(entry.entry_id, RetrievalStatus.SKIPPED))
            continue
        records.append(RetrievalResult(entry.entry_id, RetrievalStatus.OK, found))
    return records


def _has_title(extraction: Extraction) -> bool:
    """Return whether the extraction has a title that is not blank."""
    return extraction.title is not None and bool(extraction.title.strip())


def choose_top(candidates: Sequence[Candidate]) -> Candidate | None:
    """Return the best candidate, or ``None`` if no candidate has a score.

    The candidates are ordered by descending score. Tied scores form a
    group, and inside the first group ``tie_preference`` decides: a
    published version first, then more citations, then the smaller numeric
    work id. The choice is therefore deterministic.
    """
    groups = rank_by_score(candidates)
    return groups[0][0] if groups else None


def decide_batch(
    config: PipelineConfig,
    entries: Sequence[BibEntry],
    extractions: Sequence[Extraction],
    resolved: Sequence[ResolvedWork],
    retrievals: Sequence[RetrievalResult],
) -> list[Decision]:
    """Decide for every entry which OpenAlex work it cites, or none.

    An entry resolved by identifier is OK with its resolved work. An entry
    whose extraction or retrieval failed is ERROR with that error. An entry
    without a usable title is NO_MATCH in every variant but ``biblio``, which
    needs none (``decide_biblio_entry``). An entry whose search found no candidate is
    NO_MATCH.
    For every other entry the best candidate (``choose_top``) is linked.

    Every result carries the candidate detail that ``config.log_level`` asks
    for.

    Parameters
    ----------
    config:
        Supplies ``retrieval`` and ``log_level``.
    entries:
        The entries of one chunk.
    extractions:
        The extractions of the unresolved entries.
    resolved:
        The entries that were resolved by identifier.
    retrievals:
        The output of ``retrieve_batch``, one record per entry.

    Returns
    -------
    list[Decision]:
        One result per entry, in the order of ``entries``.

    Raises
    ------
    CheckError:
        If an input holds an entry id twice, or an entry lacks its
        retrieval row or, unless it is resolved, its extraction row.
    """
    for name, rows in (
        ("entries", entries),
        ("extractions", extractions),
        ("retrievals", retrievals),
    ):
        _check_unique(name, [row.entry_id for row in rows])
    resolved_by_id = {item.entry_id: item for item in resolved}
    extraction_by_id = {item.entry_id: item for item in extractions}
    retrieval_by_id = {item.entry_id: item for item in retrievals}
    results: list[Decision] = []
    for bib in entries:
        entry_id = bib.entry_id
        if entry_id not in retrieval_by_id:
            raise CheckError(f"no retrieval row for entry {entry_id}")
        retrieval = retrieval_by_id[entry_id]
        if entry_id in resolved_by_id:
            key = WorkKey(KeyScheme.OPENALEX, resolved_by_id[entry_id].work.work_id)
            result = Decision(entry_id, DecisionStatus.OK, work_id=key)
        elif entry_id not in extraction_by_id:
            raise CheckError(f"no extraction row for entry {entry_id}")
        else:
            result = decide_entry(
                config, entry_id, extraction_by_id[entry_id], retrieval
            )
        results.append(apply_candidate_detail(result, retrieval, config))
    return results


def decide_entry(
    config: PipelineConfig,
    entry_id: EntryId,
    extraction: Extraction,
    retrieval: RetrievalResult,
) -> Decision:
    """Return the result of one unresolved entry, without candidate detail.

    The rules are those of ``decide_batch``.
    """
    if extraction.status is ExtractStatus.ERROR:
        return _error_result(entry_id, extraction.error)
    if retrieval.status is RetrievalStatus.ERROR:
        return _error_result(entry_id, retrieval.error)
    if config.retrieval is RetrievalMode.BIBLIO:
        return decide_biblio_entry(config, entry_id, extraction, retrieval)
    if not _has_title(extraction):
        return Decision(entry_id, DecisionStatus.NO_MATCH)
    if not retrieval.candidates:
        return Decision(entry_id, DecisionStatus.NO_MATCH)
    top = choose_top(retrieval.candidates)
    if top is None:
        return Decision(entry_id, DecisionStatus.NO_MATCH)
    key = WorkKey(KeyScheme.OPENALEX, top.work.work_id)
    return Decision(entry_id, DecisionStatus.OK, work_id=key)


def decide_biblio_entry(
    config: PipelineConfig,  # noqa: ARG001 (same signature as the other deciders)
    entry_id: EntryId,
    extraction: Extraction,  # noqa: ARG001 (same signature as the other deciders)
    retrieval: RetrievalResult,
) -> Decision:
    """Return the result of one unresolved entry of the biblio variant.

    An entry that could not be looked up is NO_MATCH. If no work passed, the
    entry is NO_MATCH; if several did, it is NO_MATCH too, because the lookup
    cannot tell them apart. A single work is linked.
    """
    if retrieval.status is not RetrievalStatus.OK:
        return Decision(entry_id, DecisionStatus.NO_MATCH)
    if not retrieval.candidates:
        return Decision(entry_id, DecisionStatus.NO_MATCH)
    if len(retrieval.candidates) > 1:
        return Decision(entry_id, DecisionStatus.NO_MATCH)
    work = retrieval.candidates[0].work
    key = WorkKey(KeyScheme.OPENALEX, work.work_id)
    return Decision(entry_id, DecisionStatus.OK, work_id=key)


def _check_unique(name: str, entry_ids: Sequence[EntryId]) -> None:
    """Raise ``CheckError`` if an entry id occurs twice in one input."""
    seen: set[EntryId] = set()
    for entry_id in entry_ids:
        if entry_id in seen:
            raise CheckError(f"duplicate entry id {entry_id} in {name}")
        seen.add(entry_id)


def _error_result(
    entry_id: EntryId, error: ErrorInfo | None
) -> Decision:
    """Build an ERROR result that carries the given error description."""
    return Decision(entry_id, DecisionStatus.ERROR, error=error)


RESOLVE_IDS_STEP = "resolve_ids"


@dataclass(frozen=True)
class ChainResult:
    """The outcome of ``run_chain`` for one chunk.

    ``decisions`` and ``retrievals`` hold one record per entry, in the order
    of the entries: those of the step that decided the entry, or of the last
    step if none did. ``timings`` has one record per step, in chain order,
    and ``assignments`` one per entry.
    """

    decisions: list[Decision]
    retrievals: list[RetrievalResult]
    timings: list[StepTiming]
    assignments: list[StepAssignment]


def step_config(config: PipelineConfig, step: RetrievalStep) -> PipelineConfig:
    """Return the config under which the single-step functions run ``step``."""
    return replace(config, retrieval=step.retrieval, steps=())


def run_chain(
    config: PipelineConfig,
    entries: Sequence[BibEntry],
    extractions: Sequence[Extraction],
    resolved: Sequence[ResolvedWork],
    index: TantivyIndex,
) -> ChainResult:
    """Run the retrieval chain over the entries of one chunk.

    The first step sees every entry, so entries resolved by identifier and
    entries whose extraction failed are settled there. Each later step sees
    only the entries that are still NO_MATCH.

    Parameters
    ----------
    config:
        Supplies the chain (``get_steps``) and the settings of
        ``retrieve_batch`` and ``decide_batch``.
    entries, extractions, resolved, index:
        As for ``retrieve_batch``.

    Returns
    -------
    ChainResult:
        The final decisions and candidate lists, the time of every step and
        the step that decided every entry.
    """
    resolved_ids = {item.entry_id for item in resolved}
    final_decision: dict[EntryId, Decision] = {}
    final_retrieval: dict[EntryId, RetrievalResult] = {}
    decided_by: dict[EntryId, str] = {}
    timings: list[StepTiming] = []
    pending = list(entries)
    for number, step in enumerate(config.get_steps()):
        name = str(step.retrieval)
        current = step_config(config, step)
        known = resolved if number == 0 else ()
        started = time.perf_counter()
        retrievals = retrieve_batch(current, pending, extractions, known, index)
        decisions = decide_batch(current, pending, extractions, known, retrievals)
        seconds = time.perf_counter() - started
        still_pending: list[BibEntry] = []
        for entry, decision, retrieval in zip(
            pending, decisions, retrievals, strict=True
        ):
            final_decision[entry.entry_id] = decision
            final_retrieval[entry.entry_id] = retrieval
            if decision.status is DecisionStatus.NO_MATCH:
                still_pending.append(entry)
            elif entry.entry_id in resolved_ids:
                decided_by[entry.entry_id] = RESOLVE_IDS_STEP
            else:
                decided_by[entry.entry_id] = name
        count = {status: 0 for status in DecisionStatus}
        for decision in decisions:
            count[decision.status] += 1
        timings.append(
            StepTiming(
                name,
                seconds,
                len(pending),
                count[DecisionStatus.OK],
                count[DecisionStatus.NO_MATCH],
                count[DecisionStatus.ERROR],
            )
        )
        pending = still_pending
    return ChainResult(
        [final_decision[entry.entry_id] for entry in entries],
        [final_retrieval[entry.entry_id] for entry in entries],
        timings,
        [StepAssignment(e.entry_id, decided_by.get(e.entry_id)) for e in entries],
    )
