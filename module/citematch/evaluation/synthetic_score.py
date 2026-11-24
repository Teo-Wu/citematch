"""Count what the chain does with the synthetic reference set.

The synthetic set (``runs/2026-11-08-synthetic/generated``) holds present
references (the cited work is in the index) and absent references (the cited
work does not exist, so every link is wrong), and a set of 300 twins of real
silver references. This module turns the stored outputs of one chain run per
extractor (the decisions, the deciding step of every entry and the
extractions) into counts and percentages. It states no interval and no test.

The scoring rule itself is not imported here, because a module of this
package may import only ``core`` and ``storage``. The caller passes it as a
``JudgeFunction``; ``citematch.evaluation.scoring.Judge.judge`` has this form,
so the strict and the version-aware rule are the ones of every other
evaluation tool.

A record of an entry has one of four outcomes. A present entry is
``correct`` if the chosen work is right under the version-aware rule and
``wrong`` if another work was chosen. An absent entry that was linked is
always ``wrong`` (this is a wrong link). An entry without a link is
``unlinked``, and an entry whose processing failed is ``error``. The strict
rule is counted beside as ``correct_strict``. An entry without a decision,
without a step assignment or without an extraction is an ``InvariantError``:
the run is broken and a silent figure would be wrong.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from citematch.core.constants import GENERATE_UNLINKED
from citematch.core.contracts import (
    Decision,
    DecisionStatus,
    EntryId,
    Extraction,
    ExtractStatus,
    GoldLabel,
    InvariantError,
    KeyScheme,
    Outcome,
    WorkKey,
)
from citematch.storage.jsonl import (
    StrataRecord,
    TwinSourceRecord,
    read_expected_records,
    read_step_record,
    read_strata_records,
    read_twin_source_records,
)

type Json = bool | int | float | str | list[Json] | dict[str, Json] | None


class JudgeFunction(Protocol):
    """The scoring rule: the strict and the version-aware verdict of a link."""

    def __call__(self, entry_id: EntryId, work_key: WorkKey) -> tuple[bool, bool]:
        """Return the strict and the version-aware verdict for the entry."""
        ...


NO_STEP = "none"
WITH_TITLE = "title"
WITHOUT_TITLE = "no_title"


class Presence(StrEnum):
    """Whether the cited work of a synthetic entry is in the index."""

    PRESENT = "present"
    ABSENT = "absent"


@dataclass(frozen=True)
class Row:
    """The scoring of one entry of one arm.

    Attributes
    ----------
    entry_id:
        The scored entry.
    outcome:
        ``correct``, ``wrong``, ``unlinked`` or ``error`` (see the module).
    is_strict_correct:
        Whether the chosen work is the gold work under the strict rule.
    decided_by:
        The step that decided the entry, ``none`` if no step did.
    has_title:
        Whether the extraction holds a title.
    """

    entry_id: EntryId
    outcome: Outcome
    is_strict_correct: bool
    decided_by: str
    has_title: bool

    @property
    def is_linked(self) -> bool:
        """Whether the entry has a link, right or wrong."""
        return self.outcome in (Outcome.CORRECT, Outcome.WRONG)


@dataclass
class Tally:
    """Counts of the outcomes of a group of entries."""

    n: int = 0
    correct: int = 0
    correct_strict: int = 0
    wrong: int = 0
    unlinked: int = 0
    error: int = 0

    def add(self, row: Row) -> None:
        """Count one row."""
        self.n += 1
        self.correct_strict += row.is_strict_correct
        match row.outcome:
            case Outcome.CORRECT:
                self.correct += 1
            case Outcome.WRONG:
                self.wrong += 1
            case Outcome.UNLINKED:
                self.unlinked += 1
            case Outcome.ERROR:
                self.error += 1
            case other:
                raise InvariantError(f"unknown outcome {other!r}")

    @property
    def links(self) -> int:
        """The number of entries with a link, right or wrong."""
        return self.correct + self.wrong


def percent(part: int, whole: int) -> float | None:
    """Return ``part`` of ``whole`` in percent, one decimal, or ``None``."""
    return None if whole == 0 else round(100.0 * part / whole, 1)


def tally_to_json(tally: Tally, *, presence: Presence) -> dict[str, Json]:
    """Return the counts and percentages of a tally as a JSON object.

    A present group reports ``correct``, ``wrong``, ``unlinked`` and
    ``error`` with the accuracy (correct over all), the strict accuracy, the
    resolution rate (linked over all) and the precision (correct over
    linked). An absent group reports ``links`` (all of them wrong),
    ``unlinked`` and ``error`` with the link rate (links over all).
    """
    if presence == Presence.ABSENT:
        return {
            "n": tally.n,
            "links": tally.links,
            "unlinked": tally.unlinked,
            "error": tally.error,
            "link_rate_pct": percent(tally.links, tally.n),
        }
    return {
        "n": tally.n,
        "correct": tally.correct,
        "correct_strict": tally.correct_strict,
        "wrong": tally.wrong,
        "unlinked": tally.unlinked,
        "error": tally.error,
        "accuracy_pct": percent(tally.correct, tally.n),
        "accuracy_strict_pct": percent(tally.correct_strict, tally.n),
        "resolution_rate_pct": percent(tally.links, tally.n),
        "precision_pct": percent(tally.correct, tally.links),
    }


# ---------------------------------------------------------------- reading


def read_expected(path: Path) -> dict[EntryId, WorkKey | None]:
    """Read ``expected.jsonl``: the gold work of each entry, ``None`` if absent.

    Raises
    ------
    InvariantError:
        If an entry appears twice.
    """
    expected: dict[EntryId, WorkKey | None] = {}
    for record in read_expected_records(path):
        entry_id, answer = record.entry_id, record.expected
        if entry_id in expected:
            raise InvariantError(f"{path}: entry {entry_id} appears twice")
        expected[entry_id] = (
            None
            if answer == GENERATE_UNLINKED
            else WorkKey(KeyScheme.OPENALEX, answer)
        )
    return expected


def get_labels(expected: Mapping[EntryId, WorkKey | None]) -> list[GoldLabel]:
    """Return the gold labels of the present entries."""
    return [GoldLabel(e, w) for e, w in expected.items() if w is not None]


def _check_presence(value: str, entry_id: EntryId, path: Path) -> None:
    """Check that the presence of an entry is a known one."""
    try:
        Presence(value)
    except ValueError:
        raise InvariantError(
            f"{path}: entry {entry_id} has unknown presence {value!r}"
        ) from None


def read_strata(path: Path) -> dict[EntryId, StrataRecord]:
    """Read ``strata.jsonl`` into the type, bin and presence of each entry.

    Raises
    ------
    InvariantError:
        If an entry appears twice or an axis is missing.
    """
    strata: dict[EntryId, StrataRecord] = {}
    for record in read_strata_records(path):
        entry_id = record.entry_id
        if entry_id in strata:
            raise InvariantError(f"{path}: entry {entry_id} appears twice")
        _check_presence(record.presence, entry_id, path)
        strata[entry_id] = record
    return strata


def read_twin_sources(path: Path) -> list[TwinSourceRecord]:
    """Read ``twins/sources.jsonl``."""
    return list(read_twin_source_records(path))


def read_assignments(paths: Iterable[Path]) -> dict[EntryId, str]:
    """Read the deciding step of every entry from ``steps.jsonl`` files.

    Returns
    -------
    dict[EntryId, str]:
        The step name of each entry, ``none`` for an entry that no step
        decided.

    Raises
    ------
    InvariantError:
        If an entry has two assignments.
    """
    steps: dict[EntryId, str] = {}
    for path in paths:
        for assignment in read_step_record(path)[1]:
            entry_id, step = assignment.entry_id, assignment.decided_by
            if entry_id in steps:
                raise InvariantError(f"entry {entry_id} has two step assignments")
            steps[entry_id] = NO_STEP if step is None else step
    return steps


# ---------------------------------------------------------------- scoring


def has_title(extraction: Extraction) -> bool:
    """Return whether the extraction holds a non-blank title."""
    return (
        extraction.status == ExtractStatus.OK
        and extraction.title is not None
        and bool(extraction.title.strip())
    )


def _index[R](
    records: Iterable[R], get_id: Callable[[R], EntryId], what: str
) -> dict[EntryId, R]:
    """Index records by entry id; a repeated id is an error."""
    indexed: dict[EntryId, R] = {}
    for record in records:
        entry_id = get_id(record)
        if entry_id in indexed:
            raise InvariantError(f"entry {entry_id} has two {what}")
        indexed[entry_id] = record
    return indexed


def _outcome(
    decision: Decision,
    judge: JudgeFunction | None,
    gold: WorkKey | None,
) -> tuple[Outcome, bool]:
    """Return the outcome and the strict correctness of one decision."""
    if decision.status == DecisionStatus.ERROR:
        return Outcome.ERROR, False
    if decision.work_id is None:
        return Outcome.UNLINKED, False
    if gold is None or judge is None:
        return Outcome.WRONG, False
    strict, version = judge(decision.entry_id, decision.work_id)
    return (Outcome.CORRECT if version else Outcome.WRONG), strict


def score_arm(
    entry_ids: Sequence[EntryId],
    expected: Mapping[EntryId, WorkKey | None],
    decisions: Sequence[Decision],
    assignments: Mapping[EntryId, str],
    extractions: Sequence[Extraction],
    judge: JudgeFunction,
) -> list[Row]:
    """Score every entry of one arm.

    Parameters
    ----------
    entry_ids:
        The entries to score; the output has one row for each, in this order.
    expected:
        The gold work of each entry, ``None`` for an absent one.
    decisions, assignments, extractions:
        The outputs of the chain run. Records of other entries are ignored,
        so the files of a larger run can be passed whole.
    judge:
        The scoring rule; called with the entry and the chosen work.

    Raises
    ------
    InvariantError:
        If an entry has no expected answer, no decision, no step assignment
        or no extraction, or a record appears twice.
    """
    wanted = set(entry_ids)
    by_decision = _index(
        (d for d in decisions if d.entry_id in wanted),
        lambda d: d.entry_id,
        "decisions",
    )
    by_extraction = _index(
        (x for x in extractions if x.entry_id in wanted),
        lambda x: x.entry_id,
        "extractions",
    )
    rows: list[Row] = []
    for entry_id in entry_ids:
        if entry_id not in expected:
            raise InvariantError(f"entry {entry_id} has no expected answer")
        for name, found in (
            ("decision", entry_id in by_decision),
            ("step assignment", entry_id in assignments),
            ("extraction", entry_id in by_extraction),
        ):
            if not found:
                raise InvariantError(f"entry {entry_id} has no {name}")
        outcome, strict = _outcome(by_decision[entry_id], judge, expected[entry_id])
        rows.append(
            Row(
                entry_id,
                outcome,
                strict,
                assignments[entry_id],
                has_title(by_extraction[entry_id]),
            )
        )
    return rows


def score_real(
    entry_ids: Sequence[EntryId],
    gold: Sequence[GoldLabel],
    decisions: Sequence[Decision],
    judge: JudgeFunction,
) -> dict[EntryId, Row]:
    """Score real references that only have decisions (the twins' sources).

    The step and the title are not known here and are set to ``none`` and
    ``False``. An entry without a gold label or a decision is an
    ``InvariantError``.
    """
    labels = {g.entry_id: g.work_id for g in gold}
    by_decision = _index(
        (d for d in decisions if d.entry_id in set(entry_ids)),
        lambda d: d.entry_id,
        "decisions",
    )
    rows: dict[EntryId, Row] = {}
    for entry_id in entry_ids:
        if entry_id not in labels:
            raise InvariantError(f"real entry {entry_id} has no gold label")
        if entry_id not in by_decision:
            raise InvariantError(f"real entry {entry_id} has no decision")
        outcome, strict = _outcome(by_decision[entry_id], judge, labels[entry_id])
        rows[entry_id] = Row(entry_id, outcome, strict, NO_STEP, False)
    return rows


# ---------------------------------------------------------------- tables


def _group(rows: Iterable[Row], key: Callable[[Row], str]) -> dict[str, Tally]:
    """Tally the rows by a key, in sorted key order."""
    tallies: defaultdict[str, Tally] = defaultdict(Tally)
    for row in rows:
        tallies[key(row)].add(row)
    return dict(sorted(tallies.items()))


def title_key(row: Row) -> str:
    """Return ``title`` or ``no_title`` for a row."""
    return WITH_TITLE if row.has_title else WITHOUT_TITLE


def breakdowns(
    rows: Sequence[Row], strata: Mapping[EntryId, StrataRecord], presence: Presence
) -> dict[str, Json]:
    """Count the rows of one presence by the groups the expectations name.

    Returns
    -------
    dict[str, Json]:
        For each dimension, the counts of each group (see ``tally_to_json``):
        ``overall``; ``type_bin`` (``<type>|<bin>``); ``step`` (the deciding
        step); ``title`` (extracted or not); ``step_title``
        (``<step>|<title>``); ``type_title`` (``<type>|<title>``).
    """
    selected = [r for r in rows if strata[r.entry_id].presence == presence]

    def type_of(r: Row) -> str:
        return strata[r.entry_id].type_class

    keys: dict[str, Callable[[Row], str]] = {
        "overall": lambda _row: "all",
        "type_bin": lambda r: f"{type_of(r)}|{strata[r.entry_id].bin}",
        "step": lambda r: r.decided_by,
        "title": title_key,
        "step_title": lambda r: f"{r.decided_by}|{title_key(r)}",
        "type_title": lambda r: f"{type_of(r)}|{title_key(r)}",
    }
    result: dict[str, Json] = {}
    for dimension, key in keys.items():
        groups: dict[str, Json] = {
            name: tally_to_json(tally, presence=presence)
            for name, tally in _group(selected, key).items()
        }
        result[dimension] = groups
    return result


def precision_figures(
    rows: Sequence[Row], strata: Mapping[EntryId, StrataRecord]
) -> dict[str, Json]:
    """Return the precision over all entries and over the present ones.

    Over all entries a link is right if it is a correct link of a present
    entry; every link of an absent entry is wrong. Over the present entries
    only the links of present entries count.
    """
    present = [r for r in rows if strata[r.entry_id].presence == Presence.PRESENT]
    absent = [r for r in rows if strata[r.entry_id].presence == Presence.ABSENT]
    correct = sum(r.outcome == Outcome.CORRECT for r in present)
    wrong_present = sum(r.outcome == Outcome.WRONG for r in present)
    links_absent = sum(r.is_linked for r in absent)
    all_links = correct + wrong_present + links_absent
    return {
        "all_entries": {
            "n": len(rows),
            "links": all_links,
            "correct": correct,
            "precision_pct": percent(correct, all_links),
        },
        "present_only": {
            "n": len(present),
            "links": correct + wrong_present,
            "correct": correct,
            "precision_pct": percent(correct, correct + wrong_present),
        },
    }


def paired_counts(
    first: Mapping[EntryId, bool], second: Mapping[EntryId, bool]
) -> dict[str, Json]:
    """Count how two flags per entry agree (the two sets must be equal).

    Returns
    -------
    dict[str, Json]:
        ``both``, ``only_first``, ``only_second`` and ``neither``.

    Raises
    ------
    InvariantError:
        If the two mappings do not hold the same entries.
    """
    if first.keys() != second.keys():
        raise InvariantError("the paired entries differ")
    both = sum(first[e] and second[e] for e in first)
    only_first = sum(first[e] and not second[e] for e in first)
    only_second = sum(second[e] and not first[e] for e in first)
    return {
        "n": len(first),
        "both": both,
        "only_first": only_first,
        "only_second": only_second,
        "neither": len(first) - both - only_first - only_second,
    }


def compare_arms(
    first: Sequence[Row], second: Sequence[Row], strata: Mapping[EntryId, StrataRecord]
) -> dict[str, Json]:
    """Compare two arms entry by entry.

    Present entries are compared by a correct link (version-aware and
    strict), absent entries by any link; each is counted overall and per
    type class.
    """
    one = {r.entry_id: r for r in first}
    two = {r.entry_id: r for r in second}
    if one.keys() != two.keys():
        raise InvariantError("the two arms do not score the same entries")

    def count(
        presence: Presence, flag: Callable[[Row], bool], type_class: str | None
    ) -> dict[str, Json]:
        ids = [
            e
            for e in one
            if strata[e].presence == presence
            and (type_class is None or strata[e].type_class == type_class)
        ]
        return paired_counts(
            {e: flag(one[e]) for e in ids}, {e: flag(two[e]) for e in ids}
        )

    flags: dict[str, tuple[Presence, Callable[[Row], bool]]] = {
        "present_version": (
            Presence.PRESENT,
            lambda r: r.outcome == Outcome.CORRECT,
        ),
        "present_strict": (Presence.PRESENT, lambda r: r.is_strict_correct),
        "absent_links": (Presence.ABSENT, lambda r: r.is_linked),
    }
    types = sorted({s.type_class for s in strata.values()})
    result: dict[str, Json] = {}
    for name, (presence, flag) in flags.items():
        result[name] = {
            "overall": count(presence, flag, None),
            "by_type": {t: count(presence, flag, t) for t in types},
        }
    return result


def split_unlabelled_pairs(
    sources: Sequence[TwinSourceRecord], real_labels: Iterable[GoldLabel]
) -> tuple[list[TwinSourceRecord], list[TwinSourceRecord]]:
    """Split the twin pairs into those with a gold label for the real entry.

    A pair whose real silver entry has no gold label cannot be compared, so
    it is left out as a pair: neither its twin nor its real entry counts.

    Returns
    -------
    tuple[list[TwinSourceRecord], list[TwinSourceRecord]]:
        The pairs to score and the excluded pairs, each in input order.
    """
    labelled = {g.entry_id for g in real_labels}
    kept = [s for s in sources if s.source_id in labelled]
    excluded = [s for s in sources if s.source_id not in labelled]
    return kept, excluded


def twin_figures(
    twin_rows: Sequence[Row],
    real_rows: Mapping[EntryId, Row],
    sources: Sequence[TwinSourceRecord],
    excluded: Sequence[TwinSourceRecord] = (),
) -> dict[str, Json]:
    """Pair each twin with its real source entry.

    ``excluded`` are the pairs left out (see ``split_unlabelled_pairs``). If
    there are any, they are counted and listed under ``excluded_pairs``.

    Returns
    -------
    dict[str, Json]:
        For the version-aware and the strict rule: the paired counts of
        correct links (``both``, ``only_first`` = only the twin,
        ``only_second`` = only the real entry, ``neither``), overall and per
        class, and the accuracy of each side in percent. With excluded
        pairs also ``excluded_pairs``: their number and the ids of twin and
        real entry of each (``<twin id> / <real id>``).

    Raises
    ------
    InvariantError:
        If a twin or a source has no row.
    """
    twins = {r.entry_id: r for r in twin_rows}
    for source in sources:
        if source.entry_id not in twins:
            raise InvariantError(f"twin {source.entry_id} has no row")
        if source.source_id not in real_rows:
            raise InvariantError(f"source {source.source_id} has no row")
    rules: dict[str, Callable[[Row], bool]] = {
        "version": lambda r: r.outcome == Outcome.CORRECT,
        "strict": lambda r: r.is_strict_correct,
    }
    classes = sorted({s.type_class for s in sources})
    result: dict[str, Json] = {}
    for rule, flag in rules.items():

        def figures(
            group: Sequence[TwinSourceRecord], flag: Callable[[Row], bool] = flag
        ) -> dict[str, Json]:
            twin_flags = {s.entry_id: flag(twins[s.entry_id]) for s in group}
            # The real side is keyed by the twin id so both maps share keys.
            real_flags = {s.entry_id: flag(real_rows[s.source_id]) for s in group}
            counts = paired_counts(twin_flags, real_flags)
            n = len(group)
            return {
                **counts,
                "twin_accuracy_pct": percent(sum(twin_flags.values()), n),
                "real_accuracy_pct": percent(sum(real_flags.values()), n),
            }

        result[rule] = {
            "overall": figures(sources),
            "by_class": {
                c: figures([s for s in sources if s.type_class == c]) for c in classes
            },
        }
    if excluded:
        result["excluded_pairs"] = {
            "n": len(excluded),
            "entry_ids": [f"{s.entry_id} / {s.source_id}" for s in excluded],
        }
    return result


@dataclass(frozen=True)
class ArmReport:
    """The figures of one arm, ready to write."""

    name: str
    figures: dict[str, Json] = field(default_factory=dict)


def report_arm(
    name: str,
    rows: Sequence[Row],
    strata: Mapping[EntryId, StrataRecord],
    twins: dict[str, Json] | None = None,
) -> ArmReport:
    """Collect all figures of one arm: present, absent, precision, twins."""
    figures: dict[str, Json] = {
        "present": breakdowns(rows, strata, Presence.PRESENT),
        "absent": breakdowns(rows, strata, Presence.ABSENT),
        "precision": precision_figures(rows, strata),
    }
    if twins is not None:
        figures["twins"] = twins
    return ArmReport(name, figures)
