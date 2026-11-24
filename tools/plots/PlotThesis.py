"""Render the figures of the thesis from committed run records (by-hand tool).

The tool holds its own logic and imports no other tool. It reads files that
are committed under ``runs/`` and recomputes nothing: every number it draws is
a number of those files.

``audit`` reads the four files of ``runs/2026-09-24-preliminary-error-audit``,
recomputes the table of the error audit with the rule of that record's README
and draws it as stacked bars of correct, incorrect and uncertain.

``index-build`` reads the ``phases.json`` of
``runs/2026-10-18-index-build-v7`` and draws the phases of the full index
build to scale in one bar.

``latency`` reads the run files of ``runs/2026-10-18-runtime-latency-v7``
(``out-idle``, one process, one worker, the idle measurement) and draws the
per-reference compute time of each retrieval step on dev207: retrieve, decide
and export, over the references the step executed. The marker is the median,
the line spans the 10th to the 90th percentile, on a log axis. Extraction is
not timed in that record and so not drawn.

``outcomes`` reads the ``metrics-*.json`` files of
``runs/2026-10-18-dev207-final/evaluation`` and draws, for the released links
and four configurations on dev207, one stacked bar of correct (version-aware,
with the gold alias map), wrong, not linked and error references.

``realuse`` reads the ``metrics.json`` of ``runs/2026-11-18-dropin`` and the
``scores-*.json`` of ``runs/2026-11-18-silver-released`` and draws, in the style
of ``outcomes``, citematch in real use beside the two unarXive releases.

``extractors`` reads the entries, the decisions and the ``steps.jsonl`` of the
production chain of each extractor under ``runs/2026-10-18-dev207-final`` and
draws, per extractor, one stacked bar: the correct links split by the step that
decided them (``decided_by``), then wrong, not linked and
error. Which links are correct is not stored per entry, so it is scored again
with the scoring code of ``Evaluate.py`` (version-aware, gold alias map); the
totals are the ones of the ``metrics-*-chain.json`` files. Options draw the
same figure for another record: ``--bar LABEL=DIR`` names the pipeline
directory of each bar, ``--split`` the split directory of the chunks,
``--labelled-only`` keeps only the entries with a gold label (the kept
positives of the silver set), ``--no-alias-map`` scores without the alias
map, ``--thesis-names`` writes the segment names of the thesis, and
``--axis-label`` and ``--min-label`` set the axis label and the narrowest
segment that is labelled inside.

The fills are colours of the seaborn "crest" palette with hatches, so the
figures read in black and white. Matplotlib is imported lazily
(``uv sync --group plots``).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

from citematch.core.contracts import DecisionStatus, InvariantError
from citematch.evaluation.palette import crest
from citematch.evaluation.plotting import SegmentLabel, label_segments, load_pyplot
from citematch.evaluation.scoring import (
    build_judge,
    read_alias_map,
    read_scoring_buckets,
    score,
)
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_labels,
    read_step_record,
    read_version_classes,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from matplotlib.text import Text

CREST = tuple(crest(5))

AUDIT_VERDICTS = ("correct", "incorrect", "uncertain")
AUDIT_FILL = (CREST[4], CREST[0], CREST[2])
AUDIT_HATCH = ("", "/////", "xx")
CORRECT_SIMILARITY = 0.8
INCORRECT_SIMILARITY = 0.4
IDENTIFIER_FILE = "audit_identifier_resolution_2022provisional.jsonl"
METADATA_FILE = "audit_metadata_recovery_2022provisional.jsonl"

# Font size of the latency figure, readable at the printed width.
FONT_SIZE = 11
# Font size of the latency figure at text width (5.9 in).
LATENCY_FONT_SIZE = 9
# Font size of the labels of the index build figure.
INDEX_FONT_SIZE = 8
# The rows of the latency figure, top to bottom: the retrieval steps in chain
# order, with colour and marker. The run files of the idle measurement are
# read from this directory of the record, for this extractor and layer; the
# layer ``compute_total`` adds retrieve, decide and export.
LATENCY_STEPS = (
    ("exact_title", CREST[0], "s"),
    ("title_bm25", CREST[2], "^"),
    ("biblio", CREST[4], "o"),
)
# The names of the steps in the thesis, drawn on the ticks of the latency figure.
LATENCY_NAMES = {
    "exact_title": "exact-title step",
    "title_bm25": "BM25 title step",
    "biblio": "metadata step",
}
LATENCY_DIRECTORY = "out-idle"
LATENCY_EXTRACTOR = "gemma"
LATENCY_LAYER = "compute_total"
# The labelled ticks of the log axis of the latency figure, in seconds.
LATENCY_TICKS = (
    (1e-4, "100 µs"),
    (1e-3, "1 ms"),
    (1e-2, "10 ms"),
    (1e-1, "100 ms"),
    (1.0, "1 s"),
    (10.0, "10 s"),
)
# The bars of the outcomes figure, top to bottom: the label and the stem of the
# metrics file of the record ``runs/2026-10-18-dev207-final/evaluation``.
OUTCOME_BARS = (
    ("unarXive released links", "released-mapped"),
    ("exact-title step alone", "gemma-exact_title"),
    ("BM25 title step alone", "gemma-title_bm25"),
    ("metadata step alone", "gemma-biblio"),
    ("full chain", "gemma-chain"),
)
# The segments of a bar, left to right, with fill and hatch. Not
# linked is the decision status ``no_match``, with the entries lacking a decision.
OUTCOME_SEGMENTS = (
    ("correct", CREST[4], ""),
    ("wrong link", CREST[0], "/////"),
    ("unlinked", CREST[2], "xx"),
    ("error", "0.55", ".."),
)
# The bars of the real-use figure, top to bottom: the label and the score file
# of the released record (None: the drop-in run's own ``metrics.json``).
REALUSE_BARS = (
    ("citematch", None),
    ("unarXive 2024 release", "scores-combined.json"),
    ("unarXive 2022 release", "scores-unarxive2022.json"),
)
REALUSE_SPLIT = "dev207"
# The splits and systems of the headline matching figure, top to bottom.
MATCHING_SPLITS = ("test89", "dev207")
MATCHING_SYSTEMS = (
    ("citematch", "citematch"),
    ("unarXive 2022", "released"),
)
MATCHING_SCORES = "scores-unarxive2022.json"
MATCHING_MIN_SHARE = 5.0
# The bars of the extractors figure, top to bottom: the label and the directory
# of the extractor under ``pipeline/`` of the record.
EXTRACTOR_BARS = (
    ("Gemma (default extractor)", "gemma"),
    ("Llama", "llama"),
    ("GROBID", "grobid"),
)
EXTRACTOR_CHAIN = "chain_exact_title+title_bm25+biblio"
EXTRACTOR_STEPS = ("exact_title", "title_bm25", "biblio")
EXTRACTOR_SPLIT = "dev207"
# The segments of an extractor bar, left to right, with fill and hatch: the
# correct links per deciding step, then the other outcomes.
EXTRACTOR_SEGMENTS = (
    ("correct, exact_title", CREST[4], ""),
    ("correct, title_bm25", CREST[3], "\\\\"),
    ("correct, biblio", CREST[1], "||"),
    ("wrong", CREST[0], "/////"),
    ("not linked", CREST[2], "xx"),
    ("error", "0.55", ".."),
)
# The same segments under the names of the thesis.
EXTRACTOR_SEGMENTS_THESIS = (
    ("correct, exact-title step", CREST[4], ""),
    ("correct, BM25 title step", CREST[3], "\\\\"),
    ("correct, metadata step", CREST[1], "||"),
    ("wrong link", CREST[0], "/////"),
    ("unlinked", CREST[2], "xx"),
    ("error", "0.55", ".."),
)
EXTRACTOR_AXIS_LABEL = "references of dev207"
ROOT = Path(__file__).parents[2]
GOLD_LABELS = ROOT / "data/dev207/gold/labels.jsonl"
GOLD_CLASSES = ROOT / "data/dev207/gold/version_classes.jsonl"
GOLD_ALIAS_MAP = ROOT / "runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv"
# A segment with fewer references than this is labelled above its bar even if
# its number would fit; an error segment is labelled at the right end of its
# bar instead.
OUTCOME_MIN_LABEL = 5
# Kept for old commands: the height of an outside label now follows the bars.
OUTCOME_LABEL_OFFSET = 13.0
# The height of one bar row of the stacked bar figures in inches, and the share
# of the row that the bar takes; the label of a narrow segment sits in the gap.
BAR_ROW_INCHES = 0.46
BAR_HEIGHT = 0.5
# The top of the y axis above the first bar centre, in rows: room for the
# outside labels of the first bar below the frame.
BARS_TOP = -0.8


class AccuracyBlock(TypedDict):
    """A recorded accuracy; only its value is read."""

    value: float


class Metrics(TypedDict):
    """The counts and the accuracy of a ``metrics-<stem>.json`` file."""

    n: int
    n_ok: int
    n_no_match: int
    n_missing: int
    n_error: int
    n_abstain: NotRequired[int]
    accuracy_version_aware: AccuracyBlock


class AuditWorkingRow(TypedDict):
    """A row of the working file of the audit: the outcome of one entry."""

    audit_key: str
    pipeline_outcome: str


class AuditEvidenceRow(TypedDict):
    """A row of the evidence file of the audit: the check of a resolved link."""

    audit_key: str
    pipeline_title_similarity: float | None
    pipeline_author_match: bool | None


class AuditIdentifierRow(TypedDict):
    """A row of the audit of the identifier resolution."""

    audit_key: str
    review_reasons: list[str]
    id_vs_citation_title_similarity: float | None
    id_vs_citation_author_match: bool | None


class AuditMetadataRow(TypedDict):
    """A row of the audit of the metadata recovery."""

    audit_key: str
    best_candidate_title_similarity: float | None
    best_candidate_author_match: bool | None


class RuntimeRecord(TypedDict):
    """A row of a run file of the runtime record.

    Only the rows of kind ``measurement`` have the other fields.
    """

    kind: str
    run_id: NotRequired[str]
    n_workers: NotRequired[int]
    extractor: NotRequired[str]
    retriever: NotRequired[str]
    layer: NotRequired[str]
    status: NotRequired[str]
    seconds: NotRequired[float]


class Phase(TypedDict):
    """One phase of the index build as recorded in ``phases.json``."""

    name: str
    seconds: float
    exact: bool


class Phases(TypedDict):
    """The part of ``phases.json`` that the figure reads."""

    phases: list[Phase]


@dataclass(frozen=True)
class OutcomeBar:
    """The outcomes of one configuration on dev207, as drawn in the figure."""

    label: str
    correct: int
    wrong: int
    not_linked: int
    error: int


@dataclass(frozen=True)
class ExtractorBar:
    """The outcomes of one extractor's production chain, as drawn."""

    label: str
    correct_by_step: tuple[int, ...]
    wrong: int
    not_linked: int
    error: int

    def counts(self) -> tuple[int, ...]:
        """Return the counts in the order of ``EXTRACTOR_SEGMENTS``."""
        return (*self.correct_by_step, self.wrong, self.not_linked, self.error)


@dataclass(frozen=True)
class LatencyRow:
    """The per-reference latency of one step, as drawn in the latency figure."""

    label: str
    colour: str
    marker: str
    n_workers: int
    n: int
    median: float
    p10: float
    p90: float


def outcome_bar(record: Path, label: str, stem: str) -> OutcomeBar:
    """Return the outcomes of one configuration from its metrics file.

    Correct is the version-aware count of the metrics file (scored with the
    gold alias map by the record), wrong is a link that is not correct, and
    not linked is ``no_match`` and missing entries (older records
    also count their ``abstain`` entries).

    Parameters
    ----------
    record:
        The record ``runs/2026-10-18-dev207-final``.
    label:
        The label of the bar.
    stem:
        The stem of the file ``evaluation/metrics-<stem>.json`` of the record.

    Returns
    -------
    OutcomeBar:
        The bar of the configuration.

    Raises
    ------
    InvariantError:
        If the four counts do not add up to the entries of the configuration.
    """
    metrics: Metrics = json.loads(
        (record / "evaluation" / f"metrics-{stem}.json").read_text()
    )
    total = metrics["n"]
    correct = round(metrics["accuracy_version_aware"]["value"] * total)
    bar = OutcomeBar(
        label,
        correct,
        metrics["n_ok"] - correct,
        metrics["n_no_match"]
        + metrics.get("n_abstain", 0)  # records of before 2026-10-18
        + metrics["n_missing"],
        metrics["n_error"],
    )
    if min(bar.wrong, bar.not_linked) < 0 or (
        bar.correct + bar.wrong + bar.not_linked + bar.error != total
    ):
        raise InvariantError(f"{stem}: the counts do not add up to {total}")
    return bar


def realuse_bars(dropin: Path, released: Path) -> list[OutcomeBar]:
    """Return the bars of the real-use figure from the two committed records.

    The citematch bar is the ``metrics.json`` of the drop-in run, the two
    release bars are the ``released`` block of the ``scores-*.json`` of the
    released-links record.

    Parameters
    ----------
    dropin:
        The record ``runs/2026-11-18-dropin``.
    released:
        The record ``runs/2026-11-18-silver-released``.

    Returns
    -------
    list[OutcomeBar]:
        One bar per entry of ``REALUSE_BARS``, without errors.

    Raises
    ------
    InvariantError:
        If the counts of a bar do not add up to the entries of dev207.
    """
    bars = []
    for label, scores in REALUSE_BARS:
        if scores is None:
            metrics: Metrics = json.loads(
                (dropin / "evaluation" / REALUSE_SPLIT / "metrics.json").read_text()
            )
            total = metrics["n"]
            correct = round(metrics["accuracy_version_aware"]["value"] * total)
            bar = OutcomeBar(
                label,
                correct,
                metrics["n_ok"] - correct,
                metrics["n_no_match"] + metrics["n_missing"],
                metrics["n_error"],
            )
        else:
            record = json.loads(
                (released / "evaluation" / REALUSE_SPLIT / scores).read_text()
            )
            block = record["scores"]["all"]
            total = block["n"]
            counts = block["released"]
            bar = OutcomeBar(
                label, counts["correct"], counts["wrong"], counts["unlinked"], 0
            )
        if bar.correct + bar.wrong + bar.not_linked + bar.error != total:
            raise InvariantError(f"{label}: the counts do not add up to {total}")
        bars.append(bar)
    return bars


@dataclass(frozen=True)
class MatchingGroup:
    """One dataset group in the 100 %-stacked headline matching figure."""

    header: str
    bars: tuple[OutcomeBar, ...]


def matching_groups(released: Path) -> list[MatchingGroup]:
    """Return the test89 and dev207 groups against the unarXive 2022 links."""
    groups: list[MatchingGroup] = []
    for split in MATCHING_SPLITS:
        record = json.loads(
            (released / "evaluation" / split / MATCHING_SCORES).read_text()
        )
        block = record["scores"]["all"]
        total = int(block["n"])
        bars: list[OutcomeBar] = []
        for label, key in MATCHING_SYSTEMS:
            counts = block[key]
            bar = OutcomeBar(
                label,
                int(counts["correct"]),
                int(counts["wrong"]),
                int(counts["unlinked"]),
                0,
            )
            if bar.correct + bar.wrong + bar.not_linked != total:
                raise InvariantError(
                    f"{split} {label}: counts do not add up to {total}"
                )
            bars.append(bar)
        groups.append(MatchingGroup(f"{split} (n = {total})", tuple(bars)))
    return groups


def outcome_bars(record: Path) -> list[OutcomeBar]:
    """Return the outcomes of every configuration of ``OUTCOME_BARS``.

    Parameters
    ----------
    record:
        The record ``runs/2026-10-18-dev207-final``.

    Returns
    -------
    list[OutcomeBar]:
        One bar per configuration, in the order of ``OUTCOME_BARS``.
    """
    return [outcome_bar(record, label, stem) for label, stem in OUTCOME_BARS]


def extractor_bars(
    record: Path,
    labels: Path,
    classes: Path,
    alias_map: Path | None,
    version_groups: Path | None = None,
    bars: Sequence[tuple[str, Path]] | None = None,
    split: str = EXTRACTOR_SPLIT,
    labelled_only: bool = False,
) -> list[ExtractorBar]:
    """Return the production-chain outcomes of every extractor.

    A link is correct if the version-aware scoring of ``Evaluate.py`` says so
    (gold alias map, buckets of the record). It is counted for the step that
    decided it, as ``decided_by`` of the ``steps.jsonl`` of the chain. Wrong is
    any other link, not linked is ``no_match``.

    Parameters
    ----------
    record:
        The record whose ``evaluation/buckets.jsonl`` scores the links, by
        default ``runs/2026-10-18-dev207-final``.
    labels, classes, alias_map:
        The gold labels, the version classes and the gold alias map of the
        record's evaluation; without an alias map the scoring uses none.
    version_groups:
        Optional version groups of ``BuildIdentityBuckets.py``; without them
        the scoring is unchanged. Buckets with a sidecar of the same-version
        rule require them (see ``read_scoring_buckets``), and their SHA-256
        is printed.
    bars:
        The label and the pipeline directory of each bar, top to bottom.
        Without them the bars are ``EXTRACTOR_BARS`` under ``pipeline/`` of
        the record.
    split:
        The split directory of the chunks below ``prep/<year>/`` and the
        chain's ``<year>/``.
    labelled_only:
        If True, only the entries with a gold label and their decisions are
        counted; otherwise every entry must have a label.

    Returns
    -------
    list[ExtractorBar]:
        One bar per extractor, in the order of ``bars``.

    Raises
    ------
    InvariantError:
        If a correct link has no deciding step among ``EXTRACTOR_STEPS``, or
        the buckets of the record need version groups that are missing or
        do not match them.
    """
    scoring = read_scoring_buckets(
        record / "evaluation" / "buckets.jsonl", version_groups
    )
    if scoring.version_groups_sha256 is not None:
        print(f"version_groups_sha256: {scoring.version_groups_sha256}")
    gold = read_labels(labels)
    judge = build_judge(
        gold,
        read_version_classes(classes),
        scoring,
        read_alias_map(alias_map) if alias_map is not None else None,
    )
    labelled = {label.entry_id for label in gold}
    if bars is None:
        bars = [(label, record / "pipeline" / name) for label, name in EXTRACTOR_BARS]
    result = []
    for label, root in bars:
        entries = [
            entry
            for path in sorted(root.glob(f"prep/*/{split}/entries.jsonl"))
            for entry in read_bib_entries(path)
            if not labelled_only or entry.entry_id in labelled
        ]
        chain = root / EXTRACTOR_CHAIN
        decisions = [
            decision
            for path in sorted(chain.glob(f"*/{split}/decisions.jsonl"))
            for decision in read_decisions(path)
            if not labelled_only or decision.entry_id in labelled
        ]
        decided_by = {
            str(assignment.entry_id): assignment.decided_by
            for path in sorted(chain.glob(f"*/{split}/steps.jsonl"))
            for assignment in read_step_record(path)[1]
        }
        correct = {
            str(row.entry_id)
            for row in score(entries, decisions, judge)
            if row.is_version_correct
        }
        by_step: Counter[str] = Counter()
        wrong = not_linked = error = 0
        for decision in decisions:
            entry_id = str(decision.entry_id)
            if decision.status is DecisionStatus.ERROR:
                error += 1
            elif decision.status is not DecisionStatus.OK:
                not_linked += 1
            elif entry_id in correct:
                step = decided_by.get(entry_id)
                if step not in EXTRACTOR_STEPS:
                    raise InvariantError(f"{label}: {entry_id} decided by {step}")
                by_step[step] += 1
            else:
                wrong += 1
        result.append(
            ExtractorBar(
                label,
                tuple(by_step[step] for step in EXTRACTOR_STEPS),
                wrong,
                not_linked,
                error,
            )
        )
    return result


def read_jsonl[R](path: Path, shape: type[R]) -> list[R]:
    """Read a JSONL file into a list of records of the shape ``shape``.

    The shape is a ``TypedDict`` that names the fields the caller reads; the
    rows are not validated against it.
    """
    rows: list[R] = [json.loads(line) for line in path.read_text().splitlines()]
    return rows


def audit_verdict(similarity: float | None, author_match: bool | None) -> str:
    """Apply the audit rule: correct, incorrect or uncertain.

    Correct needs a similarity of at least 0.8 and an author match, incorrect
    a similarity below 0.4 and no author match. A missing similarity is
    uncertain.
    """
    if similarity is None:
        return "uncertain"
    if similarity >= CORRECT_SIMILARITY and author_match:
        return "correct"
    if similarity < INCORRECT_SIMILARITY and not author_match:
        return "incorrect"
    return "uncertain"


def audit_table(record: Path) -> dict[str, dict[str, int]]:
    """Recompute the counts of the error audit from the files of the record.

    Returns
    -------
    dict[str, dict[str, int]]:
        Per group (resolved, three unresolved groups and all unresolved) the
        number of correct, incorrect and uncertain entries.

    Raises
    ------
    ValueError:
        If the unresolved groups overlap or do not cover the unresolved
        entries.
    """
    outcome = {
        r["audit_key"]: r["pipeline_outcome"]
        for r in read_jsonl(
            record / "audit_working_2022provisional.jsonl", AuditWorkingRow
        )
    }
    groups: dict[str, Counter[str]] = {
        name: Counter() for name in ("resolved", "identifier", "metadata", "no title")
    }
    evidence = read_jsonl(
        record / "audit_evidence_2022provisional.jsonl", AuditEvidenceRow
    )
    for row in evidence:
        if outcome[row["audit_key"]] == "resolved":
            verdict = audit_verdict(
                row["pipeline_title_similarity"], row["pipeline_author_match"]
            )
            groups["resolved"][verdict] += 1
    identifier = {
        r["audit_key"]: audit_verdict(
            r["id_vs_citation_title_similarity"], r["id_vs_citation_author_match"]
        )
        for r in read_jsonl(record / IDENTIFIER_FILE, AuditIdentifierRow)
        if "unresolved" in r["review_reasons"]
    }
    metadata = {
        r["audit_key"]: audit_verdict(
            r["best_candidate_title_similarity"], r["best_candidate_author_match"]
        )
        for r in read_jsonl(record / METADATA_FILE, AuditMetadataRow)
    }
    unresolved = {k for k, v in outcome.items() if v == "unresolved"}
    if (
        identifier.keys() & metadata.keys()
        or not (identifier.keys() | metadata.keys()) <= unresolved
    ):
        raise ValueError("the unresolved groups overlap or leave the unresolved")
    groups["identifier"].update(identifier.values())
    groups["metadata"].update(metadata.values())
    groups["no title"]["uncertain"] = len(
        unresolved - identifier.keys() - metadata.keys()
    )
    table = {n: {v: c[v] for v in AUDIT_VERDICTS} for n, c in groups.items()}
    table["unresolved"] = {
        v: sum(table[n][v] for n in ("identifier", "metadata", "no title"))
        for v in AUDIT_VERDICTS
    }
    return table


def ok_seconds(
    directory: Path, extractor: str, retriever: str, layer: str
) -> tuple[list[float], int]:
    """Return the seconds of one step of one run and its worker count.

    Only the measurements with status ``ok`` count: a skipped step took no
    time, a failed extraction has no duration, and the cold first query of a
    worker is not a measurement of the warm index.

    Parameters
    ----------
    directory:
        A directory of run files of the runtime record, such as ``out-grid``.
    extractor, retriever, layer:
        The labels of the measurement records to read.

    Returns
    -------
    seconds: list[float]
        The duration of the step per measured reference.
    n_workers: int
        The number of workers of the run.

    Raises
    ------
    InvariantError:
        If the measurements do not come from exactly one run.
    """
    measurements = [
        measurement
        for path in sorted(directory.glob("*.jsonl"))
        for measurement in read_jsonl(path, RuntimeRecord)
        if measurement["kind"] == "measurement"
        and measurement["extractor"] == extractor
        and measurement["retriever"] == retriever
        and measurement["layer"] == layer
        and measurement["status"] == "ok"
    ]
    runs = {(m["run_id"], m["n_workers"]) for m in measurements}
    if len(runs) != 1:
        raise InvariantError(
            f"{extractor} {retriever} {layer}: expected one run, found {sorted(runs)}"
        )
    ((_, n_workers),) = runs
    return [float(m["seconds"]) for m in measurements], int(n_workers)


def latency_rows(
    record: Path, directory: Path | None = None, series: str | None = None
) -> list[LatencyRow]:
    """Return the per-reference latency of every step of ``LATENCY_STEPS``.

    Only the measurements with status ``ok`` count: a step skips the
    references it has nothing to do for (no usable title, no volume and page)
    and a skipped step took no time.

    Parameters
    ----------
    record:
        The runtime record ``runs/2026-10-18-runtime-latency-v7``.
    directory:
        The directory of the run files; by default ``LATENCY_DIRECTORY`` of
        ``record``.
    series:
        If given, appended to the label of every row, ``"step, series"``.

    Returns
    -------
    list[LatencyRow]:
        One row per step, in the order of ``LATENCY_STEPS``, with the median
        and the 10th and 90th percentiles in seconds.

    Raises
    ------
    InvariantError:
        If the measurements of a step do not come from exactly one run.
    """
    rows = []
    for step, colour, marker in LATENCY_STEPS:
        seconds, n_workers = ok_seconds(
            directory or record / LATENCY_DIRECTORY,
            LATENCY_EXTRACTOR,
            step,
            LATENCY_LAYER,
        )
        deciles = statistics.quantiles(seconds, n=10, method="inclusive")
        name = LATENCY_NAMES[step]
        rows.append(
            LatencyRow(
                name if series is None else f"{name}, {series}",
                colour,
                marker,
                n_workers,
                len(seconds),
                statistics.median(seconds),
                deciles[0],
                deciles[-1],
            )
        )
    return rows


def latency_series(record: Path, series: Sequence[str] | None) -> list[LatencyRow]:
    """Return the rows of the latency figure: one idle record or several series.

    Parameters
    ----------
    record:
        The runtime record, used if ``series`` is empty.
    series:
        Entries ``LABEL=DIR``; the rows are ordered by step, then by series.
    """
    if not series:
        return latency_rows(record)
    per_series = []
    for entry in series:
        label, _, directory = entry.partition("=")
        per_series.append(latency_rows(record, Path(directory), label))
    return [rows[i] for i in range(len(LATENCY_STEPS)) for rows in per_series]


def format_latency(seconds: float) -> str:
    """Return a latency with two significant digits in µs, ms or s."""
    rounded = float(f"{seconds:.2g}")
    scale, unit = next(
        (
            (scale, unit)
            for scale, unit in ((1.0, "s"), (1e-3, "ms"))
            if rounded >= scale
        ),
        (1e-6, "µs"),
    )
    value = rounded / scale
    return f"{value:.1f} {unit}" if value < 10 else f"{value:.0f} {unit}"


def format_duration(seconds: float) -> str:
    """Return a duration as hours and minutes, or as seconds below two minutes."""
    if seconds < 120:
        return f"{seconds:.0f} s"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min"


def index_build_figure(
    phases: Sequence[Phase],
) -> tuple[Figure, list[tuple[str, Text]]]:
    """Return the figure of the build phases and the label of each phase.

    One bar is drawn to scale with no legend. A phase whose label fits into
    its slice is labelled inside; every other phase gets an arrow from above
    or below, alternating, so the labels do not overlap. The total is written
    at the end of the bar.

    Returns
    -------
    figure: Figure
        The drawn figure.
    labels: list[tuple[str, Text]]
        The phase name and its label, in phase order.
    """
    plt = load_pyplot()
    from matplotlib import text as mpl_text

    fills = (CREST[0], CREST[4], CREST[1], "white", CREST[2], CREST[3])
    hatches = ("", "", "///", "", "xx", "..")
    fig, ax = plt.subplots(figsize=(6.4, 2.3))
    renderer = fig.canvas.get_renderer()
    total = sum(float(p["seconds"]) for p in phases) / 3600
    ax.set_xlim(0, total)
    ax.set_ylim(-1.5, 1.5)
    start = 0.0
    labels: list[tuple[str, Text]] = []
    placed: list[tuple[bool, int, float, float]] = []
    for number, phase in enumerate(phases):
        seconds = float(phase["seconds"])
        hours = seconds / 3600
        ax.barh(
            0,
            hours,
            left=start,
            height=0.8,
            color=fills[number % len(fills)],
            edgecolor="black",
            hatch=hatches[number % len(hatches)],
        )
        # The name without its parenthesis: the labels stay short and alike.
        name = re.sub(r" \(.*\)$", "", str(phase["name"]))
        duration = format_duration(seconds)
        centre = start + hours / 2
        inside = None
        for text in (
            f"{name},\n{duration}",
            f"{name.replace(' ', chr(10), 1)},\n{duration}",
        ):
            inside = ax.text(
                centre,
                0,
                text,
                ha="center",
                va="center",
                fontsize=INDEX_FONT_SIZE,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
            )
            box = inside.get_window_extent(renderer)
            box = box.transformed(ax.transData.inverted())
            if box.width <= hours * 0.95:
                break
            inside.remove()
            inside = None
        if inside is None:
            above = len(placed) % 2 == 1
            inside = ax.annotate(
                f"{name},\n{duration}",
                xy=(centre, 0.4 if above else -0.4),
                xytext=(centre, 0.95 if above else -0.95),
                ha="right",
                va="bottom" if above else "top",
                fontsize=INDEX_FONT_SIZE,
                arrowprops={
                    "arrowstyle": "->",
                    "relpos": (1.0, 0.0 if above else 1.0),
                    "shrinkA": 1,
                    "shrinkB": 0,
                },
            )
            # Move the label one level out while it meets one on its side.
            fig.canvas.draw()
            box = mpl_text.Text.get_window_extent(inside, renderer)
            box = box.transformed(ax.transData.inverted())
            gap = 0.02 * total
            level = 0
            while any(
                a == above and lv == level and box.x0 < x1 + gap and x0 < box.x1 + gap
                for a, lv, x0, x1 in placed
            ):
                level += 1
                inside.xyann = (centre, (0.95 + 0.45 * level) * (1 if above else -1))
            placed.append((above, level, box.x0, box.x1))
        labels.append((name, inside))
        start += hours
    ax.text(
        total,
        0,
        f"  total {format_duration(total * 3600)}",
        ha="left",
        va="center",
        fontsize=INDEX_FONT_SIZE,
        clip_on=False,
    )
    ax.set_yticks([])
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("elapsed time (h)")
    return fig, labels


def draw_index_build(phases: Sequence[Phase], out: Path) -> None:
    """Draw the build phases as one bar to scale and save it."""
    fig, _ = index_build_figure(phases)
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    load_pyplot().close(fig)


def draw_audit(table: Mapping[str, Mapping[str, int]], out: Path) -> None:
    """Draw the audit table as stacked horizontal bars and save a PDF."""
    plt = load_pyplot()
    from matplotlib.patches import Patch

    names = ("resolved", "unresolved", "identifier", "metadata", "no title")
    labels = (
        "resolved links",
        "unresolved",
        "  identifier present",
        "  metadata recovery",
        "  no title",
    )
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    left = [0] * len(names)
    for verdict, fill, hatch in zip(
        AUDIT_VERDICTS, AUDIT_FILL, AUDIT_HATCH, strict=True
    ):
        counts = [table[n][verdict] for n in names]
        ax.barh(
            range(len(names)),
            counts,
            left=left,
            color=fill,
            edgecolor="black",
            linewidth=0.5,
            hatch=hatch,
        )
        left = [a + b for a, b in zip(left, counts, strict=True)]
    ax.set_yticks(
        range(len(names)),
        [f"{lab} ({n})" for lab, n in zip(labels, left, strict=True)],
    )
    ax.invert_yaxis()
    ax.set_xlabel("references")
    ax.legend(
        [
            Patch(facecolor=f, edgecolor="black", hatch=h)
            for f, h in zip(AUDIT_FILL, AUDIT_HATCH, strict=True)
        ],
        AUDIT_VERDICTS,
        loc="upper center",
        bbox_to_anchor=(0.4, -0.25),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def draw_latency(rows: Sequence[LatencyRow], out: Path) -> None:
    """Draw the per-reference latency of every step as a dot plot and save a PDF.

    Each row shows the median as a marker and the range from the 10th to the
    90th percentile as a line, on a log axis with labelled units; the median
    is written at the right end of the range, and the number of references
    the step executed is part of the row label.

    Parameters
    ----------
    rows:
        The rows of ``latency_rows``, drawn from top to bottom.
    out:
        The PDF to write.
    """
    plt = load_pyplot()

    with plt.rc_context({"font.size": LATENCY_FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(5.4, 0.32 * len(rows) + 0.75))
        for position, row in enumerate(rows):
            ax.plot([row.p10, row.p90], [position] * 2, color=row.colour, linewidth=1.6)
            ax.plot(
                [row.p10, row.p90],
                [position] * 2,
                linestyle="",
                marker="|",
                markersize=8,
                color=row.colour,
            )
            ax.plot(
                row.median,
                position,
                marker=row.marker,
                markersize=8,
                color=row.colour,
                markeredgecolor="black",
                markeredgewidth=0.6,
            )
            ax.annotate(
                format_latency(row.median),
                (row.p90, position),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=LATENCY_FONT_SIZE - 1,
            )
        ax.set_xscale("log")
        ax.set_xticks([tick for tick, _ in LATENCY_TICKS])
        ax.set_xticklabels([label for _, label in LATENCY_TICKS])
        ax.minorticks_off()
        ax.set_xlim(5e-5, 60)
        ax.set_yticks(range(len(rows)), [f"{row.label}\n(n = {row.n})" for row in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.grid(axis="x", linewidth=0.4, color="0.85")
        ax.set_xlabel("latency per reference (median, 10th to 90th percentile)")
        fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)


def segments_drawn(
    segments: Sequence[tuple[str, str, str]], counts: Sequence[Sequence[int]]
) -> list[int]:
    """Return the indices of the segments to draw, without an unused error.

    Parameters
    ----------
    segments:
        ``OUTCOME_SEGMENTS`` or ``EXTRACTOR_SEGMENTS``; the last is the error.
    counts:
        The counts of every bar, in the order of ``segments``.
    """
    last = len(segments) - 1
    return [
        index
        for index in range(len(segments))
        if index != last or any(row[last] for row in counts)
    ]


def draw_outcomes(
    bars: Sequence[OutcomeBar],
    out: Path,
    width: float = 7.2,
    font: int = FONT_SIZE,
    number_font: int | None = None,
) -> None:
    """Draw the outcome of every configuration as a stacked bar and save a PDF.

    A count is written inside its segment if it fits there; otherwise it is
    written above the bar with an arrow (``label_segments``). An error
    segment is annotated at the right end of its bar.

    Parameters
    ----------
    bars:
        The bars of ``outcome_bars``, drawn from top to bottom.
    out:
        The PDF to write.
    width:
        The width of the figure in inches before the tight crop.
    font:
        The base font size in points: counts inside the bars are one point
        larger, annotations one point smaller.
    number_font:
        The font size of the counts inside the bars; ``font + 1`` if None.
    """
    plt = load_pyplot()

    with plt.rc_context({"font.size": font}):
        fig, ax = plt.subplots(figsize=(width, BAR_ROW_INCHES * (len(bars) + 0.4)))
        fig.subplots_adjust(top=1.0, bottom=0.0)
        rows = [(b.correct, b.wrong, b.not_linked, b.error) for b in bars]
        drawn = segments_drawn(OUTCOME_SEGMENTS, rows)
        labels: list[list[SegmentLabel]] = []
        for position, bar in enumerate(bars):
            counts = (bar.correct, bar.wrong, bar.not_linked, bar.error)
            left = 0
            row: list[SegmentLabel] = []
            for index in drawn:
                name, fill, hatch = OUTCOME_SEGMENTS[index]
                count = counts[index]
                ax.barh(
                    position,
                    count,
                    left=left,
                    height=BAR_HEIGHT,
                    color=fill,
                    hatch=hatch,
                    edgecolor="black",
                    linewidth=0.5,
                    label=name if position == 0 else None,
                )
                if name == "error" and count:
                    ax.annotate(
                        f"{count} error",
                        (left + count, position),
                        xytext=(4, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=font - 1,
                    )
                elif count:
                    row.append(
                        SegmentLabel(
                            left, count, str(count), count < OUTCOME_MIN_LABEL
                        )
                    )
                left += count
            labels.append(row)
        ax.set_yticks(
            range(len(bars)), [bar.label.replace(" (", "\n(") for bar in bars]
        )
        ax.set_ylim(len(bars) - 0.4, BARS_TOP)
        ax.set_xlim(0, sum(counts))
        ax.set_xlabel("references of dev207")
        for position, row in enumerate(labels):
            label_segments(
                ax,
                position,
                BAR_HEIGHT,
                row,
                font + 1 if number_font is None else number_font,
                font,
            )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(drawn),
            frameon=False,
            fontsize=font - 1,
            columnspacing=1.2,
            handlelength=1.4,
        )
        fig.savefig(
            out, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None}
        )
        plt.close(fig)


def draw_matching(
    groups: Sequence[MatchingGroup],
    out: Path,
    width: float = 5.4,
    font: int = FONT_SIZE,
    number_font: int | None = None,
) -> None:
    """Draw the 100 %-stacked matching figure on test89 and dev207."""
    plt = load_pyplot()
    segments = OUTCOME_SEGMENTS[:3]
    positions: list[float] = []
    tick_labels: list[str] = []
    header_ys: list[tuple[float, str]] = []
    all_bars: list[OutcomeBar] = []
    cursor = 0.0
    for group_idx, group in enumerate(groups):
        if group_idx > 0:
            cursor += 0.75
        header_ys.append((cursor - 0.52, group.header))
        for bar in group.bars:
            positions.append(cursor)
            tick_labels.append(bar.label)
            all_bars.append(bar)
            cursor += 1.0
    last_pos = positions[-1] if positions else 0.0
    height_in = BAR_ROW_INCHES * (last_pos + 1.5)
    with plt.rc_context({"font.size": font}):
        fig, ax = plt.subplots(figsize=(width, height_in))
        fig.subplots_adjust(top=1.0, bottom=0.0)
        labels: list[list[SegmentLabel]] = []
        for pos, bar in zip(positions, all_bars, strict=True):
            total = bar.correct + bar.wrong + bar.not_linked
            counts = (bar.correct, bar.wrong, bar.not_linked)
            left = 0.0
            row: list[SegmentLabel] = []
            for idx, (name, fill, hatch) in enumerate(segments):
                share = 100.0 * counts[idx] / total
                ax.barh(
                    pos,
                    share,
                    left=left,
                    height=BAR_HEIGHT,
                    color=fill,
                    hatch=hatch,
                    edgecolor="black",
                    linewidth=0.5,
                    label=name if pos == positions[0] else None,
                )
                if counts[idx]:
                    row.append(
                        SegmentLabel(
                            left,
                            share,
                            f"{share:.1f}",
                            share < MATCHING_MIN_SHARE,
                        )
                    )
                left += share
            labels.append(row)
        ax.set_yticks(positions, tick_labels)
        ax.set_ylim(last_pos + 0.55, -1.05)
        ax.set_xlim(0.0, 100.0)
        ax.set_xlabel("references of the set (%)")
        for header_y, header_text in header_ys:
            ax.text(
                -0.02,
                header_y,
                header_text,
                transform=ax.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=font,
                fontweight="bold",
            )
        for pos, row in zip(positions, labels, strict=True):
            label_segments(
                ax,
                pos,
                BAR_HEIGHT,
                row,
                font + 1 if number_font is None else number_font,
                font,
            )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(segments),
            frameon=False,
            fontsize=font - 1,
            columnspacing=1.2,
            handlelength=1.4,
        )
        fig.savefig(
            out, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None}
        )
        plt.close(fig)


def draw_extractors(
    bars: Sequence[ExtractorBar],
    out: Path,
    segments: Sequence[tuple[str, str, str]] = EXTRACTOR_SEGMENTS,
    axis_label: str = EXTRACTOR_AXIS_LABEL,
    min_label: int = OUTCOME_MIN_LABEL,
    label_offset: float = OUTCOME_LABEL_OFFSET,
    width: float = 7.2,
    font: int = FONT_SIZE,
    number_font: int | None = None,
) -> None:
    """Draw the chain outcome of every extractor as a stacked bar, save a PDF.

    A count is written inside its segment if it fits there and is at least
    ``min_label``; otherwise it is written above the bar with an arrow
    (``label_segments``). An error segment is annotated at the right end of
    its bar. Counts of 1,000 and more are written with a thousands separator.

    Parameters
    ----------
    bars:
        The bars of ``extractor_bars``, drawn from top to bottom.
    out:
        The PDF to write.
    segments:
        Name, fill and hatch of each segment, in the order of
        ``ExtractorBar.counts``; ``EXTRACTOR_SEGMENTS`` or
        ``EXTRACTOR_SEGMENTS_THESIS``. The last is the error.
    axis_label:
        The label of the x axis.
    min_label:
        Segments with fewer references are labelled above the bar.
    label_offset:
        Kept for old commands and ignored: the height of a label above the
        bar follows the bar geometry.
    width:
        The width of the figure in inches before the tight crop.
    font:
        The base font size in points: counts inside the bars are one point
        larger, annotations one point smaller.
    number_font:
        The font size of the counts inside the bars; ``font + 1`` if None.
    """
    plt = load_pyplot()

    with plt.rc_context({"font.size": font}):
        fig, ax = plt.subplots(figsize=(width, BAR_ROW_INCHES * (len(bars) + 0.4)))
        fig.subplots_adjust(top=1.0, bottom=0.0)
        total = 0
        drawn = segments_drawn(segments, [bar.counts() for bar in bars])
        labels: list[list[SegmentLabel]] = []
        for position, bar in enumerate(bars):
            left = 0
            row: list[SegmentLabel] = []
            for index in drawn:
                name, fill, hatch = segments[index]
                count = bar.counts()[index]
                ax.barh(
                    position,
                    count,
                    left=left,
                    height=BAR_HEIGHT,
                    color=fill,
                    hatch=hatch,
                    edgecolor="black",
                    linewidth=0.5,
                    label=name if position == 0 else None,
                )
                if index == len(segments) - 1 and count:
                    ax.annotate(
                        f"{count:,} error",
                        (left + count, position),
                        xytext=(4, 0),
                        textcoords="offset points",
                        va="center",
                        fontsize=font - 1,
                    )
                elif count:
                    row.append(
                        SegmentLabel(left, count, f"{count:,}", count < min_label)
                    )
                left += count
            labels.append(row)
            total = left
        ax.set_yticks(
            range(len(bars)), [bar.label.replace(" (", "\n(") for bar in bars]
        )
        ax.set_ylim(len(bars) - 0.4, BARS_TOP)
        ax.set_xlim(0, total)
        ax.set_xlabel(axis_label)
        for position, row in enumerate(labels):
            label_segments(
                ax,
                position,
                BAR_HEIGHT,
                row,
                font + 1 if number_font is None else number_font,
                font,
            )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=3,
            frameon=False,
            fontsize=font - 1,
            columnspacing=1.2,
            handlelength=1.4,
        )
        fig.savefig(
            out, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None}
        )
        plt.close(fig)


def parse_bars(values: Sequence[str]) -> list[tuple[str, Path]]:
    """Split each ``LABEL=DIR`` of ``--bar`` into the label and the directory.

    Raises
    ------
    ValueError:
        If a value has no ``=`` or an empty label.
    """
    bars = []
    for value in values:
        label, separator, directory = value.partition("=")
        if not separator or not label:
            raise ValueError(f"--bar expects LABEL=DIR, got {value!r}")
        bars.append((label, Path(directory)))
    return bars


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="PlotThesis", description=__doc__)
    commands = parser.add_subparsers(dest="figure", required=True)
    build = commands.add_parser("index-build", help="phases of the index build")
    build.add_argument("--phases", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    audit = commands.add_parser("audit", help="error audit of released links")
    audit.add_argument("--record", type=Path, required=True)
    audit.add_argument("--out", type=Path, required=True)
    latency = commands.add_parser("latency", help="per-reference latency per step")
    latency.add_argument("--record", type=Path, required=True)
    latency.add_argument(
        "--series",
        action="append",
        metavar="LABEL=DIR",
        help="draw the run files of DIR as the series LABEL (repeatable); "
        "the rows of the series are grouped by step; without it the idle "
        "measurement of --record is drawn",
    )
    latency.add_argument("--out", type=Path, required=True)
    outcomes = commands.add_parser("outcomes", help="outcomes per configuration")
    outcomes.add_argument("--record", type=Path, required=True)
    outcomes.add_argument(
        "--without-released",
        action="store_true",
        help="leave out the bar of the unarXive released links",
    )
    outcomes.add_argument("--width", type=float, default=7.2)
    outcomes.add_argument("--font", type=int, default=FONT_SIZE)
    outcomes.add_argument("--number-font", type=int, default=None)
    outcomes.add_argument("--out", type=Path, required=True)
    realuse = commands.add_parser("realuse", help="real use against the releases")
    realuse.add_argument("--dropin", type=Path, required=True)
    realuse.add_argument("--released", type=Path, required=True)
    realuse.add_argument("--width", type=float, default=7.2)
    realuse.add_argument("--font", type=int, default=FONT_SIZE)
    realuse.add_argument("--number-font", type=int, default=None)
    realuse.add_argument("--out", type=Path, required=True)
    matching = commands.add_parser(
        "matching", help="matching against unarXive 2022 on test89 and dev207"
    )
    matching.add_argument("--released", type=Path, required=True)
    matching.add_argument("--width", type=float, default=5.4)
    matching.add_argument("--font", type=int, default=FONT_SIZE)
    matching.add_argument("--number-font", type=int, default=None)
    matching.add_argument("--out", type=Path, required=True)
    extractors = commands.add_parser("extractors", help="chain outcome per extractor")
    extractors.add_argument("--record", type=Path, required=True)
    extractors.add_argument("--labels", type=Path, default=GOLD_LABELS)
    extractors.add_argument("--classes", type=Path, default=GOLD_CLASSES)
    extractors.add_argument("--alias-map", type=Path, default=GOLD_ALIAS_MAP)
    extractors.add_argument("--no-alias-map", action="store_true")
    extractors.add_argument("--version-groups", type=Path, default=None)
    extractors.add_argument(
        "--bar",
        action="append",
        metavar="LABEL=DIR",
        help="draw the chain of the pipeline directory DIR as the bar LABEL "
        "(repeatable, top to bottom); without it the extractors under "
        "pipeline/ of --record are drawn",
    )
    extractors.add_argument("--split", default=EXTRACTOR_SPLIT)
    extractors.add_argument(
        "--labelled-only",
        action="store_true",
        help="count only the entries with a gold label",
    )
    extractors.add_argument(
        "--thesis-names",
        action="store_true",
        help="name the segments as in the thesis",
    )
    extractors.add_argument("--axis-label", default=EXTRACTOR_AXIS_LABEL)
    extractors.add_argument("--min-label", type=int, default=OUTCOME_MIN_LABEL)
    extractors.add_argument("--label-offset", type=float, default=OUTCOME_LABEL_OFFSET)
    extractors.add_argument("--width", type=float, default=7.2)
    extractors.add_argument("--font", type=int, default=FONT_SIZE)
    extractors.add_argument("--number-font", type=int, default=None)
    extractors.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv`` and write the requested figure as PDF.

    Returns
    -------
    int:
        The process exit code; 1 if matplotlib is missing.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.figure == "audit":
            draw_audit(audit_table(args.record), args.out)
        elif args.figure == "latency":
            draw_latency(latency_series(args.record, args.series), args.out)
        elif args.figure == "outcomes":
            draw_outcomes(
                outcome_bars(args.record)[1 if args.without_released else 0 :],
                args.out,
                args.width,
                args.font,
                args.number_font,
            )
        elif args.figure == "realuse":
            draw_outcomes(
                realuse_bars(args.dropin, args.released),
                args.out,
                args.width,
                args.font,
                args.number_font,
            )
        elif args.figure == "matching":
            draw_matching(
                matching_groups(args.released),
                args.out,
                args.width,
                args.font,
                args.number_font,
            )
        elif args.figure == "extractors":
            bars = extractor_bars(
                args.record,
                args.labels,
                args.classes,
                None if args.no_alias_map else args.alias_map,
                args.version_groups,
                parse_bars(args.bar) if args.bar else None,
                args.split,
                args.labelled_only,
            )
            segments = (
                EXTRACTOR_SEGMENTS_THESIS if args.thesis_names else EXTRACTOR_SEGMENTS
            )
            draw_extractors(
                bars,
                args.out,
                segments,
                args.axis_label,
                args.min_label,
                args.label_offset,
                args.width,
                args.font,
                args.number_font,
            )
        else:
            record: Phases = json.loads(args.phases.read_text())
            draw_index_build(record["phases"], args.out)
    except ImportError as error:
        print(f"matplotlib is needed: uv sync --group plots ({error})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
