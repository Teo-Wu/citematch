"""Render the figures of the larger-scale evaluation (by-hand tool).

The tool holds its own logic and imports no other tool. It reads files that
are committed under ``runs/``; apart from the two ``*-outcomes`` figures it
recomputes nothing: every number it draws is a number of those files.

``accuracy`` reads ``chain/evaluation/strata-chain.json`` (the silver test
set) and draws, per citation type, the strict, the duplicate-aware and the
lenient accuracy with the paper-cluster bootstrap interval, and below them the
standardised overall. Classes without an interval (fewer than the minimum
number of entries) and the negative class N2 (no accuracy) are left out. If the
record of dev207 is next to the silver record, its strict and its
version-aware accuracy are drawn as two reference lines.

``robustness`` reads ``chain-robust/evaluation/robustness.json`` and draws,
per perturbation family, the drop of the strict accuracy in percentage points
against the unperturbed entries of the same sample, for the mild and the heavy
level, with the paired interval. The chain uses the extracted venue only as a text
anchor to parse volume and first page and never compares it to OpenAlex, so
the row is marked as anchor only.

``synthetic`` reads the strata of the silver set and of the synthetic set and
draws, for the classes of both, the strict and the duplicate-aware accuracy.
The synthetic entries are clean input, so their bars are the ceiling.

``steps`` reads ``evaluation/strata-<variant>.json`` of a final silver
ablation record (``runs/2026-11-08-silver-ablations-final``) and draws each
step alone against the full chain, scored as the final silver record: the
version-aware and the strict accuracy standardised over the three era bins,
with the paper-cluster bootstrap interval.

``extractors`` reads ``ablation/evaluation/`` (the silver test set) and draws
one bar per extractor: the duplicate-aware accuracy standardised to the real
class and form shares (class x form cells, the class-only standardisation
over-weights titleless references) with the paper-cluster bootstrap interval.
It compares Gemma (production), Llama and GROBID in the production chain and
writes the paired difference to Gemma beside the bars, in correct entries
(unweighted).

``extractor-types`` reads one strata file of ``EvaluateStrata.py`` per
extractor (``--strata LABEL=FILE``, scored on the same entries, for example
``runs/2026-11-08-silver-extractors-full/evaluation/strata-<extractor>.json``)
and draws, per citation type, the version-aware accuracy of every extractor
with the paper-cluster bootstrap interval, and below them the version-aware
accuracy standardised over the era bins. Classes without an interval and the
negative class N2 are left out.

``steps-outcomes`` and ``type-outcomes`` follow the unit rule of the thesis
figures: bars with the same base are stacked counts, bars with different bases
are 100 %-stacked shares, both with correct (version-aware), wrong link,
unlinked and error (only if non-zero). They score every reference again from
the entries, decisions and gold files (``count_outcomes``) because the strata
files hold rates, not outcome counts per type. ``steps-outcomes`` draws each
step alone and the full chain as counts; ``type-outcomes`` draws per citation
type and extractor as shares.
``synthetic-present``, ``synthetic-absent`` and ``synthetic-composition``
read ``evaluation/synthetic-score.json`` of a synthetic run record (for example
``runs/2026-11-15-synthetic-run``): the outcomes per citation type as 100 %-stacked
shares (present: correct, wrong, unlinked, error; absent: wrong link, unlinked,
error, every link of an absent reference is wrong), and per extractor one
stacked bar of counts (``--kind present`` or ``--kind absent``). Every number
is one of the file.
Matplotlib is imported lazily (``uv sync --group plots``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from citematch.core.constants import STRATA_NEGATIVE_CLASS
from citematch.core.contracts import (
    BibEntry,
    Decision,
    DecisionStatus,
    InvariantError,
)
from citematch.evaluation.palette import crest
from citematch.evaluation.plotting import SegmentLabel, label_segments, load_pyplot
from citematch.evaluation.scoring import (
    Interval,
    Judge,
    build_judge,
    read_scoring_buckets,
    score,
    wilson,
)
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_labels,
    read_version_classes,
)

CREST = tuple(crest(5))

# Font size of the figures, readable at the printed width.
FONT_SIZE = 11
SILVER_STRATA = Path("chain/evaluation/strata-chain.json")
SYNTH_STRATA = Path("chain-synth/evaluation/strata-chain.json")
ROBUSTNESS = Path("chain-robust/evaluation/robustness.json")
# The record of dev207 next to the silver record, and its chain metrics file.
DEV_METRICS = Path("2026-10-18-dev207-final/evaluation/metrics-gemma-chain.json")
# The scorings of a class of a strata file and the overall block of each.
type Scoring = Literal["strict", "duplicate_aware", "lenient_title"]
type OverallKey = Literal["overall_strict", "overall_duplicate", "overall_lenient"]
# The era-standardised accuracies of a strata file that the steps figure draws.
type EraKey = Literal["era_overall_version", "era_overall_strict"]
# The scorings of the accuracy figure, top to bottom within a class: the key
# of the strata file, the label, the fill and the hatch.
SCORINGS: tuple[tuple[Scoring, str, str, str], ...] = (
    ("strict", "strict", CREST[0], "/////"),
    ("duplicate_aware", "duplicate-aware", CREST[2], "xx"),
    ("lenient_title", "lenient", CREST[4], ""),
)
# The key of the overall block that belongs to each scoring.
OVERALL_KEYS: dict[Scoring, OverallKey] = {
    "strict": "overall_strict",
    "duplicate_aware": "overall_duplicate",
    "lenient_title": "overall_lenient",
}
# The families of the robustness figure, top to bottom, with the label. The
# levels are mild (1) and heavy (2).
FAMILIES = (
    ("ocr", "OCR noise"),
    ("title_removed", "title removed"),
    ("title_truncated", "title truncated"),
    ("title_typo", "title typos"),
    ("title_words", "title words dropped"),
    ("authors", "authors changed"),
    ("year", "year changed"),
    ("restyle", "restyled reference"),
    ("venue", "venue rewritten (anchor only)"),
)
# Line styles of the dev207 reference lines, strict first.
REFERENCE_STYLES = ("--", ":")
LEVELS = ((1, "mild", CREST[3], ""), (2, "heavy", CREST[0], "/////"))
ANCHOR_FAMILY = "venue"
# The bars of the synthetic figure: the record, the scoring, label, fill, hatch.
SYNTHETIC_BARS: tuple[
    tuple[Literal["silver", "synthetic"], Scoring, str, str, str], ...
] = (
    ("silver", "strict", "silver, strict", CREST[0], "/////"),
    ("silver", "duplicate_aware", "silver, duplicate-aware", CREST[2], "xx"),
    ("synthetic", "strict", "synthetic, strict", CREST[3], "\\\\"),
    ("synthetic", "duplicate_aware", "synthetic, duplicate-aware", CREST[4], ""),
)
ABLATION = Path("ablation/evaluation")
# The strata files of the step ablation, ``strata-<variant>.json``.
STEP_DIR = Path("evaluation")
# The rows of the steps figure, top to bottom: the label (the thesis names of
# the steps) and the variant.
STEP_BARS = (
    ("exact-title step alone", "exact_title"),
    ("BM25 title step alone", "title_bm25"),
    ("metadata step alone", "biblio"),
    ("full chain", "production"),
)
# The bars within a row of the steps figure: the era-standardised key of the
# strata file, the label, the fill and the hatch.
STEP_SCORINGS: tuple[tuple[EraKey, str, str, str], ...] = (
    ("era_overall_version", "version-aware", CREST[3], ""),
    ("era_overall_strict", "strict", CREST[0], "/////"),
)
# The axis labels of the outcome figures of the silver test split.
STEPS_OUTCOMES_AXIS = "references of the silver test part"
TYPE_OUTCOMES_AXIS = "references of the type (%)"
TYPES_SYNTHETIC_AXIS = "references of the type (%); absent: every link is wrong"
# The layout of the present/absent figure: inches per bar, the gap between
# groups in bar heights, the axes position in the figure and the distance of the
# group label from the axis, in points.
TYPES_BAR_INCHES = 0.16
TYPES_GROUP_GAP = 0.5
TYPES_AXES_LEFT = 0.40
TYPES_AXES_RIGHT = 0.985
# The right edge of the axes of the one-bar-per-type figure: the room to its
# right holds the arrow labels of narrow segments at the end of a bar.
TYPE_STACKS_AXES_RIGHT = 0.91
# The gap between a narrow segment and its arrow label, in percent of the bar.
ARROW_LABEL_GAP = 3.0
TYPES_TICK_POINTS = 42
TABLE_EXTRACTORS = ("Gemma", "Llama", "GROBID")
TABLE_SETS = ("silver test part", "synthetic set")
TYPES_SILVER_AXIS = "references of the type, silver test part (%)"
# The width of the thesis text in inches; the outcome figures are drawn at this
# width so that no label is scaled down when they are included at \textwidth.
TEXT_WIDTH = 5.9
# The width of the steps figure before the tight crop, so that it ends within
# the text width.
STEPS_WIDTH = 5.1
# Font sizes of the outcome figures drawn at text width, in points.
OUTCOME_FONT = 9
OUTCOME_TICK_FONT = 8
OUTCOME_NUMBER_FONT = 7
OUTCOME_HEADER_FONT = 8
# The height of one bar row of the stacked count figures in inches, and the
# share of the row that the bar takes; a narrow segment is labelled in the gap.
STACK_ROW_INCHES = 0.46
STACK_BAR_HEIGHT = 0.5
# The top of the y axis above the first bar centre, in rows: room for the
# outside labels of the first bar below the frame.
STACKS_TOP = -0.8
# The height of one bar row of the one-bar-per-type figure, in inches, and the
# share of the row that the bar takes.
TYPE_ROW_INCHES = 0.2
TYPE_BAR_HEIGHT = 0.85
# Inches per bar of a grouped outcome figure and the share of a group row that
# the bars take; the rest is the header line with the group label.
OUTCOME_BAR_INCHES = 0.11
OUTCOME_BARS_SHARE = 1.0
# The space above the first bar of a group, in bar heights; the header ends
# 0.2 bar heights above the bar.
OUTCOME_HEADER_GAP = 1.25
# The chain directory of the extractor figures below a pipeline directory.
EXTRACTOR_CHAIN = "chain_exact_title+title_bm25+biblio"
# A percent segment narrower than this share of the bar gets no label.
OUTCOME_MIN_SHARE = 0.035
# The thesis names of the citation types in the type figures.
THESIS_CLASS_NAMES = {
    "arxiv_preprint": "arXiv preprint",
    "journal": "journal article",
    "conference": "conference paper",
    "book_chapter": "book chapter",
    "thesis": "thesis",
    "report": "report",
    "software_data_web": "software, data and web",
    "no_venue": "no venue",
}
# The bars of the extractors figure, top to bottom: the label and the variant.
EXTRACTOR_BARS = (
    ("Gemma (production)", "production"),
    ("Llama", "llama"),
    ("GROBID", "grobid"),
)
OVERALL_LABEL = "overall (standardised)"
# The fill and the hatch of the extractors of the extractor-types figure, in
# the order of ``--strata``.
EXTRACTOR_STYLES = (
    (CREST[4], ""),
    (CREST[2], "xx"),
    (CREST[0], "/////"),
)
# The synthetic run: the score file in the record, the extractors in the file
# (key and label, top to bottom; the styles are those of the extractor-types
# figure), the closeness bins that the type counts add up.
SYNTH_SCORE = Path("evaluation/synthetic-score.json")
SYNTH_ARMS = (
    ("gemma", "Gemma (default extractor)"),
    ("llama", "Llama"),
    ("grobid", "GROBID"),
)
SYNTH_BINS = (("B0", "B0 (closeness below 0.5)"), ("B1", "B1 (closeness 0.5 to 0.8)"))
SYNTH_PRESENT_AXIS = "present references of the synthetic set (%)"
SYNTH_ABSENT_AXIS = "absent references of the synthetic set (%); every link is wrong"
SYNTH_PRESENT_ROW = "all present references"
SYNTH_ABSENT_ROW = "all absent references"
# The steps that decide a link, in the order of the stacked bars, with the
# thesis names, as in the composition figure of the extractors.
SYNTH_STEPS = (
    ("exact_title", "exact-title step", CREST[4], ""),
    ("title_bm25", "BM25 title step", CREST[3], "\\\\"),
    ("biblio", "metadata step", CREST[1], "||"),
)
SYNTH_OTHER = {
    "wrong": ("wrong link", CREST[0], "/////"),
    "unlinked": ("unlinked", CREST[2], "xx"),
    "error": ("error", "0.55", ".."),
}
# The segments of the outcome figures, left to right: the thesis names, with
# the fill and the hatch of ``outcomes.pdf`` and ``extractors-silver.pdf``.
OUTCOME_SEGMENTS = (
    ("correct", CREST[4], ""),
    SYNTH_OTHER["wrong"],
    SYNTH_OTHER["unlinked"],
    SYNTH_OTHER["error"],
)
ERA_OVERALL_LABEL = "overall (standardised over the eras)"
EXTRACTOR_TYPES_AXIS = "version-aware accuracy on the silver test split (%)"
# The name of the evaluated set in the label of the accuracy axis.
DEFAULT_SET_NAME = "silver test set"
# The files of the HPC record: strata per era (``strata-<split>-<era>.json``)
# and the judged hand stratum.
ERA_DIR = Path("evaluation")
HAND_STRATA = Path("chain-hand/evaluation/strata-chain.json")
# The false links of the judged negatives by entry form, with the form keys
# drawn and their labels (``evaluation/JudgedFalseLinkSplit.py``).
FALSELINK_SPLIT = Path("evaluation/judged-falselink-split.json")
FALSELINK_FORMS: tuple[tuple[Literal["titled", "author_or_venue_only"], str], ...] = (
    ("titled", "with a title"),
    ("author_or_venue_only", "author/venue only"),
)
# The eras of the era figure, top to bottom within a class: the file suffix,
# the label, the fill and the hatch.
ERAS = (
    ("le2022", "\u2264 2022", CREST[0], "/////"),
    ("ge2023", "\u2265 2023", CREST[3], ""),
)
# The bars of the judged figure: label, fill and hatch.
JUDGED_BARS = (
    ("version-aware accuracy (judged positives)", CREST[3], ""),
    ("false-link rate (judged negatives)", CREST[0], "/////"),
)


class IntervalBlock(TypedDict):
    """A value of a record file with the intervals the file recorded for it.

    A file records only the intervals it computed, and records ``None`` for an
    interval it left out below the minimum entry count.
    """

    value: float
    bootstrap: NotRequired[list[float] | None]
    wilson: NotRequired[list[float] | None]
    ci: NotRequired[list[float] | None]


class ClassStats(TypedDict):
    """One class of a strata file; the scorings are missing without entries."""

    n: int
    has_interval: bool
    strict: NotRequired[IntervalBlock]
    duplicate_aware: NotRequired[IntervalBlock]
    lenient_title: NotRequired[IntervalBlock]
    version_aware: NotRequired[IntervalBlock]


class Overall(TypedDict):
    """The standardised accuracies of a strata file that the figures draw."""

    overall_strict: IntervalBlock
    overall_duplicate: IntervalBlock
    overall_lenient: IntervalBlock
    cell_overall_duplicate: IntervalBlock
    era_overall_version: NotRequired[IntervalBlock]
    era_overall_strict: NotRequired[IntervalBlock]


class Negative(TypedDict):
    """The verified negatives of a strata file and their false links."""

    n: int
    n_linked: int
    falselink: IntervalBlock


class Strata(TypedDict):
    """The parts of a strata file that the figures read."""

    classes: dict[str, ClassStats]
    overall: Overall
    negative: Negative


class FalseLinkForm(TypedDict):
    """The false links of the judged negatives of one entry form."""

    n: int
    linked: int
    rate: float
    wilson: list[float]


class FalseLinkSplit(TypedDict):
    """The judged false links, in total and by entry form."""

    all: FalseLinkForm
    titled: FalseLinkForm
    author_or_venue_only: FalseLinkForm


class Perturbation(TypedDict):
    """The drop of one scoring under a perturbation, with its interval."""

    drop: IntervalBlock


class RobustClass(TypedDict):
    """One perturbation family and level of the robustness file."""

    strict: Perturbation


class Robustness(TypedDict):
    """The parts of the robustness file that the figure reads."""

    classes: dict[str, RobustClass]


class Contrast(TypedDict):
    """The paired difference of two runs in correct entries."""

    runs: list[str]
    observed: int
    low: int
    high: int


class Paired(TypedDict):
    """The parts of the paired-comparison file that the figure reads."""

    contrast: list[Contrast]


class Metrics(TypedDict):
    """The accuracies of a metrics file that the reference lines draw."""

    accuracy_strict: IntervalBlock
    accuracy_version_aware: IntervalBlock


class SynthPresent(TypedDict):
    """The counts of one cell of the present references."""

    n: int
    correct: int
    wrong: int
    unlinked: int
    error: int


class SynthAbsent(TypedDict):
    """The counts of one cell of the absent references."""

    n: int
    links: int
    unlinked: int
    error: int


class SynthPresentBlock(TypedDict):
    """The present references of one extractor."""

    overall: dict[str, SynthPresent]
    type_bin: dict[str, SynthPresent]
    step: dict[str, SynthPresent]


class SynthAbsentBlock(TypedDict):
    """The absent references of one extractor."""

    overall: dict[str, SynthAbsent]
    type_bin: dict[str, SynthAbsent]
    step: dict[str, SynthAbsent]


class SynthArm(TypedDict):
    """One extractor of the score file."""

    present: SynthPresentBlock
    absent: SynthAbsentBlock


class SynthScore(TypedDict):
    """The part of ``synthetic-score.json`` that the figures read."""

    arms: dict[str, SynthArm]


@dataclass(frozen=True)
class Stack:
    """One stacked bar of the composition figure: a label and its counts."""

    label: str
    counts: tuple[int, ...]


@dataclass(frozen=True)
class OutcomeGroup:
    """One group of a figure of stacked outcomes: a label and one bar each."""

    label: str
    bars: tuple[Stack, ...]


@dataclass(frozen=True)
class Outcomes:
    """The outcomes of a set of references, each reference in exactly one."""

    correct: int = 0
    wrong: int = 0
    unlinked: int = 0
    error: int = 0

    def counts(self) -> tuple[int, int, int, int]:
        """Return correct, wrong, unlinked and error, as ``OUTCOME_SEGMENTS``."""
        return (self.correct, self.wrong, self.unlinked, self.error)

    def __add__(self, other: Outcomes) -> Outcomes:
        """Return the sum of the counts."""
        return Outcomes(
            *(a + b for a, b in zip(self.counts(), other.counts(), strict=True))
        )


@dataclass(frozen=True)
class Group:
    """One row of a grouped bar figure: a label and one estimate per bar."""

    label: str
    estimates: tuple[Interval | None, ...]


def interval(
    block: IntervalBlock, key: Literal["bootstrap", "wilson", "ci"]
) -> Interval:
    """Return the value and the interval of a block of a record file.

    Parameters
    ----------
    block:
        A mapping with ``value`` and a two-element list under ``key``.
    key:
        ``bootstrap`` for the strata files, ``ci`` for the robustness file.

    Returns
    -------
    Interval:
        The value and its interval.
    """
    bounds = block.get(key)
    assert isinstance(bounds, list)
    return Interval(float(block["value"]), float(bounds[0]), float(bounds[1]))


def class_estimate(cls: ClassStats, scoring: Scoring) -> Interval:
    """Return the bootstrap estimate of one scoring of a class of the strata."""
    return interval(cls[scoring], "bootstrap")


def read_json[R](path: Path, shape: type[R]) -> R:
    """Read a JSON file whose content has the shape described by ``shape``.

    The shape is a ``TypedDict`` that names the fields the caller reads; the
    file is not validated against it.
    """
    data: R = json.loads(path.read_text())
    return data


def era_groups(record: Path, split: str) -> list[Group]:
    """Return the rows of the era figure: version-aware accuracy per class.

    Parameters
    ----------
    record:
        The HPC record holding ``evaluation/strata-<split>-<era>.json``.
    split:
        ``test`` or ``dev``.

    Returns
    -------
    list[Group]:
        One row per class with an interval in both eras (Wilson intervals as
        recorded), in alphabetical order, labelled ``<class> (n=<a>/<b>)``.
    """
    eras = [
        read_json(record / ERA_DIR / f"strata-{split}-{suffix}.json", Strata)["classes"]
        for suffix, *_ in ERAS
    ]
    groups = []
    for name in sorted(eras[0]):
        classes = [e[name] for e in eras if name in e]
        if (
            name == STRATA_NEGATIVE_CLASS
            or len(classes) < len(eras)
            or not all(c["has_interval"] for c in classes)
        ):
            continue
        label = f"{name.replace('_', ' ')} (n={'/'.join(str(c['n']) for c in classes)})"
        groups.append(
            Group(
                label,
                tuple(interval(c["version_aware"], "wilson") for c in classes),
            )
        )
    return groups


def judged_groups(record: Path) -> list[Group]:
    """Return the rows of the judged-stratum figure.

    One row per flag with its version-aware accuracy and a Wilson interval
    (computed from the recorded value and entry count where the file has none,
    which it leaves out below the minimum entry count), then the false-link
    rate of the titled and of the author/venue-only negatives
    (``judged-falselink-split.json``), then one row with the rate on all
    judged negatives (Wilson as recorded). The silver
    N2 entries are not used here: their link rate is not a false-link rate.

    Parameters
    ----------
    record:
        The HPC record holding ``chain-hand/evaluation/strata-chain.json``.
    """
    strata = read_json(record / HAND_STRATA, Strata)
    groups = []
    for name, cls in sorted(strata["classes"].items()):
        if name == STRATA_NEGATIVE_CLASS:
            continue
        block = cls["version_aware"]
        n = cls["n"]
        estimate = wilson(round(block["value"] * n), n)
        assert estimate is not None, f"class {name} has no entries"
        groups.append(Group(f"{name.replace('_', ' ')} (n={n})", (estimate, None)))
    negative = strata["negative"]
    split = read_json(record / FALSELINK_SPLIT, FalseLinkSplit)
    assert split["all"]["linked"] == negative["n_linked"]
    for key, label in FALSELINK_FORMS:
        form = split[key]
        groups.append(
            Group(
                f"negatives {label} (n={form['n']})",
                (None, Interval(form["rate"], *form["wilson"])),
            )
        )
    groups.append(
        Group(
            f"all judged negatives (n={negative['n']})",
            (None, interval(negative["falselink"], "wilson")),
        )
    )
    return groups


def accuracy_groups(record: Path, strata_path: Path = SILVER_STRATA) -> list[Group]:
    """Return the rows of the accuracy figure from the silver strata.

    Parameters
    ----------
    record:
        The record ``runs/2026-11-03-silver-poc``.
    strata_path:
        The strata file below ``record``; the dev split of the HPC record
        uses ``chain/evaluation/strata-chain.json`` as well, behind a link.

    Returns
    -------
    list[Group]:
        One row per class with an interval, in alphabetical order, with
        the label ``<class> (n=<entries>)``, and the standardised overall last.
    """
    strata = read_json(record / strata_path, Strata)
    groups = []
    for name, cls in sorted(strata["classes"].items()):
        # The negative class N2 has a false-link rate, not an accuracy.
        if not cls["has_interval"] or name == STRATA_NEGATIVE_CLASS:
            continue
        label = f"{name.replace('_', ' ')} (n={cls['n']})"
        groups.append(Group(label, tuple(class_estimate(cls, s) for s, *_ in SCORINGS)))
    overall = strata["overall"]
    groups.append(
        Group(
            OVERALL_LABEL,
            tuple(
                interval(overall[OVERALL_KEYS[s]], "bootstrap") for s, *_ in SCORINGS
            ),
        )
    )
    return groups


def extractor_type_groups(strata_paths: Sequence[Path]) -> list[Group]:
    """Return the rows of the extractor-types figure.

    Parameters
    ----------
    strata_paths:
        One strata file per extractor, in the order of the bars.

    Returns
    -------
    list[Group]:
        One row per class that has an interval in every file, in
        alphabetical order, labelled ``<class> (n=<entries>)``, with the
        version-aware accuracy and its bootstrap interval per extractor; the
        era-standardised version-aware accuracy last.

    Raises
    ------
    ValueError:
        If the files differ in the entry count of a class, or a file has no
        era-standardised accuracy.
    """
    strata = [read_json(path, Strata) for path in strata_paths]
    groups = []
    for name in sorted(strata[0]["classes"]):
        classes = [s["classes"].get(name) for s in strata]
        if name == STRATA_NEGATIVE_CLASS:
            continue
        present = [c for c in classes if c is not None]
        if len(present) < len(classes):
            raise ValueError(f"class {name} missing in a strata file")
        if len({c["n"] for c in present}) != 1:
            raise ValueError(f"class {name} has different entry counts")
        if not all(c["has_interval"] for c in present):
            continue
        groups.append(
            Group(
                f"{name.replace('_', ' ')} (n={present[0]['n']:,})",
                tuple(interval(c["version_aware"], "bootstrap") for c in present),
            )
        )
    overall = []
    for path, file in zip(strata_paths, strata, strict=True):
        block = file["overall"].get("era_overall_version")
        if block is None:
            raise ValueError(f"era_overall_version missing in {path}")
        overall.append(interval(block, "bootstrap"))
    groups.append(Group(ERA_OVERALL_LABEL, tuple(overall)))
    return groups


def dev_references(record: Path) -> list[tuple[float, str]]:
    """Return the strict and version-aware accuracy of the dev207 chain.

    Returns
    -------
    list[tuple[float, str]]:
        Value and label of both lines, empty if the record of dev207 is not
        next to ``record``.
    """
    path = record.parent / DEV_METRICS
    if not path.exists():
        return []
    metrics = read_json(path, Metrics)
    strict = float(metrics["accuracy_strict"]["value"])
    version_aware = float(metrics["accuracy_version_aware"]["value"])
    return [
        (strict, f"dev207 strict {strict:.0%}"),
        (version_aware, f"dev207 version-aware {version_aware:.0%}"),
    ]


def robustness_groups(record: Path) -> list[Group]:
    """Return the rows of the robustness figure, drops in percentage points.

    A level that a family does not have (``title_removed`` has one) is None.
    The paired interval of the drop is taken as recorded.

    Parameters
    ----------
    record:
        The record ``runs/2026-11-03-silver-poc``.

    Returns
    -------
    list[Group]:
        One row per family of ``FAMILIES``, in that order.
    """
    classes = read_json(record / ROBUSTNESS, Robustness)["classes"]
    groups = []
    for family, label in FAMILIES:
        estimates: list[Interval | None] = []
        for level, *_ in LEVELS:
            cls = classes.get(f"{family}/{level}")
            if cls is None:
                estimates.append(None)
                continue
            drop = interval(cls["strict"]["drop"], "ci")
            estimates.append(
                Interval(100 * drop.value, 100 * drop.low, 100 * drop.high)
            )
        groups.append(Group(label, tuple(estimates)))
    return groups


def synthetic_groups(record: Path) -> list[Group]:
    """Return the rows of the synthetic figure: classes of both sets.

    Parameters
    ----------
    record:
        The record ``runs/2026-11-03-silver-poc``.

    Returns
    -------
    list[Group]:
        One row per class that has an interval in the silver and in the
        synthetic strata, in alphabetical order.
    """
    sets = {
        "silver": read_json(record / SILVER_STRATA, Strata)["classes"],
        "synthetic": read_json(record / SYNTH_STRATA, Strata)["classes"],
    }
    names = sorted(
        n
        for n, cls in sets["silver"].items()
        if cls["has_interval"]
        and n in sets["synthetic"]
        and sets["synthetic"][n]["has_interval"]
    )
    return [
        Group(
            name.replace("_", " "),
            tuple(class_estimate(sets[s][name], k) for s, k, *_ in SYNTHETIC_BARS),
        )
        for name in names
    ]


def synthetic_arms(record: Path) -> list[tuple[str, SynthArm]]:
    """Return the label and the score block of each extractor, top to bottom."""
    score = read_json(record / SYNTH_SCORE, SynthScore)
    return [(label, score["arms"][key]) for key, label in SYNTH_ARMS]


def synthetic_types(arms: Sequence[tuple[str, SynthArm]]) -> list[str]:
    """Return the citation types of the score file in the order of the thesis."""
    found = {key.split("|")[0] for key in arms[0][1]["present"]["type_bin"]}
    return [name for name in THESIS_CLASS_NAMES if name in found]


def synthetic_present_groups(record: Path) -> list[OutcomeGroup]:
    """Return the rows of the present-types figure, the last is all references.

    A row holds, for each extractor, the counts of correct links, wrong links,
    unlinked and error references over the present references of the type
    (both closeness bins together).

    Raises
    ------
    ValueError:
        If the extractors differ in the reference count of a row.
    """
    arms = synthetic_arms(record)
    groups = []
    for name in synthetic_types(arms):
        cells = [
            [arm["present"]["type_bin"][f"{name}|{b}"] for b, _ in SYNTH_BINS]
            for _, arm in arms
        ]
        groups.append(
            OutcomeGroup(
                THESIS_CLASS_NAMES[name],
                tuple(
                    Stack(
                        label,
                        tuple(
                            sum(c[key] for c in cell)
                            for key in ("correct", "wrong", "unlinked", "error")
                        ),
                    )
                    for (label, _), cell in zip(arms, cells, strict=True)
                ),
            )
        )
    groups.append(
        OutcomeGroup(
            SYNTH_PRESENT_ROW,
            tuple(
                Stack(
                    label,
                    tuple(
                        arm["present"]["overall"]["all"][key]
                        for key in ("correct", "wrong", "unlinked", "error")
                    ),
                )
                for label, arm in arms
            ),
        )
    )
    return with_reference_counts(groups)


def synthetic_absent_groups(record: Path) -> list[OutcomeGroup]:
    """Return the rows of the absent-links figure, the last is all references.

    A row holds, for each extractor, the counts of the absent references of the
    type (both closeness bins together) that are linked anyway (each such link
    is wrong), unlinked or an error.

    Raises
    ------
    ValueError:
        If the extractors differ in the reference count of a row.
    """
    arms = synthetic_arms(record)
    keys = ("links", "unlinked", "error")
    groups = []
    for name in synthetic_types(arms):
        cells = [
            [arm["absent"]["type_bin"][f"{name}|{b}"] for b, _ in SYNTH_BINS]
            for _, arm in arms
        ]
        groups.append(
            OutcomeGroup(
                THESIS_CLASS_NAMES[name],
                tuple(
                    Stack(label, tuple(sum(c[key] for c in cell) for key in keys))
                    for (label, _), cell in zip(arms, cells, strict=True)
                ),
            )
        )
    groups.append(
        OutcomeGroup(
            SYNTH_ABSENT_ROW,
            tuple(
                Stack(
                    label,
                    tuple(arm["absent"]["overall"]["all"][key] for key in keys),
                )
                for label, arm in arms
            ),
        )
    )
    return with_reference_counts(groups)


def with_reference_counts(groups: Sequence[OutcomeGroup]) -> list[OutcomeGroup]:
    """Return the groups with ``(n=...)`` in the label, the n of the bars.

    Raises
    ------
    ValueError:
        If the bars of a group differ in the reference count.
    """
    result = []
    for group in groups:
        totals = {sum(stack.counts) for stack in group.bars}
        if len(totals) != 1:
            raise ValueError(f"{group.label}: different reference counts")
        result.append(OutcomeGroup(f"{group.label} (n={totals.pop():,})", group.bars))
    return result


def synthetic_type_groups(record: Path) -> list[OutcomeGroup]:
    """Return per type the present and the absent bar of Gemma, then all.

    The first extractor of the score file (Gemma) is used. The label of a group
    names the type and the reference counts of both bars. The counts of the
    absent bar follow ``OUTCOME_SEGMENTS``: no correct link, every link is
    wrong.
    """
    present = synthetic_present_groups(record)
    absent = synthetic_absent_groups(record)
    groups = []
    for with_present, with_absent in zip(present, absent, strict=True):
        name, _, n_present = with_present.label.partition(" (n=")
        n_absent = with_absent.label.partition(" (n=")[2].rstrip(")")
        if name == SYNTH_PRESENT_ROW:
            name = "all references"
        label = f"{name} (present n={n_present.rstrip(')')}, absent n={n_absent})"
        links, unlinked, error = with_absent.bars[0].counts
        groups.append(
            OutcomeGroup(
                label,
                (
                    Stack("present", with_present.bars[0].counts),
                    Stack("absent", (0, links, unlinked, error)),
                ),
            )
        )
    return groups


def draw_types_synthetic(record: Path, out: Path) -> None:
    """Draw per citation type the outcomes of Gemma on present and absent.

    Each type is a group of two 100 %-stacked bars with small ``present`` and
    ``absent`` ticks. The type and the reference counts (present / absent) are
    a two-line label left of the ticks; the groups are half a bar apart. A
    share is written inside its segment only if the text fits into it.
    """
    groups = synthetic_type_groups(record)
    segments = list(OUTCOME_SEGMENTS)
    plt = load_pyplot()
    pitch = 2 + TYPES_GROUP_GAP
    axes_inches = TEXT_WIDTH * (TYPES_AXES_RIGHT - TYPES_AXES_LEFT)
    drawn = [
        index
        for index, (name, _, _) in enumerate(segments)
        if name != "error"
        or any(bar.counts[index] for group in groups for bar in group.bars)
    ]
    with plt.rc_context({"font.size": OUTCOME_FONT}):
        fig, ax = plt.subplots(
            figsize=(TEXT_WIDTH, TYPES_BAR_INCHES * (pitch * len(groups) - 0.5))
        )
        fig.subplots_adjust(
            top=1.0, bottom=0.0, left=TYPES_AXES_LEFT, right=TYPES_AXES_RIGHT
        )
        ticks, tick_labels, seen = [], [], set()
        for row, group in enumerate(groups):
            for position, bar in enumerate(group.bars):
                y = row * pitch + position
                total = sum(bar.counts)
                left = 0.0
                for index in drawn:
                    share = 100.0 * bar.counts[index] / total
                    name, fill, hatch = segments[index]
                    ax.barh(
                        y,
                        share,
                        left=left,
                        height=0.94,
                        color=fill,
                        hatch=hatch,
                        edgecolor="black",
                        linewidth=0.5,
                        label=None if name in seen else name,
                    )
                    seen.add(name)
                    text = f"{share:.1f}"
                    needed = 100.0 * (0.065 * len(text) + 0.05) / axes_inches
                    if share >= needed:
                        ax.text(
                            left + share / 2,
                            y,
                            text,
                            ha="center",
                            va="center",
                            fontsize=OUTCOME_NUMBER_FONT + 1,
                            fontweight="bold",
                            bbox={
                                "boxstyle": "square,pad=0.1",
                                "fc": "white",
                                "ec": "none",
                            },
                        )
                    left += share
                ticks.append(y)
                tick_labels.append(bar.label)
            counts = " / ".join(f"{sum(b.counts):,}" for b in group.bars)
            ax.annotate(
                f"{group.label.partition(' (')[0]}\nn = {counts}",
                xy=(0, row * pitch + 0.5),
                xycoords=ax.get_yaxis_transform(),
                xytext=(-TYPES_TICK_POINTS, 0),
                textcoords="offset points",
                ha="right",
                va="center",
                fontsize=OUTCOME_FONT,
                linespacing=1.1,
            )
        ax.set_yticks(ticks, tick_labels, fontsize=OUTCOME_TICK_FONT)
        ax.tick_params(axis="y", length=2)
        ax.set_ylim(pitch * len(groups) - 1.0, -0.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel(TYPES_SYNTHETIC_AXIS)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(drawn),
            frameon=False,
            fontsize=OUTCOME_FONT - 1,
            columnspacing=1.2,
            handlelength=1.4,
        )
        fig.savefig(
            out, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None}
        )
        plt.close(fig)


@dataclass(frozen=True)
class TableRow:
    """One row of the extractor table: a type and its correct shares in percent.

    A set that has no references of the type has ``None`` as ``n`` and no
    shares.
    """

    label: str
    silver_n: int | None
    silver: tuple[float, ...]
    synthetic_n: int | None
    synthetic: tuple[float, ...]


def table_label(group_label: str) -> str:
    """Return the type of a group label: without n, ``all references`` for all."""
    name = group_label.partition(" (n=")[0]
    return "all references" if name == SYNTH_PRESENT_ROW else name


def correct_shares(group: OutcomeGroup) -> tuple[int, tuple[float, ...]]:
    """Return the reference count of a group and the correct share of each bar."""
    n = sum(group.bars[0].counts)
    return n, tuple(100.0 * bar.counts[0] / n for bar in group.bars)


def extractor_table_rows(
    silver: Sequence[OutcomeGroup], synthetic: Sequence[OutcomeGroup]
) -> list[TableRow]:
    """Join the silver and the synthetic groups by type, all references last.

    Parameters
    ----------
    silver:
        ``type_outcome_groups`` of the three extractors.
    synthetic:
        ``synthetic_present_groups`` of the same extractors, in the same order.
    """
    by_silver = {table_label(g.label): correct_shares(g) for g in silver}
    by_synthetic = {table_label(g.label): correct_shares(g) for g in synthetic}
    names = [n for n in by_silver if n != "all references"]
    names += [n for n in by_synthetic if n not in by_silver]
    rows = []
    for name in (*names, "all references"):
        silver_n, silver_shares = by_silver.get(name, (None, ()))
        synthetic_n, synthetic_shares = by_synthetic.get(name, (None, ()))
        rows.append(
            TableRow(name, silver_n, silver_shares, synthetic_n, synthetic_shares)
        )
    return rows


def table_cells(row: TableRow, thousands: str, dash: str = "–") -> list[str]:
    """Return the cells of a row after the type: n and one share per extractor."""
    cells = []
    for n, shares in ((row.silver_n, row.silver), (row.synthetic_n, row.synthetic)):
        if n is None:
            cells += [dash] * (1 + len(TABLE_EXTRACTORS))
        else:
            cells.append(f"{n:,}".replace(",", thousands))
            cells += [f"{share:.1f}" for share in shares]
    return cells


def extractor_table_markdown(rows: Sequence[TableRow]) -> str:
    """Render the extractor table as a Markdown table."""
    columns = ["n", *TABLE_EXTRACTORS]
    head = [f"{kind}: {c}" for kind in TABLE_SETS for c in columns]
    lines = [
        "| type | " + " | ".join(head) + " |",
        "|:--|" + "--:|" * len(head),
    ]
    for row in rows:
        cells = table_cells(row, ",")
        lines.append(f"| {row.label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def extractor_table_latex(rows: Sequence[TableRow]) -> str:
    """Render the extractor table as a LaTeX booktabs tabular, at most 15 cm."""
    width = len(TABLE_EXTRACTORS)
    columns = ["$n$", *TABLE_EXTRACTORS]
    lines = [
        "% Correct share (%) per citation type; needs \\usepackage{booktabs}.",
        "{\\small\\setlength{\\tabcolsep}{3.5pt}",
        "\\begin{tabular}{l" + "r" * (2 * (1 + width)) + "}",
        "\\toprule",
        f" & \\multicolumn{{{1 + width}}}{{c}}{{{TABLE_SETS[0]}}}"
        f" & \\multicolumn{{{1 + width}}}{{c}}{{{TABLE_SETS[1]}}} \\\\",
        f"\\cmidrule(lr){{2-{1 + width + 1}}}"
        f"\\cmidrule(lr){{{1 + width + 2}-{2 * (1 + width) + 1}}}",
        "Type & " + " & ".join(columns * 2) + " \\\\",
        "\\midrule",
    ]
    for index, row in enumerate(rows):
        if index == len(rows) - 1:
            lines.append("\\midrule")
        cells = table_cells(row, "{,}", "--")
        lines.append(f"{row.label} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}}"]
    return "\n".join(lines) + "\n"


def write_extractor_table(
    bars: Sequence[tuple[str, Path]],
    record: Path,
    inputs: ScoringInputs,
    out_dir: Path,
) -> None:
    """Write ``extractor-types.md`` and ``.tex``: correct share per type.

    Parameters
    ----------
    bars:
        The label and the pipeline directory of each extractor on the silver
        test part; the synthetic columns are the first three arms of the
        score file of ``record``.
    record:
        The synthetic record.
    inputs:
        The scoring files of the silver test part.
    out_dir:
        The directory of the two files; created if missing.
    """
    rows = extractor_table_rows(
        type_outcome_groups(bars, inputs), synthetic_present_groups(record)
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "extractor-types.md").write_text(extractor_table_markdown(rows))
    (out_dir / "extractor-types.tex").write_text(extractor_table_latex(rows))


def synthetic_segments(kind: str) -> list[tuple[str, str, str]]:
    """Return name, fill and hatch of the stacked segments, left to right."""
    prefix = "correct" if kind == "present" else "linked"
    segments = [
        (f"{prefix}, {name}", fill, hatch) for _, name, fill, hatch in SYNTH_STEPS
    ]
    others = (
        ("wrong", "unlinked", "error") if kind == "present" else ("unlinked", "error")
    )
    return segments + [SYNTH_OTHER[key] for key in others]


def synthetic_stacks(record: Path, kind: str) -> list[Stack]:
    """Return one stack per extractor of the composition figure.

    Present: correct links by deciding step, wrong, unlinked, error. Absent:
    links by deciding step (all wrong), unlinked, error. The counts add up to
    the references of the kind.

    Raises
    ------
    ValueError:
        If the counts of a bar do not add up to the references of the kind.
    """
    stacks = []
    for label, arm in synthetic_arms(record):
        if kind == "present":
            block = arm["present"]
            total = block["overall"]["all"]["n"]
            counts = [block["step"][key]["correct"] for key, *_ in SYNTH_STEPS]
            counts += [
                block["overall"]["all"][k] for k in ("wrong", "unlinked", "error")
            ]
        else:
            block_a = arm["absent"]
            total = block_a["overall"]["all"]["n"]
            counts = [block_a["step"][key]["links"] for key, *_ in SYNTH_STEPS]
            counts += [block_a["overall"]["all"][k] for k in ("unlinked", "error")]
        if sum(counts) != total:
            raise ValueError(f"{label}: {sum(counts)} outcomes of {total} references")
        stacks.append(Stack(label, tuple(counts)))
    return stacks


@dataclass(frozen=True)
class Row:
    """One bar of a single-series figure with the note written beside it."""

    label: str
    estimate: Interval
    note: str


def cell_estimate(record: Path, variant: str) -> Interval:
    """Return the class x form standardised duplicate-aware accuracy of a variant."""
    strata = read_json(record / ABLATION / "chain" / f"strata-{variant}.json", Strata)
    return interval(strata["overall"]["cell_overall_duplicate"], "bootstrap")


def step_groups(record: Path) -> list[Group]:
    """Return the rows of the steps figure, one per variant.

    A row holds the era-standardised version-aware and strict accuracy of the
    variant with their paper-cluster bootstrap intervals.
    """
    groups = []
    for label, variant in STEP_BARS:
        overall = read_json(record / STEP_DIR / f"strata-{variant}.json", Strata)[
            "overall"
        ]
        estimates: list[Interval | None] = []
        for key, *_ in STEP_SCORINGS:
            block = overall.get(key)
            if block is None:
                raise ValueError(f"{key} missing in the strata of {variant}")
            estimates.append(interval(block, "bootstrap"))
        groups.append(Group(label, tuple(estimates)))
    return groups


def extractor_rows(record: Path) -> list[Row]:
    """Return the rows of the extractors figure.

    The note of a row is the paired difference of the variant to production in
    correct entries (variant minus production) with its interval; the
    production row has none. The record stores production minus variant.
    """
    paired = read_json(record / ABLATION / "chain" / "paired.json", Paired)
    contrast = {c["runs"][1]: c for c in paired["contrast"]}
    rows = []
    for label, variant in EXTRACTOR_BARS:
        if variant == "production":
            note = "reference"
        else:
            c = contrast[variant]
            note = (f"{-c['observed']:+d} ({-c['high']:+d} to {-c['low']:+d})").replace(
                "-", "\u2212"
            )
        rows.append(Row(label, cell_estimate(record, variant), note))
    return rows


def draw_groups(
    groups: Sequence[Group],
    styles: Sequence[tuple[str, str, str]],
    out: Path,
    xlabel: str,
    xlim: tuple[float, float],
    percent: bool,
    references: Sequence[tuple[float, str]] = (),
    anchor: str | None = None,
    whiskers: bool = True,
    legend_offset: float = -0.1,
) -> None:
    """Draw grouped horizontal bars with interval whiskers and save a PDF.

    Parameters
    ----------
    groups:
        The rows, drawn from top to bottom; a None estimate leaves a gap.
    styles:
        Label, fill and hatch of the bars within a row, top to bottom.
    out:
        The PDF to write.
    xlabel:
        The label of the x axis.
    xlim:
        The limits of the x axis.
    percent:
        If True the values are fractions and drawn as percent.
    references:
        Vertical lines, dashed then dotted: x position and legend label.
    anchor:
        The label of a row that is annotated as venue anchor only.
    whiskers:
        If False no interval is drawn.
    legend_offset:
        The vertical position of the legend below the axes, in axes fractions.
    """
    plt = load_pyplot()
    scale = 100.0 if percent else 1.0
    height = 0.8 / len(styles)
    drawn: set[str] = set()
    with plt.rc_context({"font.size": FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(7.2, 0.35 * len(groups) * len(styles) + 1.2))
        for row, group in enumerate(groups):
            for index, (estimate, (name, fill, hatch)) in enumerate(
                zip(group.estimates, styles, strict=True)
            ):
                if estimate is None:
                    continue
                y = row - 0.4 + height * (index + 0.5)
                ax.barh(
                    y,
                    estimate.value * scale,
                    height=height * 0.9,
                    color=fill,
                    hatch=hatch,
                    edgecolor="black",
                    linewidth=0.5,
                    label=None if name in drawn else name,
                )
                drawn.add(name)
                if whiskers:
                    ax.errorbar(
                        estimate.value * scale,
                        y,
                        xerr=[
                            [(estimate.value - estimate.low) * scale],
                            [(estimate.high - estimate.value) * scale],
                        ],
                        color="black",
                        linewidth=0.8,
                        capsize=2,
                    )
            if anchor is not None and group.label == anchor:
                ax.annotate(
                    "venue only anchors volume/page parsing; never compared",
                    (0, row),
                    xytext=(6, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=FONT_SIZE - 1,
                    style="italic",
                )
        # Fewer references than line styles is fine, so lengths may differ.
        for (position, text), style in zip(references, REFERENCE_STYLES, strict=False):
            ax.axvline(
                position * scale,
                color="black",
                linestyle=style,
                linewidth=1.2,
                label=text,
            )
        if not percent:
            ax.axvline(0, color="black", linewidth=0.8)
        ax.set_yticks(range(len(groups)), [g.label for g in groups])
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, legend_offset),
            ncol=2 if len(styles) + len(references) > 3 else len(styles),
            frameon=False,
            fontsize=FONT_SIZE - 1,
        )
        fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)


def draw_rows(
    rows: Sequence[Row], out: Path, xlabel: str, header: str, highlight: int
) -> None:
    """Draw one bar per row with its interval and a note column, save a PDF.

    Parameters
    ----------
    rows:
        The bars, drawn from top to bottom.
    out:
        The PDF to write.
    xlabel:
        The label of the x axis.
    header:
        The title of the note column.
    highlight:
        The index of the row drawn dark (the production variant).
    """
    plt = load_pyplot()
    with plt.rc_context({"font.size": FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.2))
        for position, row in enumerate(rows):
            est = row.estimate
            dark = position == highlight
            ax.barh(
                position,
                est.value * 100,
                height=0.65,
                color=CREST[0] if dark else CREST[3],
                hatch="/////" if dark else "",
                edgecolor="black",
                linewidth=0.5,
            )
            ax.errorbar(
                est.value * 100,
                position,
                xerr=[[(est.value - est.low) * 100], [(est.high - est.value) * 100]],
                color="black",
                linewidth=0.8,
                capsize=2,
            )
            ax.text(
                est.low * 100 - 1.5,
                position,
                f"{est.value:.1%}",
                ha="right",
                va="center",
                fontsize=FONT_SIZE,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"},
            )
            ax.annotate(
                row.note,
                (1.03, position),
                xycoords=("axes fraction", "data"),
                va="center",
                fontsize=FONT_SIZE,
            )
        ax.annotate(
            header,
            (1.03, -0.5),
            xycoords=("axes fraction", "data"),
            va="bottom",
            fontsize=FONT_SIZE - 1,
            style="italic",
        )
        ax.set_yticks(range(len(rows)), [r.label for r in rows])
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel(xlabel)
        fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)


def draw_steps(record: Path, out: Path) -> None:
    """Draw each step alone against the full chain, version-aware and strict."""
    draw_groups(
        step_groups(record),
        [(label, fill, hatch) for _, label, fill, hatch in STEP_SCORINGS],
        out,
        "accuracy on the silver test set (%), standardised over the eras",
        (0, 100),
        True,
    )


def draw_extractors(record: Path, out: Path) -> None:
    """Draw the three extractors in the production chain."""
    draw_rows(
        extractor_rows(record),
        out,
        "duplicate-aware accuracy on the silver test set (%)",
        "difference to Gemma,\ncorrect entries (n=3942)",
        0,
    )


def draw_accuracy(record: Path, out: Path, set_name: str = DEFAULT_SET_NAME) -> None:
    """Draw the accuracy per citation type under three scorings."""
    draw_groups(
        accuracy_groups(record),
        [(label, fill, hatch) for _, label, fill, hatch in SCORINGS],
        out,
        f"accuracy on the {set_name} (%)",
        (0, 105),
        True,
        dev_references(record),
    )


def draw_extractor_types(strata: Sequence[tuple[str, Path]], out: Path) -> None:
    """Draw the version-aware accuracy per citation type of every extractor.

    Parameters
    ----------
    strata:
        The label and the strata file of each extractor, top to bottom
        within a class; at most ``len(EXTRACTOR_STYLES)``.
    out:
        The PDF to write.
    """
    if len(strata) > len(EXTRACTOR_STYLES):
        raise ValueError(f"at most {len(EXTRACTOR_STYLES)} strata files")
    draw_groups(
        extractor_type_groups([path for _, path in strata]),
        [
            (label, fill, hatch)
            # The length check above allows fewer strata than styles.
            for (label, _), (fill, hatch) in zip(strata, EXTRACTOR_STYLES, strict=False)
        ],
        out,
        EXTRACTOR_TYPES_AXIS,
        (0, 105),
        True,
    )


def draw_era(record: Path, out: Path, split: str = "test") -> None:
    """Draw the version-aware accuracy per class for both eras."""
    draw_groups(
        era_groups(record, split),
        [(label, fill, hatch) for _, label, fill, hatch in ERAS],
        out,
        f"version-aware accuracy on the silver {split} set (%), Wilson 95 %",
        (0, 105),
        True,
    )


def draw_judged(record: Path, out: Path) -> None:
    """Draw the accuracy per flag and the false-link rate of the judged set."""
    draw_groups(
        judged_groups(record),
        list(JUDGED_BARS),
        out,
        "judged stratum (%), Wilson 95 %; quota sample, not the real mix",
        (0, 105),
        True,
    )


def draw_robustness(record: Path, out: Path) -> None:
    """Draw the accuracy drop per perturbation family, mild and heavy."""
    draw_groups(
        robustness_groups(record),
        [(label, fill, hatch) for _, label, fill, hatch in LEVELS],
        out,
        "drop of the strict accuracy (percentage points)",
        (-2, 75),
        False,
        anchor=dict(FAMILIES)[ANCHOR_FAMILY],
    )


def draw_synthetic(record: Path, out: Path) -> None:
    """Draw silver against synthetic accuracy per citation type."""
    draw_groups(
        synthetic_groups(record),
        [(label, fill, hatch) for *_, label, fill, hatch in SYNTHETIC_BARS],
        out,
        "accuracy (%); synthetic entries are clean input",
        (0, 105),
        True,
    )


def draw_synthetic_composition(
    record: Path,
    out: Path,
    kind: str,
    width: float = 7.2,
    font: int = FONT_SIZE,
    number_font: int | None = None,
) -> None:
    """Draw per extractor one stacked bar of the outcomes of ``kind``."""
    draw_stacks(
        synthetic_stacks(record, kind),
        synthetic_segments(kind),
        f"{kind} references of the synthetic set",
        out,
        width,
        font,
        number_font,
    )


def draw_stacks(
    stacks: Sequence[Stack],
    segments: Sequence[tuple[str, str, str]],
    xlabel: str,
    out: Path,
    width: float = 7.2,
    font: int = FONT_SIZE,
    number_font: int | None = None,
) -> None:
    """Draw one stacked bar of counts per stack and save a PDF.

    A count is written inside its segment if it fits there; otherwise it is
    written above the bar with an arrow (``label_segments``). The bars all
    hold the same number of references.

    Parameters
    ----------
    stacks:
        The bars, top to bottom; the counts follow the order of ``segments``.
    segments:
        Name, fill and hatch of each segment, left to right. A segment named
        ``error`` that no bar has is left out of bars and legend.
    xlabel:
        The label of the x axis.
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
    total = sum(stacks[0].counts)
    drawn = [
        index
        for index, (name, _, _) in enumerate(segments)
        if name != "error" or any(stack.counts[index] for stack in stacks)
    ]
    with plt.rc_context({"font.size": font}):
        fig, ax = plt.subplots(figsize=(width, STACK_ROW_INCHES * (len(stacks) + 0.4)))
        fig.subplots_adjust(top=1.0, bottom=0.0)
        labels: list[list[SegmentLabel]] = []
        for position, stack in enumerate(stacks):
            left = 0
            row: list[SegmentLabel] = []
            for index in drawn:
                count = stack.counts[index]
                name, fill, hatch = segments[index]
                ax.barh(
                    position,
                    count,
                    left=left,
                    height=STACK_BAR_HEIGHT,
                    color=fill,
                    hatch=hatch,
                    edgecolor="black",
                    linewidth=0.5,
                    label=name if position == 0 else None,
                )
                if count:
                    row.append(SegmentLabel(left, count, f"{count:,}"))
                left += count
            labels.append(row)
        ax.set_yticks(
            range(len(stacks)),
            [stack.label.replace(" (", "\n(") for stack in stacks],
        )
        ax.set_ylim(len(stacks) - 0.4, STACKS_TOP)
        ax.set_xlim(0, total)
        ax.set_xlabel(xlabel)
        for position, row in enumerate(labels):
            label_segments(
                ax,
                position,
                STACK_BAR_HEIGHT,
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


def draw_synthetic_present(record: Path, out: Path) -> None:
    """Draw the outcomes per citation type on the present references."""
    draw_outcome_groups(
        synthetic_present_groups(record),
        list(OUTCOME_SEGMENTS),
        SYNTH_PRESENT_AXIS,
        out,
    )


def draw_synthetic_absent(record: Path, out: Path) -> None:
    """Draw the outcomes per citation type on the absent references."""
    draw_outcome_groups(
        synthetic_absent_groups(record),
        list(OUTCOME_SEGMENTS[1:]),
        SYNTH_ABSENT_AXIS,
        out,
    )


def read_entry_classes(path: Path) -> dict[str, str]:
    """Return the citation type of every entry of a ``strata.jsonl``."""
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {str(row["entry_id"]): str(row["class"]) for row in rows}


def count_outcomes(
    entries: Sequence[BibEntry],
    decisions: Sequence[Decision],
    judge: Judge,
    class_of: dict[str, str],
) -> dict[str, Outcomes]:
    """Count the outcome of every reference per citation type, exactly.

    A reference is an error if its decision has status ``error``, unlinked if
    the status is anything but ``ok``, correct if it is linked and the
    version-aware scoring of the judge says so, and wrong otherwise.

    Parameters
    ----------
    entries:
        The scored references; each has a gold label in the judge.
    decisions:
        The decisions of one run; every entry needs exactly one.
    judge:
        The version-aware scoring rule with the gold labels.
    class_of:
        The citation type of every entry id.

    Returns
    -------
    dict[str, Outcomes]:
        The counts per citation type.

    Raises
    ------
    InvariantError:
        If an entry has no decision, or an entry has no type.
    """
    correct = {
        str(row.entry_id)
        for row in score(entries, decisions, judge)
        if row.is_version_correct
    }
    entry_ids = {str(entry.entry_id) for entry in entries}
    decided = {str(decision.entry_id) for decision in decisions}
    if decided != entry_ids:
        raise InvariantError("the decisions do not cover exactly the entries")
    counts: dict[str, Outcomes] = {}
    for decision in decisions:
        entry_id = str(decision.entry_id)
        if entry_id not in class_of:
            raise InvariantError(f"entry {entry_id} has no citation type")
        if decision.status is DecisionStatus.ERROR:
            step = Outcomes(error=1)
        elif decision.status is not DecisionStatus.OK:
            step = Outcomes(unlinked=1)
        elif entry_id in correct:
            step = Outcomes(correct=1)
        else:
            step = Outcomes(wrong=1)
        name = class_of[entry_id]
        counts[name] = counts.get(name, Outcomes()) + step
    return counts


@dataclass(frozen=True)
class ScoringInputs:
    """The files that score the references of the silver test split.

    ``labels``, ``classes`` and ``entry_classes`` are the gold labels, the
    version classes and the ``strata.jsonl`` (citation type per entry) of the
    F5b record; ``buckets`` and ``version_groups`` are those of the record that
    is drawn. Scoring uses no gold alias map.
    """

    labels: Path
    classes: Path
    entry_classes: Path
    buckets: Path
    version_groups: Path


def read_run_outcomes(
    pipeline: Path, chain: Path | None, inputs: ScoringInputs, split: str = "test"
) -> dict[str, Outcomes]:
    """Count the outcomes per citation type of one run on the labelled entries.

    Parameters
    ----------
    pipeline:
        The pipeline directory of the run; its ``prep/*/<split>/entries.jsonl``
        are the references.
    chain:
        The directory whose ``*/<split>/decisions.jsonl`` are the decisions;
        ``None`` for the chain directory of the extractor figure under
        ``pipeline``.
    inputs:
        The scoring files.
    split:
        The split directory of the chunks.
    """
    gold = read_labels(inputs.labels)
    scoring = read_scoring_buckets(inputs.buckets, inputs.version_groups)
    judge = build_judge(gold, read_version_classes(inputs.classes), scoring, None)
    labelled = {label.entry_id for label in gold}
    decision_root = chain if chain is not None else pipeline / EXTRACTOR_CHAIN
    entries = [
        entry
        for path in sorted(pipeline.glob(f"prep/*/{split}/entries.jsonl"))
        for entry in read_bib_entries(path)
        if entry.entry_id in labelled
    ]
    decisions = [
        decision
        for path in sorted(decision_root.glob(f"*/{split}/decisions.jsonl"))
        for decision in read_decisions(path)
        if decision.entry_id in labelled
    ]
    return count_outcomes(
        entries, decisions, judge, read_entry_classes(inputs.entry_classes)
    )


def total_outcomes(counts: dict[str, Outcomes]) -> Outcomes:
    """Return the outcomes over all citation types."""
    total = Outcomes()
    for item in counts.values():
        total = total + item
    return total


def step_outcome_stacks(
    record: Path, production: Path, inputs: ScoringInputs
) -> list[Stack]:
    """Return one stack of outcomes per variant of the steps figure.

    Parameters
    ----------
    record:
        The ablation record; ``pipeline/<variant>/*/test/decisions.jsonl`` are
        the decisions of each step alone.
    production:
        The pipeline directory of the F5c chain (the full chain, which is not
        in the ablation record), with its prep entries.
    inputs:
        The scoring files; the entries are those of ``production``.
    """
    stacks = []
    for label, variant in STEP_BARS:
        if variant == "production":
            counts = read_run_outcomes(production, None, inputs)
        else:
            counts = read_run_outcomes(
                production, record / "pipeline" / variant, inputs
            )
        stacks.append(Stack(label, total_outcomes(counts).counts()))
    return stacks


def type_outcome_groups(
    bars: Sequence[tuple[str, Path]], inputs: ScoringInputs
) -> list[OutcomeGroup]:
    """Return one group per citation type and one for all references.

    Parameters
    ----------
    bars:
        The label and the pipeline directory of each extractor, top to bottom.
    inputs:
        The scoring files.
    """
    runs = [read_run_outcomes(path, None, inputs) for _, path in bars]
    groups = [
        OutcomeGroup(
            THESIS_CLASS_NAMES[name],
            tuple(
                Stack(label, run.get(name, Outcomes()).counts())
                for (label, _), run in zip(bars, runs, strict=True)
            ),
        )
        for name in THESIS_CLASS_NAMES
        if any(name in run for run in runs)
    ]
    groups.append(
        OutcomeGroup(
            "all references",
            tuple(
                Stack(label, total_outcomes(run).counts())
                for (label, _), run in zip(bars, runs, strict=True)
            ),
        )
    )
    return with_reference_counts(groups)


def draw_outcome_groups(
    groups: Sequence[OutcomeGroup],
    segments: Sequence[tuple[str, str, str]],
    xlabel: str,
    out: Path,
) -> None:
    """Draw 100 %-stacked bars, one per extractor within a group, as a PDF.

    The groups have different bases, so the bars are shares. A share is written
    inside its segment; a segment narrower than ``OUTCOME_MIN_SHARE`` is not
    labelled.

    Parameters
    ----------
    groups:
        The groups, top to bottom; every bar has one count per segment.
    segments:
        Name, fill and hatch of each segment, left to right. A segment named
        ``error`` that no bar has is left out of bars and legend.
    xlabel:
        The label of the x axis.
    out:
        The PDF to write.
    """
    plt = load_pyplot()
    bars_per_group = len(groups[0].bars)
    slots = bars_per_group + OUTCOME_HEADER_GAP
    row_inches = OUTCOME_BAR_INCHES * slots / OUTCOME_BARS_SHARE
    height = OUTCOME_BARS_SHARE / slots
    drawn = [
        index
        for index, (name, _, _) in enumerate(segments)
        if name != "error"
        or any(bar.counts[index] for group in groups for bar in group.bars)
    ]
    with plt.rc_context({"font.size": OUTCOME_FONT}):
        fig, ax = plt.subplots(figsize=(TEXT_WIDTH, row_inches * len(groups)))
        fig.subplots_adjust(top=1.0, bottom=0.0)
        ticks, tick_labels = [], []
        for row, group in enumerate(groups):
            for position, bar in enumerate(group.bars):
                y = (
                    row
                    - 0.5
                    + (1 - OUTCOME_BARS_SHARE)
                    + height * (OUTCOME_HEADER_GAP + position + 0.5)
                )
                total = sum(bar.counts)
                left = 0.0
                for index in drawn:
                    share = 100.0 * bar.counts[index] / total
                    name, fill, hatch = segments[index]
                    ax.barh(
                        y,
                        share,
                        left=left,
                        height=height * 0.98,
                        color=fill,
                        hatch=hatch,
                        edgecolor="black",
                        linewidth=0.5,
                        label=name if row == 0 and position == 0 else None,
                    )
                    if share >= 100.0 * OUTCOME_MIN_SHARE:
                        ax.text(
                            left + share / 2,
                            y,
                            f"{share:.1f}",
                            ha="center",
                            va="center",
                            fontsize=OUTCOME_NUMBER_FONT,
                            bbox={
                                "boxstyle": "square,pad=0",
                                "fc": "white",
                                "ec": "none",
                            },
                        )
                    left += share
                ticks.append(y)
                tick_labels.append(bar.label.split(" (")[0])
            ax.text(
                0,
                row
                - 0.5
                + (1 - OUTCOME_BARS_SHARE)
                + height * (OUTCOME_HEADER_GAP - 0.2),
                group.label,
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="bottom",
                fontsize=OUTCOME_HEADER_FONT,
            )
        ax.set_yticks(ticks, tick_labels, fontsize=OUTCOME_TICK_FONT)
        ax.tick_params(axis="y", length=2)
        ax.set_ylim(len(groups) - 0.5, -0.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel(xlabel)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(drawn),
            frameon=False,
            fontsize=OUTCOME_FONT,
            columnspacing=1.2,
            handlelength=1.4,
        )
        fig.savefig(
            out, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None}
        )
        plt.close(fig)


def draw_type_stacks(
    stacks: Sequence[Stack],
    segments: Sequence[tuple[str, str, str]],
    xlabel: str,
    out: Path,
) -> None:
    """Draw one 100 %-stacked bar per stack, with its label as the tick.

    A share is written inside its segment if the text fits into it.
    Otherwise it is written beside the segment with a short arrow that points
    at it: to the right of the bar for the last segment, else inside the
    segment to its left. A segment named ``error`` that no bar has is left out
    of bars and legend.

    Parameters
    ----------
    stacks:
        The bars, top to bottom; the counts follow the order of ``segments``.
    segments:
        Name, fill and hatch of each segment, left to right.
    xlabel:
        The label of the x axis.
    out:
        The PDF to write.
    """
    plt = load_pyplot()
    drawn = [
        index
        for index, (name, _, _) in enumerate(segments)
        if name != "error" or any(stack.counts[index] for stack in stacks)
    ]
    axes_inches = TEXT_WIDTH * (TYPE_STACKS_AXES_RIGHT - TYPES_AXES_LEFT)
    with plt.rc_context({"font.size": OUTCOME_FONT}):
        fig, ax = plt.subplots(
            figsize=(TEXT_WIDTH, TYPE_ROW_INCHES * (len(stacks) + 0.2))
        )
        fig.subplots_adjust(
            top=1.0, bottom=0.0, left=TYPES_AXES_LEFT, right=TYPE_STACKS_AXES_RIGHT
        )
        for position, stack in enumerate(stacks):
            total = sum(stack.counts)
            left = 0.0
            last = max(index for index in drawn if stack.counts[index])
            for index in drawn:
                share = 100.0 * stack.counts[index] / total
                name, fill, hatch = segments[index]
                ax.barh(
                    position,
                    share,
                    left=left,
                    height=TYPE_BAR_HEIGHT,
                    color=fill,
                    hatch=hatch,
                    edgecolor="black",
                    linewidth=0.5,
                    label=name if position == 0 else None,
                )
                text = f"{share:.1f}"
                width = 100.0 * (0.065 * len(text) + 0.05) / axes_inches
                if share >= width:
                    ax.text(
                        left + share / 2,
                        position,
                        text,
                        ha="center",
                        va="center",
                        fontsize=OUTCOME_NUMBER_FONT + 1,
                        fontweight="bold",
                        bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none"},
                    )
                elif share > 0:
                    at_end = index == last
                    ax.annotate(
                        text,
                        xy=(left + share / 2, position),
                        xytext=(
                            left + share + ARROW_LABEL_GAP
                            if at_end
                            else left - ARROW_LABEL_GAP,
                            position,
                        ),
                        ha="left" if at_end else "right",
                        va="center",
                        fontsize=OUTCOME_NUMBER_FONT + 1,
                        fontweight="bold",
                        annotation_clip=False,
                        bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none"},
                        arrowprops={
                            "arrowstyle": "->",
                            "lw": 0.6,
                            "shrinkA": 0,
                            "shrinkB": 0,
                        },
                    )
                left += share
        ax.set_yticks(range(len(stacks)), [stack.label for stack in stacks])
        ax.set_ylim(len(stacks) - 0.4, -0.6)
        ax.set_xlim(0, 100)
        ax.set_xlabel(xlabel)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=len(drawn),
            frameon=False,
            fontsize=OUTCOME_FONT - 1,
            columnspacing=1.2,
            handlelength=1.4,
        )
        fig.savefig(
            out, bbox_inches="tight", pad_inches=0.03, metadata={"CreationDate": None}
        )
        plt.close(fig)


def type_stacks(extractor: tuple[str, Path], inputs: ScoringInputs) -> list[Stack]:
    """Return one bar per citation type and one for all references.

    Parameters
    ----------
    extractor:
        The label and the pipeline directory of the extractor.
    inputs:
        The scoring files.
    """
    return [
        Stack(group.label, group.bars[0].counts)
        for group in type_outcome_groups([extractor], inputs)
    ]


def draw_types_silver(
    extractor: tuple[str, Path], inputs: ScoringInputs, out: Path
) -> None:
    """Draw the outcomes of one extractor per citation type, in percent."""
    draw_type_stacks(
        type_stacks(extractor, inputs),
        list(OUTCOME_SEGMENTS),
        TYPES_SILVER_AXIS,
        out,
    )


def draw_steps_outcomes(
    record: Path, production: Path, inputs: ScoringInputs, out: Path
) -> None:
    """Draw the outcomes of each step alone and of the full chain, in counts."""
    draw_stacks(
        step_outcome_stacks(record, production, inputs),
        list(OUTCOME_SEGMENTS),
        STEPS_OUTCOMES_AXIS,
        out,
        STEPS_WIDTH,
        OUTCOME_FONT,
    )


def draw_type_outcomes(
    bars: Sequence[tuple[str, Path]], inputs: ScoringInputs, out: Path
) -> None:
    """Draw the outcomes per citation type and extractor, in percent."""
    draw_outcome_groups(
        type_outcome_groups(bars, inputs),
        list(OUTCOME_SEGMENTS),
        TYPE_OUTCOMES_AXIS,
        out,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="PlotSilver", description=__doc__)
    commands = parser.add_subparsers(dest="figure", required=True)
    for name, text in (
        ("accuracy", "accuracy per citation type"),
        ("robustness", "accuracy drop per perturbation family"),
        ("synthetic", "silver against synthetic per citation type"),
        ("steps", "each step alone against the full chain"),
        ("extractors", "Gemma, Llama and GROBID in the production chain"),
        ("era", "accuracy per class, split by era (HPC record)"),
        ("judged", "per-flag accuracy and false-link rate (HPC record)"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--record", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "accuracy":
            command.add_argument("--set-name", default=DEFAULT_SET_NAME)
        if name == "era":
            command.add_argument("--split", choices=("test", "dev"), default="test")
    for name, text in (
        ("synthetic-present", "accuracy per type on the present references"),
        ("synthetic-absent", "absent references linked anyway"),
        ("types-synthetic", "present and absent outcomes per type of Gemma"),
        ("synthetic-composition", "stacked outcomes per extractor"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--record", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "synthetic-composition":
            command.add_argument("--kind", choices=("present", "absent"), required=True)
            command.add_argument("--width", type=float, default=7.2)
            command.add_argument("--font", type=int, default=FONT_SIZE)
            command.add_argument("--number-font", type=int, default=None)
    types = commands.add_parser(
        "extractor-types", help="version-aware accuracy per type and extractor"
    )
    types.add_argument(
        "--strata",
        action="append",
        required=True,
        metavar="LABEL=FILE",
        help="the strata file of one extractor (repeatable, top to bottom)",
    )
    types.add_argument("--out", type=Path, required=True)
    for name, text in (
        ("steps-outcomes", "outcomes of each step alone and the full chain"),
        ("type-outcomes", "outcomes per citation type and extractor"),
        ("types-silver", "outcomes per citation type of one extractor"),
        ("extractor-table", "correct share per type, silver and synthetic"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--classes", type=Path, required=True)
        command.add_argument("--entry-classes", type=Path, required=True)
        command.add_argument("--buckets", type=Path, required=True)
        command.add_argument("--version-groups", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "extractor-table":
            command.add_argument("--record", type=Path, required=True)
            command.add_argument(
                "--bar",
                action="append",
                required=True,
                metavar="LABEL=PIPELINE",
                help="the pipeline directory of one extractor (repeatable)",
            )
        elif name == "steps-outcomes":
            command.add_argument("--record", type=Path, required=True)
            command.add_argument(
                "--production",
                type=Path,
                required=True,
                help="pipeline directory of the full chain (F5c)",
            )
        else:
            command.add_argument(
                "--bar",
                action="append",
                required=True,
                metavar="LABEL=PIPELINE",
                help="the pipeline directory of one extractor (repeatable)",
            )
    return parser


def parse_strata(values: Sequence[str]) -> list[tuple[str, Path]]:
    """Split each ``LABEL=FILE`` of ``--strata`` into the label and the file.

    Raises
    ------
    ValueError:
        If a value has no ``=`` or an empty label.
    """
    strata = []
    for value in values:
        label, separator, path = value.partition("=")
        if not separator or not label:
            raise ValueError(f"--strata expects LABEL=FILE, got {value!r}")
        strata.append((label, Path(path)))
    return strata


def main(argv: Sequence[str]) -> int:
    """Parse ``argv`` and write the requested figure as PDF.

    Returns
    -------
    int:
        The process exit code; 1 if matplotlib is missing.
    """
    args = build_parser().parse_args(argv)
    if args.figure in (
        "steps-outcomes",
        "type-outcomes",
        "types-silver",
        "extractor-table",
    ):
        inputs = ScoringInputs(
            args.labels,
            args.classes,
            args.entry_classes,
            args.buckets,
            args.version_groups,
        )
        try:
            if args.figure == "steps-outcomes":
                draw_steps_outcomes(args.record, args.production, inputs, args.out)
            elif args.figure == "extractor-table":
                write_extractor_table(
                    parse_strata(args.bar), args.record, inputs, args.out
                )
            elif args.figure == "types-silver":
                (extractor,) = parse_strata(args.bar)
                draw_types_silver(extractor, inputs, args.out)
            else:
                draw_type_outcomes(parse_strata(args.bar), inputs, args.out)
        except ImportError as error:
            print(
                f"matplotlib is needed: uv sync --group plots ({error})",
                file=sys.stderr,
            )
            return 1
        return 0
    if args.figure == "extractor-types":
        try:
            draw_extractor_types(parse_strata(args.strata), args.out)
        except ImportError as error:
            print(
                f"matplotlib is needed: uv sync --group plots ({error})",
                file=sys.stderr,
            )
            return 1
        return 0
    extra: dict[str, object] = {}
    if args.figure == "accuracy":
        extra["set_name"] = args.set_name
    if args.figure == "era":
        extra["split"] = args.split
    if args.figure == "synthetic-composition":
        extra["kind"] = args.kind
        extra["width"] = args.width
        extra["font"] = args.font
        extra["number_font"] = args.number_font
    draw_by_name: dict[str, Callable[..., None]] = {
        "accuracy": draw_accuracy,
        "era": draw_era,
        "judged": draw_judged,
        "robustness": draw_robustness,
        "synthetic": draw_synthetic,
        "steps": draw_steps,
        "extractors": draw_extractors,
        "synthetic-present": draw_synthetic_present,
        "synthetic-absent": draw_synthetic_absent,
        "synthetic-composition": draw_synthetic_composition,
        "types-synthetic": draw_types_synthetic,
    }
    try:
        draw_by_name[args.figure](args.record, args.out, **extra)
    except ImportError as error:
        print(f"matplotlib is needed: uv sync --group plots ({error})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
