"""Score a run on the silver set per stratum and reweight to the real mix, by hand.

This tool answers the question: how often does the pipeline find the right
work for each kind of reference, and what does that mean for the references of
real arXiv papers? It is not part of the pipeline. It reads the decisions of
one run on the silver set and the strata file of that set, and it scores the
decisions with the rule of ``citematch.evaluation.scoring`` that
``Evaluate.py`` uses too (gold labels, version classes, identity buckets and
the optional alias map), so the correctness of an entry is the same as in the
other metrics files.

The strata file is JSONL with one object per entry of the set: ``entry_id``,
``class`` (the stratum, for example a target type or the negative class) and
``axes`` (an object that maps an axis name such as ``form`` to the value of
this entry). The distribution file is the ``report.json`` of
``tools/dataset/ClassifyEntries.py``. Its axis ``--class-axis`` (default
``rule_target``) gives the real share of each class; its other axes are
compared with the set.

Reported figures, all with the paper as the bootstrap cluster (the part of the
entry id before ``#``):

- per class: the number of entries and of papers, the version-aware (primary),
  the duplicate-aware and the strict accuracy, each with its Wilson interval
  and a percentile bootstrap interval. Under ``MIN_ENTRIES_FOR_INTERVAL``
  entries no interval is given, only the point value. Strict accepts the gold
  work (and its identity bucket) only; version-aware also the members of the
  version classes (``--classes``, the twins that an identifier links) and,
  with ``--version-groups``, the version group of the gold work;
  duplicate-aware also the members of the duplicate classes
  (``--duplicate-classes``, ``tools/dataset/BuildDuplicateClasses.py``: the
  same title, first author and a year within two). Without a duplicate file
  the duplicate-aware figure equals the version-aware one. With ``--works``
  (a works file that holds every gold and linked record, such as the
  ``works-extended.jsonl.gz`` of ``ExtendCorpus.py``) the same-title lenient
  figure is added: a link also counts if the linked record's title is the
  gold record's title (``citematch.evaluation.lenient``: similarity ratio of
  at least ``LENIENT_TITLE_RATIO`` on the normalised titles), whatever the
  authors. It is an upper bound and never lower than the duplicate-aware
  figure. Without ``--works`` it equals the duplicate-aware one.
- overall: the direct standardisation ``sum over c of p_real(c) * acc(c)``
  over the classes of the set that have a real share, and the coverage, the
  sum of those real shares. ``overall`` is the standardised sum divided by the
  coverage, so it is an accuracy over the covered part of the real
  distribution; classes of the real distribution that the set lacks are not
  extrapolated. The set of classes is fixed by the full sample: a covered
  class that has no entries in a bootstrap draw enters that draw with its
  rate in the full sample, so every draw estimates the same quantity. This
  plug-in slightly understates the variance of sparse classes and cells;
  ``draws_with_empty_cell`` counts the draws in which it happened. With
  ``--joint-entries`` (the ``entries.jsonl[.gz]``
  of ``ClassifyEntries.py``, which has the class axis and the form of every
  real entry) the same sum is also taken over the cells class x form
  (``cell_*`` figures and a ``cells`` table, each with its own coverage), so
  that a set with more title-less entries than the real mix is corrected for
  the form too.
- the era headline (``--entry-years``, needs ``--joint-entries``): the
  accuracy standardised over the era bins ``HEADLINE_ERA_BINS`` of the
  citing paper. Within each bin the cell figure is taken with the real cell
  shares of that bin, and the bins are weighted by the real share of the
  references of that bin (the weights of the joint entries, by their
  ``year``). The ``era_*`` figures carry bootstrap intervals from the same
  draws, and an ``era_bins`` table gives the figures of every bin. The
  entry-years file is JSONL with ``entry_id`` and ``year`` (such as the
  ``silver_meta.jsonl`` of ``BuildSilverSet.py``); every positive entry
  needs a year inside a bin, and every bin needs entries.
- the false-link rate of the natural negatives: the share of the entries of
  the negative class (``--negative-class``, default ``N2``) that the run
  linked. These entries have no gold label and are not scored otherwise.
- precision as a mixture, ``P = pi_pos * acc / (pi_pos * link_pos + pi_neg *
  falselink)``, with ``acc`` and ``link_pos`` standardised over the positive
  classes and ``pi_neg`` the estimated real share of references that are
  absent from OpenAlex (``--pi-neg``, a fixed number: the interval covers the
  sampling of the set, not the uncertainty of ``pi_neg``).
- an axis table: for each axis the share in the set against the real share,
  the difference in percentage points and whether it lies within
  ``--tolerance`` (default 5).

Bootstrap intervals are the 2.5 and 97.5 per cent quantiles of the draws,
interpolated linearly between order statistics (the inclusive method of
``statistics.quantiles``), so both ends are picked symmetrically.

Buckets that ``BuildIdentityBuckets.py`` marked with a sidecar file require
their version groups (``read_scoring_buckets``); the SHA-256 of the groups is
then written as ``version_groups_sha256``.

Every entry of the strata file must be in the entries and have a decision
slot; every entry that is not of the negative class must have a gold label,
and a negative entry must not have one. Violations are ``InvariantError``.

Output: a text summary on standard output and, with ``--out``, the same
numbers as one JSON file. Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import statistics
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from citematch.core.constants import (
    HEADLINE_ERA_BINS,
    MIN_ENTRIES_FOR_INTERVAL,
    STRATA_CLASS_AXIS,
    STRATA_NEGATIVE_CLASS,
    STRATA_RESAMPLES,
    STRATA_SEED,
    STRATA_TOLERANCE_PP,
)
from citematch.core.contracts import (
    BibEntry,
    Decision,
    EntryId,
    GoldLabel,
    InvariantError,
    RecordFormatError,
)
from citematch.evaluation.lenient import is_same_title, read_work_titles
from citematch.evaluation.scoring import (
    EvalRow,
    build_judge,
    read_alias_map,
    read_scoring_buckets,
    score,
    wilson,
)
from citematch.storage.jsonl import (
    open_atomic_text,
    read_bib_entries,
    read_decisions,
    read_labels,
    read_version_classes,
)

# entries, version correct, strict correct, linked, duplicate, lenient
_COUNT_FIELDS = 6
_CELL_SEPARATOR = "|"
_CELL_PREFIX = "cell_"
_ERA_PREFIX = "era_"
_ERA_SEPARATOR = "@"
# The key of a bootstrap draw that holds the number of covered classes and
# cells without entries in that draw.
_EMPTY_KEY = "empty_cells"
# The 2.5 and 97.5 per cent quantiles are the first and last of 39 cut points.
_QUANTILE_PARTS = 40
# The scored figures, as name and count field.
_FIGURE_FIELDS = (("version", 1), ("duplicate", 4), ("lenient", 5), ("strict", 2))


@dataclass(frozen=True)
class StrataSettings:
    """The numbers and names that steer the evaluation, not the files it reads.

    Attributes
    ----------
    class_axis:
        The axis of the distribution report that gives the real class shares.
    negative:
        The class of the natural negatives.
    pi_neg:
        The estimated real share of references that are absent from OpenAlex,
        or ``None`` for no precision figure.
    tolerance_pp:
        The largest difference in percentage points between the set and the
        real share of an axis value that still counts as within tolerance.
    resamples:
        The number of bootstrap draws.
    seed:
        The seed of the bootstrap.
    form_axis:
        The axis of the strata file that gives the form of an entry, the
        second part of a cell.
    """

    class_axis: str = STRATA_CLASS_AXIS
    negative: str = STRATA_NEGATIVE_CLASS
    pi_neg: float | None = None
    tolerance_pp: float = STRATA_TOLERANCE_PP
    resamples: int = STRATA_RESAMPLES
    seed: int = STRATA_SEED
    form_axis: str = "form"


@dataclass(frozen=True)
class StrataInputs:
    """The files that one evaluation reads.

    Attributes
    ----------
    entries_paths, decisions_paths:
        The bibliography entries and the decisions of the run.
    labels_path, classes_path, buckets_path, strata_path, distribution_path:
        The gold labels, the version classes, the identity buckets, the
        strata file and the distribution report.
    alias_path:
        The optional alias map of the scoring.
    duplicate_classes_path:
        Adds the duplicate-aware scoring.
    joint_entries_path:
        Adds the standardisation over class x form cells.
    works_path:
        Adds the same-title lenient scoring.
    version_groups_path:
        Adds the version groups to the scoring; buckets with a sidecar
        require it.
    entry_years_path:
        Adds the era headline and needs ``joint_entries_path``.
    """

    entries_paths: Sequence[Path]
    decisions_paths: Sequence[Path]
    labels_path: Path
    classes_path: Path
    buckets_path: Path
    strata_path: Path
    distribution_path: Path
    alias_path: Path | None = None
    duplicate_classes_path: Path | None = None
    joint_entries_path: Path | None = None
    works_path: Path | None = None
    version_groups_path: Path | None = None
    entry_years_path: Path | None = None


@dataclass(frozen=True)
class RealShares:
    """The real distribution that the set is reweighted to.

    Attributes
    ----------
    classes:
        The real share of every class.
    axes:
        For every axis and value the real share with its interval.
    cells:
        The real share of every ``class|form`` cell; switches on the
        standardisation over cells.
    eras:
        The era bins as ``read_joint_era_shares`` returns them; switches on
        the era headline.
    """

    classes: Mapping[str, float]
    axes: Mapping[str, Mapping[str, tuple[float, float, float]]]
    cells: Mapping[str, float] | None = None
    eras: Mapping[str, tuple[float, Mapping[str, float]]] | None = None


@dataclass(frozen=True)
class Outcome:
    """What the run did with one entry of the silver set.

    Attributes
    ----------
    paper_id:
        The citing paper, the bootstrap cluster.
    stratum:
        The class of the entry in the strata file.
    is_version_correct, is_strict_correct:
        The scoring of the decision; always false for a negative entry.
    is_linked:
        Whether the decision chose a work.
    is_duplicate_correct:
        The duplicate-aware scoring; ``None`` means the same as
        ``is_version_correct``.
    cell:
        The class x form cell of the entry; ``None`` means the stratum alone
        (a negative entry has no cell of its own).
    is_lenient_correct:
        The same-title lenient scoring; ``None`` means the same as the
        duplicate-aware scoring.
    era_bin:
        The era bin of the citing paper for the era headline; ``None`` if
        the entry takes no part in it.
    """

    paper_id: str
    stratum: str
    is_version_correct: bool
    is_strict_correct: bool
    is_linked: bool
    is_duplicate_correct: bool | None = None
    cell: str | None = None
    is_lenient_correct: bool | None = None
    era_bin: str | None = None

    def is_duplicate_hit(self) -> bool:
        """Return the duplicate-aware correctness."""
        if self.is_duplicate_correct is None:
            return self.is_version_correct
        return self.is_duplicate_correct

    def is_lenient_hit(self) -> bool:
        """Return the same-title lenient correctness."""
        if self.is_lenient_correct is None:
            return self.is_duplicate_hit()
        return self.is_lenient_correct


@dataclass(frozen=True)
class StrataRow:
    """One line of the strata file."""

    entry_id: EntryId
    stratum: str
    axes: Mapping[str, str]


def read_strata(path: Path) -> list[StrataRow]:
    """Read the strata file.

    Raises
    ------
    RecordFormatError:
        If a line is not a JSON object with ``entry_id``, ``class`` and
        ``axes``, or an entry appears twice.
    """
    rows: list[StrataRow] = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            entry = str(raw["entry_id"])
            axes = {str(k): str(v) for k, v in dict(raw.get("axes", {})).items()}
            row = StrataRow(EntryId(entry), str(raw["class"]), axes)
        except (ValueError, KeyError, TypeError) as error:
            raise RecordFormatError(path, number, "bad strata line") from error
        if entry in seen:
            raise RecordFormatError(path, number, f"entry {entry} twice")
        seen.add(entry)
        rows.append(row)
    return rows


def read_distribution(
    path: Path, class_axis: str
) -> tuple[dict[str, float], dict[str, dict[str, tuple[float, float, float]]]]:
    """Read the real shares from a ``ClassifyEntries`` report.

    Returns
    -------
    tuple:
        The real share of each class of ``class_axis``, and for every axis of
        the report the map from value to ``(share, low, high)``.

    Raises
    ------
    RecordFormatError:
        If the class axis is not in the report.
    """
    report = json.loads(path.read_text(encoding="utf-8"))
    axes: dict[str, dict[str, tuple[float, float, float]]] = {}
    for name, body in report.items():
        if isinstance(body, dict) and isinstance(body.get("shares"), dict):
            axes[name] = {
                value: (float(e["share"]), float(e["low"]), float(e["high"]))
                for value, e in body["shares"].items()
            }
    if class_axis not in axes:
        raise RecordFormatError(path, 0, f"no axis {class_axis}")
    return {c: v[0] for c, v in axes[class_axis].items()}, axes


def read_joint_shares(
    path: Path, class_axis: str, form_axis: str
) -> dict[str, float]:
    """Read the real share of each class x form cell from a ``ClassifyEntries`` file.

    The file is ``entries.jsonl`` (or ``.gz``): one object per real entry with
    a ``weight`` and the values of ``class_axis`` and ``form_axis``. The key of
    a cell is ``class|form``.

    Raises
    ------
    RecordFormatError:
        If a line lacks the weight or one of the two axes, or the weights
        sum to zero.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    total = 0.0
    weights: dict[str, float] = defaultdict(float)
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                weight = float(raw["weight"])
                cell = f"{raw[class_axis]}{_CELL_SEPARATOR}{raw[form_axis]}"
            except (ValueError, KeyError, TypeError) as error:
                raise RecordFormatError(path, number, "bad entries line") from error
            weights[cell] += weight
            total += weight
    if total <= 0:
        raise RecordFormatError(path, 0, "no weight")
    return {cell: w / total for cell, w in weights.items()}


def get_era_bin(year: int) -> str | None:
    """Return the name of the era bin of ``HEADLINE_ERA_BINS`` that holds a year."""
    for name, first, last in HEADLINE_ERA_BINS:
        if first <= year and (last is None or year <= last):
            return name
    return None


def read_joint_era_shares(
    path: Path, class_axis: str, form_axis: str
) -> dict[str, tuple[float, dict[str, float]]]:
    """Read the real share of each era bin and the cell shares inside it.

    The file is the one of ``read_joint_shares``; every line also needs the
    ``year`` of its citing paper.

    Returns
    -------
    dict[str, tuple[float, dict[str, float]]]:
        For every bin of ``HEADLINE_ERA_BINS``, in their order, the share of
        the total weight that falls into the bin and the share of each cell
        ``class|form`` within the bin.

    Raises
    ------
    RecordFormatError:
        If a line lacks the weight, an axis or the year, a year lies outside
        every bin, or a bin has no weight.
    """
    opener = gzip.open if path.suffix == ".gz" else open
    weights: dict[str, dict[str, float]] = {
        b[0]: defaultdict(float) for b in HEADLINE_ERA_BINS
    }
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                weight = float(raw["weight"])
                cell = f"{raw[class_axis]}{_CELL_SEPARATOR}{raw[form_axis]}"
                era = get_era_bin(int(raw["year"]))
            except (ValueError, KeyError, TypeError) as error:
                raise RecordFormatError(path, number, "bad entries line") from error
            if era is None:
                raise RecordFormatError(path, number, "year outside every era bin")
            weights[era][cell] += weight
    total = sum(sum(cells.values()) for cells in weights.values())
    out: dict[str, tuple[float, dict[str, float]]] = {}
    for era, cells in weights.items():
        weight = sum(cells.values())
        if weight <= 0:
            raise RecordFormatError(path, 0, f"no weight in era bin {era}")
        out[era] = (weight / total, {c: w / weight for c, w in cells.items()})
    return out


def read_entry_years(path: Path) -> dict[EntryId, int]:
    """Read the year of the citing paper of every entry from a JSONL file.

    Raises
    ------
    RecordFormatError:
        If a line lacks ``entry_id`` or an integer ``year``.
    """
    years: dict[EntryId, int] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            years[EntryId(str(raw["entry_id"]))] = int(raw["year"])
        except (ValueError, KeyError, TypeError) as error:
            raise RecordFormatError(path, number, "bad entry-years line") from error
    return years


def _tally(
    outcomes: Sequence[Outcome], by_cell: bool = False, by_era: bool = False
) -> dict[str, list[int]]:
    """Count entries and the version, strict, link, duplicate and lenient hits.

    With ``by_cell`` the groups are the class x form cells of the outcomes
    instead of the classes. With ``by_era`` they are the cells within the
    era bins, keyed ``bin@class|form``, over the outcomes that have a bin.
    """
    counts: dict[str, list[int]] = defaultdict(lambda: [0] * _COUNT_FIELDS)
    for o in outcomes:
        if by_era:
            if o.era_bin is None:
                continue
            key = f"{o.era_bin}{_ERA_SEPARATOR}{o.cell or o.stratum}"
        else:
            key = (o.cell or o.stratum) if by_cell else o.stratum
        c = counts[key]
        c[0] += 1
        c[1] += o.is_version_correct
        c[2] += o.is_strict_correct
        c[3] += o.is_linked
        c[4] += o.is_duplicate_hit()
        c[5] += o.is_lenient_hit()
    return counts


def _standardise(
    counts: Mapping[str, Sequence[int]],
    real: Mapping[str, float],
    negative: str,
    field: int,
    fixed: Mapping[str, Sequence[int]] | None = None,
) -> tuple[float, float] | None:
    """Return ``(sum p * rate, coverage)`` over the covered positive classes.

    ``field`` selects the count: 1 version correct, 2 strict correct, 3
    linked, 4 duplicate correct, 5 lenient correct. Returns ``None`` if no
    class is covered. With ``fixed`` (the counts of the full sample, for a
    bootstrap draw) the covered classes are those of ``fixed``, and a
    covered class without entries in ``counts`` contributes its rate in
    ``fixed``, so the estimand does not change between draws.
    """
    weighted = coverage = 0.0
    for name, basis in (counts if fixed is None else fixed).items():
        if name == negative or name not in real or basis[0] == 0:
            continue
        c = counts.get(name)
        if c is None or c[0] == 0:
            c = basis
        weighted += real[name] * c[field] / c[0]
        coverage += real[name]
    return (weighted, coverage) if coverage > 0 else None


def _count_empty(
    counts: Mapping[str, Sequence[int]],
    fixed: Mapping[str, Sequence[int]],
    real: Mapping[str, float],
    negative: str,
) -> int:
    """Return how many covered classes of ``fixed`` have no entries in ``counts``."""
    return sum(
        1
        for name, basis in fixed.items()
        if name != negative
        and name in real
        and basis[0] > 0
        and not (name in counts and counts[name][0] > 0)
    )


def _precision(
    acc: float | None, link: float | None, fake: float | None, pi_neg: float
) -> float | None:
    """Return the mixture precision, or ``None`` if a part or the sum is missing."""
    if acc is None or link is None or fake is None:
        return None
    pi_pos = 1.0 - pi_neg
    denominator = pi_pos * link + pi_neg * fake
    return pi_pos * acc / denominator if denominator > 0 else None


def point_figures(
    counts: Mapping[str, Sequence[int]],
    real: Mapping[str, float],
    negative: str,
    pi_neg: float | None,
    fixed: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, float | None]:
    """Compute the overall figures of one set of counts.

    ``fixed`` holds the counts of the full sample in a bootstrap draw (see
    ``_standardise``).

    Returns
    -------
    dict[str, float | None]:
        ``overall_version``, ``overall_duplicate``, ``overall_lenient``,
        ``overall_strict``
        (standardised, divided by the coverage), ``coverage``,
        ``link_rate_pos``, ``falselink`` and, with ``pi_neg``,
        ``precision_version``, ``precision_duplicate``, ``precision_lenient`` and
        ``precision_strict``.
        A figure that cannot be computed is ``None``.
    """
    version = _standardise(counts, real, negative, 1, fixed)
    strict = _standardise(counts, real, negative, 2, fixed)
    duplicate = _standardise(counts, real, negative, 4, fixed)
    lenient = _standardise(counts, real, negative, 5, fixed)
    linked = _standardise(counts, real, negative, 3, fixed)
    neg = counts.get(negative)
    fake = neg[3] / neg[0] if neg and neg[0] else None
    out: dict[str, float | None] = {
        "overall_version": version[0] / version[1] if version else None,
        "overall_duplicate": duplicate[0] / duplicate[1] if duplicate else None,
        "overall_lenient": lenient[0] / lenient[1] if lenient else None,
        "overall_strict": strict[0] / strict[1] if strict else None,
        "coverage": version[1] if version else None,
        "link_rate_pos": linked[0] / linked[1] if linked else None,
        "falselink": fake,
    }
    if pi_neg is not None:
        out["precision_version"] = _precision(
            out["overall_version"], out["link_rate_pos"], fake, pi_neg
        )
        out["precision_duplicate"] = _precision(
            out["overall_duplicate"], out["link_rate_pos"], fake, pi_neg
        )
        out["precision_lenient"] = _precision(
            out["overall_lenient"], out["link_rate_pos"], fake, pi_neg
        )
        out["precision_strict"] = _precision(
            out["overall_strict"], out["link_rate_pos"], fake, pi_neg
        )
    return out


def cell_figures(
    cells: Mapping[str, Sequence[int]],
    cell_real: Mapping[str, float],
    negative: str,
    fixed: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, float | None]:
    """Standardise over the class x form cells.

    ``fixed`` holds the cell counts of the full sample in a bootstrap draw
    (see ``_standardise``).

    Returns
    -------
    dict[str, float | None]:
        ``cell_overall_version``, ``cell_overall_duplicate``,
        ``cell_overall_lenient``, ``cell_overall_strict`` and ``cell_coverage``,
        the real share of the
        cells of the set.
    """
    out: dict[str, float | None] = {}
    for name, field in _FIGURE_FIELDS:
        got = _standardise(cells, cell_real, negative, field, fixed)
        out[f"{_CELL_PREFIX}overall_{name}"] = got[0] / got[1] if got else None
        if name == "version":
            out[f"{_CELL_PREFIX}coverage"] = got[1] if got else None
    return out


def _era_part(
    counts: Mapping[str, Sequence[int]], era: str
) -> dict[str, Sequence[int]]:
    """Return the cell counts of one era bin, keyed by the cell alone."""
    prefix = f"{era}{_ERA_SEPARATOR}"
    return {k[len(prefix):]: c for k, c in counts.items() if k.startswith(prefix)}


def era_bin_figures(
    era_cells: Mapping[str, Sequence[int]],
    era_real: Mapping[str, tuple[float, Mapping[str, float]]],
    negative: str,
    fixed: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, dict[str, float | None]]:
    """Standardise over the cells within every era bin.

    Returns
    -------
    dict[str, dict[str, float | None]]:
        For every bin the figures of ``cell_figures`` (with the cell shares
        of that bin) and ``real_share``, the share of the bin.
    """
    out: dict[str, dict[str, float | None]] = {}
    for era, (share, cell_real) in era_real.items():
        part_fixed = None if fixed is None else _era_part(fixed, era)
        figures = cell_figures(
            _era_part(era_cells, era), cell_real, negative, part_fixed
        )
        out[era] = {"real_share": share, **figures}
    return out


def era_figures(
    era_cells: Mapping[str, Sequence[int]],
    era_real: Mapping[str, tuple[float, Mapping[str, float]]],
    negative: str,
    fixed: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, float | None]:
    """Weight the cell figures of the era bins with the real share of each bin.

    Returns
    -------
    dict[str, float | None]:
        ``era_overall_version``, ``era_overall_duplicate``,
        ``era_overall_lenient`` and ``era_overall_strict``. A figure is
        ``None`` if a bin has no covered cell.
    """
    bins = era_bin_figures(era_cells, era_real, negative, fixed)
    out: dict[str, float | None] = {}
    for name, _ in _FIGURE_FIELDS:
        key = f"{_CELL_PREFIX}overall_{name}"
        parts = [(b["real_share"], b[key]) for b in bins.values()]
        value: float | None = None
        if all(share is not None and v is not None for share, v in parts):
            value = sum(float(share or 0) * float(v or 0) for share, v in parts)
        out[f"{_ERA_PREFIX}overall_{name}"] = value
    return out


def _percentile_interval(draws: Sequence[float]) -> tuple[float, float] | None:
    """Return the 2.5 and 97.5 per cent quantiles of the draws, if any.

    The quantiles interpolate linearly between the order statistics (the
    inclusive method of ``statistics.quantiles``), so the two ends are
    picked symmetrically.
    """
    if not draws:
        return None
    if len(draws) == 1:
        return draws[0], draws[0]
    cuts = statistics.quantiles(draws, n=_QUANTILE_PARTS, method="inclusive")
    return cuts[0], cuts[-1]


def _interval_dict(
    hits: int, n: int, boot: Sequence[float], with_interval: bool
) -> dict[str, object]:
    """Combine the point value, the Wilson and the bootstrap interval."""
    wil = wilson(hits, n) if with_interval else None
    pct = _percentile_interval(boot) if with_interval else None
    return {
        "value": hits / n if n else None,
        "wilson": None if wil is None else [wil.low, wil.high],
        "bootstrap": None if pct is None else list(pct),
    }


# Counts per class, per cell and per era cell, each as ``_tally`` returns them.
_Tables = tuple[
    dict[str, list[int]], dict[str, list[int]], dict[str, list[int]]
]


def _tally_all(outcomes: Sequence[Outcome]) -> _Tables:
    """Return the class, cell and era tallies of the outcomes."""
    return _tally(outcomes), _tally(outcomes, True), _tally(outcomes, by_era=True)


def _empty_table() -> dict[str, list[int]]:
    """Return an empty tally in which a missing name starts with zero counts."""
    return defaultdict(lambda: [0] * _COUNT_FIELDS)


def _resample(per_paper: Sequence[_Tables], rng: random.Random) -> _Tables:
    """Draw as many papers as there are, with replacement, and add their tallies."""
    drawn: _Tables = (_empty_table(), _empty_table(), _empty_table())
    for _ in per_paper:
        pick = per_paper[rng.randrange(len(per_paper))]
        for table, grouped in zip(drawn, pick, strict=True):
            for name, c in grouped.items():
                for i in range(_COUNT_FIELDS):
                    table[name][i] += c[i]
    return drawn


def _class_rates(total: Mapping[str, Sequence[int]]) -> dict[str, dict[str, float]]:
    """Return the per-class rates of one bootstrap draw, for classes with entries."""
    return {
        name: {
            "version": c[1] / c[0],
            "strict": c[2] / c[0],
            "duplicate": c[4] / c[0],
            "lenient": c[5] / c[0],
        }
        for name, c in total.items()
        if c[0]
    }


def _draw_figures(
    draw: _Tables, full: _Tables, real: RealShares, settings: StrataSettings
) -> dict[str, float | None]:
    """Return the overall figures of one bootstrap draw, with ``empty_cells``."""
    total, cells, eras = draw
    full_total, full_cells, full_eras = full
    negative = settings.negative
    figures = point_figures(total, real.classes, negative, settings.pi_neg, full_total)
    empty = _count_empty(total, full_total, real.classes, negative)
    if real.cells is not None:
        figures.update(cell_figures(cells, real.cells, negative, full_cells))
        empty += _count_empty(cells, full_cells, real.cells, negative)
    if real.eras is not None:
        figures.update(era_figures(eras, real.eras, negative, full_eras))
        for era, (_, era_cells) in real.eras.items():
            empty += _count_empty(
                _era_part(eras, era), _era_part(full_eras, era), era_cells, negative
            )
    figures[_EMPTY_KEY] = float(empty)
    return figures


def bootstrap_draws(
    outcomes: Sequence[Outcome], real: RealShares, settings: StrataSettings
) -> tuple[list[dict[str, dict[str, float]]], list[dict[str, float | None]]]:
    """Resample the citing papers with replacement and recompute the figures.

    The classes and cells that enter the standardisation are those covered
    by the full sample; one without entries in a draw enters with its rate
    in the full sample (see ``_standardise``).

    Returns
    -------
    tuple:
        For every draw the per-class rates (``version``, ``strict`` per class
        that has entries) and the overall figures of ``point_figures``. With
        ``real.cells`` the overall figures also hold the standardisation over
        the cells, under the keys of ``cell_figures``, and with ``real.eras``
        the era figures of ``era_figures``. The overall figures of a draw
        also hold ``empty_cells``, the number of covered classes and cells
        without entries in that draw.
    """
    papers: dict[str, list[Outcome]] = defaultdict(list)
    for o in outcomes:
        papers[o.paper_id].append(o)
    per_paper = [_tally_all(group) for group in papers.values()]
    full = _tally_all(outcomes)
    rng = random.Random(settings.seed)
    class_draws: list[dict[str, dict[str, float]]] = []
    overall_draws: list[dict[str, float | None]] = []
    for _ in range(settings.resamples):
        draw = _resample(per_paper, rng)
        class_draws.append(_class_rates(draw[0]))
        overall_draws.append(_draw_figures(draw, full, real, settings))
    return class_draws, overall_draws


def axis_table(
    rows: Sequence[StrataRow],
    real_axes: Mapping[str, Mapping[str, tuple[float, float, float]]],
    tolerance_pp: float,
) -> dict[str, list[dict[str, object]]]:
    """Compare the share of every axis in the set with the real share.

    Only axes that both the strata file and the distribution report are
    compared. A value missing on one side has share 0 there.
    """
    table: dict[str, list[dict[str, object]]] = {}
    for axis, real in real_axes.items():
        values = [r.axes[axis] for r in rows if axis in r.axes]
        if not values:
            continue
        lines: list[dict[str, object]] = []
        for value in sorted(set(values) | set(real)):
            ours = values.count(value) / len(values)
            share, low, high = real.get(value, (0.0, 0.0, 0.0))
            diff = (ours - share) * 100
            lines.append(
                {
                    "value": value,
                    "set_share": ours,
                    "real_share": share,
                    "real_low": low,
                    "real_high": high,
                    "difference_pp": diff,
                    "within_tolerance": abs(diff) <= tolerance_pp,
                }
            )
        table[axis] = lines
    return table


def _check_era_bins(
    outcomes: Sequence[Outcome], era_real: Mapping[str, object], negative: str
) -> None:
    """Raise if an era bin of the real distribution has no positive entry."""
    filled = {o.era_bin for o in outcomes if o.stratum != negative}
    for era in era_real:
        if era not in filled:
            raise InvariantError(f"era bin {era} has no entries in the set")


def _class_report(
    counts: Mapping[str, Sequence[int]],
    outcomes: Sequence[Outcome],
    class_draws: Sequence[Mapping[str, Mapping[str, float]]],
    real: Mapping[str, float],
    negative: str,
) -> dict[str, object]:
    """Return the per-class figures with Wilson and bootstrap intervals."""
    papers_of: dict[str, set[str]] = defaultdict(set)
    for o in outcomes:
        papers_of[o.stratum].add(o.paper_id)
    classes: dict[str, object] = {}
    for name in sorted(counts):
        n, _version, _strict, linked = (counts[name][i] for i in (0, 1, 2, 3))
        big = n >= MIN_ENTRIES_FOR_INTERVAL
        entry: dict[str, object] = {
            "n": n,
            "n_papers": len(papers_of[name]),
            "real_share": real.get(name),
            "has_interval": big,
        }
        if name != negative:
            for key, field, figure in (
                ("version_aware", 1, "version"),
                ("duplicate_aware", 4, "duplicate"),
                ("lenient_title", 5, "lenient"),
                ("strict", 2, "strict"),
            ):
                entry[key] = _interval_dict(
                    counts[name][field],
                    n,
                    [d[name][figure] for d in class_draws if name in d],
                    big,
                )
        entry["linked"] = linked
        classes[name] = entry
    return classes


def _overall_report(
    point: Mapping[str, float | None],
    overall_draws: Sequence[Mapping[str, float | None]],
    counts: Mapping[str, Sequence[int]],
    negative: str,
) -> dict[str, object]:
    """Return every overall figure with its bootstrap interval."""
    n_pos = sum(c[0] for name, c in counts.items() if name != negative)
    n_neg = counts[negative][0] if negative in counts else 0
    overall: dict[str, object] = {}
    for key, value in point.items():
        draws = [d[key] for d in overall_draws if d[key] is not None]
        pct = _percentile_interval([float(x) for x in draws if x is not None])
        n_basis = n_neg if key == "falselink" else n_pos
        has = n_basis >= MIN_ENTRIES_FOR_INTERVAL
        overall[key] = {
            "value": value,
            "bootstrap": list(pct) if pct is not None and has else None,
        }
    return overall


def _negative_report(
    counts: Mapping[str, Sequence[int]],
    overall_draws: Sequence[Mapping[str, float | None]],
    negative: str,
) -> dict[str, object]:
    """Return the false-link rate of the natural negatives."""
    neg = counts.get(negative)
    return {
        "class": negative,
        "n": neg[0] if neg else 0,
        "n_linked": neg[3] if neg else 0,
        "falselink": _interval_dict(
            neg[3] if neg else 0,
            neg[0] if neg else 0,
            [d["falselink"] for d in overall_draws if d["falselink"] is not None],
            neg is not None and neg[0] >= MIN_ENTRIES_FOR_INTERVAL,
        ),
    }


def _era_table(
    era_cells: Mapping[str, Sequence[int]],
    era_real: Mapping[str, tuple[float, Mapping[str, float]]],
    negative: str,
) -> dict[str, object]:
    """Return the figures and the entry count of every era bin."""
    table: dict[str, object] = {}
    for era, figures in era_bin_figures(era_cells, era_real, negative).items():
        part = _era_part(era_cells, era)
        table[era] = {"n": sum(c[0] for c in part.values()), **figures}
    return table


def _cell_table(
    cells: Mapping[str, Sequence[int]],
    cell_real: Mapping[str, float],
    negative: str,
) -> dict[str, object]:
    """Return the figures of every class x form cell of the positives."""
    table: dict[str, object] = {}
    for name in sorted(cells):
        n, version, strict, _, duplicate, lenient = cells[name]
        if name != negative:
            table[name] = {
                "n": n,
                "real_share": cell_real.get(name),
                "version_aware": version / n,
                "duplicate_aware": duplicate / n,
                "lenient_title": lenient / n,
                "strict": strict / n,
            }
    return table


def evaluate_strata(
    outcomes: Sequence[Outcome],
    rows: Sequence[StrataRow],
    real: RealShares,
    settings: StrataSettings,
    has_duplicate_classes: bool = False,
) -> dict[str, object]:
    """Compute the whole report from the outcomes of a run.

    ``real.cells`` maps ``class|form`` to the real share of that cell; it
    switches on the standardisation over cells. ``real.eras`` (see
    ``read_joint_era_shares``) switches on the era headline; the outcomes
    then carry their era bin.

    Raises
    ------
    InvariantError:
        If ``real.eras`` is given and an era bin has no positive entry.

    Returns
    -------
    dict[str, object]:
        ``classes`` (per-class figures), ``overall`` (standardised figures
        with bootstrap intervals), ``negative`` (false-link rate) and
        ``axes`` (the share table). See the module docstring.
    """
    negative = settings.negative
    counts = _tally(outcomes)
    if real.eras is not None:
        _check_era_bins(outcomes, real.eras, negative)
    class_draws, overall_draws = bootstrap_draws(outcomes, real, settings)
    classes = _class_report(counts, outcomes, class_draws, real.classes, negative)

    point = point_figures(counts, real.classes, negative, settings.pi_neg)
    cells = _tally(outcomes, True)
    if real.cells is not None:
        point.update(cell_figures(cells, real.cells, negative))
    era_cells = _tally(outcomes, by_era=True)
    if real.eras is not None:
        point.update(era_figures(era_cells, real.eras, negative))
    overall = _overall_report(point, overall_draws, counts, negative)
    return {
        "has_duplicate_classes": has_duplicate_classes,
        "cells": (
            _cell_table(cells, real.cells, negative) if real.cells is not None else {}
        ),
        "era_bins": (
            _era_table(era_cells, real.eras, negative) if real.eras is not None else {}
        ),
        "draws_with_empty_cell": sum(
            1 for d in overall_draws if (d.get(_EMPTY_KEY) or 0) > 0
        ),
        "n": len(outcomes),
        "n_papers": len({o.paper_id for o in outcomes}),
        "resamples": settings.resamples,
        "seed": settings.seed,
        "pi_neg": settings.pi_neg,
        "min_entries_for_interval": MIN_ENTRIES_FOR_INTERVAL,
        "classes": classes,
        "overall": overall,
        "negative": _negative_report(counts, overall_draws, negative),
        "axes": axis_table(rows, real.axes, settings.tolerance_pp),
    }


def _fmt(value: object) -> str:
    """Format a number or ``-`` for text output."""
    return "-" if value is None else f"{float(str(value)):.3f}"


def _fmt_interval(interval: object) -> str:
    """Format a two-number interval or an empty string."""
    if not isinstance(interval, list):
        return ""
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]"


def format_text(report: Mapping[str, object]) -> str:
    """Render the report as a readable text summary."""
    lines = [f"entries {report['n']}, papers {report['n_papers']}", "", "per class"]
    classes = report["classes"]
    assert isinstance(classes, dict)
    for name, c in classes.items():
        text = f"  {name}: n={c['n']} papers={c['n_papers']}"
        if "version_aware" in c:
            va, st = c["version_aware"], c["strict"]
            text += (
                f" version={_fmt(va['value'])} wilson={_fmt_interval(va['wilson'])}"
                f" boot={_fmt_interval(va['bootstrap'])}"
                f" duplicate={_fmt(c['duplicate_aware']['value'])}"
                f" boot={_fmt_interval(c['duplicate_aware']['bootstrap'])}"
                f" lenient={_fmt(c['lenient_title']['value'])}"
                f" boot={_fmt_interval(c['lenient_title']['bootstrap'])}"
                f" strict={_fmt(st['value'])}"
            )
        if not c["has_interval"]:
            text += f" (no interval: n < {MIN_ENTRIES_FOR_INTERVAL})"
        lines.append(text)
    lines += [
        "",
        "overall (standardised to the real shares, renormalised to the covered "
        "classes; coverage = real share they cover)",
    ]
    overall = report["overall"]
    assert isinstance(overall, dict)
    for key, o in overall.items():
        lines.append(f"  {key}: {_fmt(o['value'])} {_fmt_interval(o['bootstrap'])}")
    lines.append(f"  draws with an empty cell: {report['draws_with_empty_cell']}")
    era_bins = report["era_bins"]
    assert isinstance(era_bins, dict)
    if era_bins:
        lines += ["", "era bins (real share, n, cell version / strict)"]
        for era, figures in era_bins.items():
            lines.append(
                f"  {era}: real={_fmt(figures['real_share'])} n={figures['n']}"
                f" {_fmt(figures['cell_overall_version'])}"
                f" / {_fmt(figures['cell_overall_strict'])}"
            )
    cells = report["cells"]
    assert isinstance(cells, dict)
    if cells:
        lines += ["", "cells class|form (version / duplicate / lenient / strict)"]
        for name, cell in cells.items():
            lines.append(
                f"  {name}: n={cell['n']} real={_fmt(cell['real_share'])}"
                f" {_fmt(cell['version_aware'])} / {_fmt(cell['duplicate_aware'])}"
                f" / {_fmt(cell['lenient_title'])} / {_fmt(cell['strict'])}"
            )
    neg = report["negative"]
    assert isinstance(neg, dict)
    lines += [
        "",
        f"negatives {neg['class']}: n={neg['n']} linked={neg['n_linked']}"
        f" false-link rate={_fmt(neg['falselink']['value'])}"
        f" wilson={_fmt_interval(neg['falselink']['wilson'])}",
        "",
        "axes (set vs real, pp difference)",
    ]
    axes = report["axes"]
    assert isinstance(axes, dict)
    for axis, values in axes.items():
        lines.append(f"  {axis}")
        for v in values:
            flag = "ok" if v["within_tolerance"] else "OUT"
            lines.append(
                f"    {v['value']}: set={v['set_share']:.3f} real={v['real_share']:.3f}"
                f" diff={v['difference_pp']:+.1f} pp {flag}"
            )
    return "\n".join(lines)


def _score_lenient(
    labels: Sequence[GoldLabel],
    decisions: Sequence[Decision],
    works_path: Path | None,
    scored_duplicate: Mapping[EntryId, EvalRow],
) -> dict[EntryId, bool]:
    """Score every labelled entry under the same-title lenient rule.

    An entry is right if the duplicate-aware scoring says so or if the
    linked OpenAlex record has the title of the gold record. A work that is
    not in ``works_path`` or has no title never matches by title.
    """
    if works_path is None:
        return {}
    titles = read_work_titles(works_path)
    gold = {lab.entry_id: lab.work_id for lab in labels}
    out: dict[EntryId, bool] = {}
    for d in decisions:
        key = gold.get(d.entry_id)
        if key is None:
            continue
        hit = scored_duplicate[d.entry_id].is_version_correct if (
            d.entry_id in scored_duplicate
        ) else False
        if not hit and d.work_id is not None:
            a, b = titles.get(key.value), titles.get(d.work_id.value)
            hit = a is not None and b is not None and is_same_title(a, b)
        out[d.entry_id] = hit
    return out


@dataclass(frozen=True)
class _ScoredSet:
    """What the scoring says about the entries of the set, by entry id."""

    scored: Mapping[EntryId, EvalRow]
    scored_duplicate: Mapping[EntryId, EvalRow]
    linked: Mapping[EntryId, bool]
    lenient: Mapping[EntryId, bool]


def _read_set(
    inputs: StrataInputs, negative: str
) -> tuple[list[BibEntry], list[Decision], list[StrataRow], list[GoldLabel]]:
    """Read entries, decisions, strata and labels and check that they agree.

    Raises
    ------
    InvariantError:
        If a strata entry is not in the entries, a negative has a label or
        another entry has none.
    """
    entries = [e for p in inputs.entries_paths for e in read_bib_entries(p)]
    decisions = [d for p in inputs.decisions_paths for d in read_decisions(p)]
    rows = read_strata(inputs.strata_path)
    known = {e.entry_id for e in entries}
    for r in rows:
        if r.entry_id not in known:
            raise InvariantError(f"strata entry {r.entry_id} is not in the entries")
    in_set = {r.entry_id for r in rows}
    labels = [lab for lab in read_labels(inputs.labels_path) if lab.entry_id in in_set]
    labelled = {lab.entry_id for lab in labels}
    for r in rows:
        if (r.stratum == negative) == (r.entry_id in labelled):
            raise InvariantError(
                f"entry {r.entry_id}: a negative has no label, every other has one"
            )
    return entries, decisions, rows, labels


def _score_set(
    inputs: StrataInputs,
    entries: Sequence[BibEntry],
    decisions: Sequence[Decision],
    rows: Sequence[StrataRow],
    labels: Sequence[GoldLabel],
) -> tuple[_ScoredSet, str | None]:
    """Score the decisions of the set with the version-aware and duplicate judges.

    Returns
    -------
    tuple:
        The scoring of every entry and the SHA-256 of the version groups, or
        ``None`` if the buckets need none.
    """
    aliases = read_alias_map(inputs.alias_path) if inputs.alias_path else None
    scoring = read_scoring_buckets(inputs.buckets_path, inputs.version_groups_path)
    classes = read_version_classes(inputs.classes_path)
    judge = build_judge(labels, classes, scoring, aliases)
    duplicate_judge = judge
    if inputs.duplicate_classes_path is not None:
        duplicate = read_version_classes(inputs.duplicate_classes_path)
        duplicate_judge = build_judge(labels, [*classes, *duplicate], scoring, aliases)
    in_set = {r.entry_id for r in rows}
    labelled = {lab.entry_id for lab in labels}
    set_decisions = [d for d in decisions if d.entry_id in in_set]
    positives = [e for e in entries if e.entry_id in in_set and e.entry_id in labelled]
    positive_decisions = [d for d in set_decisions if d.entry_id in labelled]
    scored_duplicate = {
        r.entry_id: r for r in score(positives, positive_decisions, duplicate_judge)
    }
    scored_set = _ScoredSet(
        scored={r.entry_id: r for r in score(positives, positive_decisions, judge)},
        scored_duplicate=scored_duplicate,
        linked={d.entry_id: d.work_id is not None for d in set_decisions},
        lenient=_score_lenient(
            labels, set_decisions, inputs.works_path, scored_duplicate
        ),
    )
    return scored_set, scoring.version_groups_sha256


def _build_outcomes(
    rows: Sequence[StrataRow],
    scored_set: _ScoredSet,
    inputs: StrataInputs,
    settings: StrataSettings,
) -> list[Outcome]:
    """Join the strata rows with their scoring, cell and era bin.

    Raises
    ------
    InvariantError:
        If the era headline is on and a positive entry has no year inside an
        era bin.
    """
    negative = settings.negative
    years = (
        read_entry_years(inputs.entry_years_path) if inputs.entry_years_path else None
    )
    outcomes = []
    for r in rows:
        s = scored_set.scored.get(r.entry_id)
        d = scored_set.scored_duplicate.get(r.entry_id)
        cell = None
        if inputs.joint_entries_path is not None and r.stratum != negative:
            cell = f"{r.stratum}{_CELL_SEPARATOR}{r.axes.get(settings.form_axis, '')}"
        era_bin = None
        if years is not None and r.stratum != negative:
            year = years.get(r.entry_id)
            era_bin = None if year is None else get_era_bin(year)
            if era_bin is None:
                raise InvariantError(f"entry {r.entry_id} has no year in an era bin")
        outcomes.append(
            Outcome(
                r.entry_id.split("#")[0],
                r.stratum,
                bool(s and s.is_version_correct),
                bool(s and s.is_strict_correct),
                scored_set.linked.get(r.entry_id, False),
                bool(d and d.is_version_correct),
                cell,
                scored_set.lenient.get(r.entry_id) if inputs.works_path else None,
                era_bin,
            )
        )
    return outcomes


def _read_real_shares(inputs: StrataInputs, settings: StrataSettings) -> RealShares:
    """Read the real distribution, with the cells and eras that were asked for."""
    classes, axes = read_distribution(inputs.distribution_path, settings.class_axis)
    joint = inputs.joint_entries_path
    if joint is None:
        return RealShares(classes, axes)
    cells = read_joint_shares(joint, settings.class_axis, settings.form_axis)
    eras = (
        read_joint_era_shares(joint, settings.class_axis, settings.form_axis)
        if inputs.entry_years_path is not None
        else None
    )
    return RealShares(classes, axes, cells, eras)


def run(inputs: StrataInputs, settings: StrataSettings) -> dict[str, object]:
    """Read every input, score the decisions and build the report.

    The optional files of ``inputs`` switch on the duplicate-aware scoring,
    the standardisation over cells, the same-title lenient scoring, the
    version groups and the era headline. Buckets with a sidecar require the
    version groups, and the report then holds ``version_groups_sha256``.

    Raises
    ------
    InvariantError:
        If the strata, entries and labels do not agree (see the module
        docstring), the buckets need other version groups, the era
        headline lacks the joint entries, or a positive entry has no year
        inside an era bin.
    """
    if inputs.entry_years_path is not None and inputs.joint_entries_path is None:
        raise InvariantError("the era headline (--entry-years) needs --joint-entries")
    entries, decisions, rows, labels = _read_set(inputs, settings.negative)
    scored_set, groups_sha256 = _score_set(inputs, entries, decisions, rows, labels)
    outcomes = _build_outcomes(rows, scored_set, inputs, settings)
    real = _read_real_shares(inputs, settings)
    report = evaluate_strata(
        outcomes, rows, real, settings, inputs.duplicate_classes_path is not None
    )
    if groups_sha256 is not None:
        report["version_groups_sha256"] = groups_sha256
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="EvaluateStrata")
    parser.add_argument("--entries", type=Path, nargs="+", required=True)
    parser.add_argument("--decisions", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--buckets", type=Path, required=True)
    parser.add_argument("--version-groups", type=Path, default=None)
    parser.add_argument("--duplicate-classes", type=Path, default=None)
    parser.add_argument("--joint-entries", type=Path, default=None)
    parser.add_argument(
        "--entry-years",
        type=Path,
        default=None,
        help="JSONL of entry_id and year; adds the era headline",
    )
    parser.add_argument("--form-axis", default="form")
    parser.add_argument("--works", type=Path, default=None)
    parser.add_argument("--alias-map", type=Path, default=None)
    parser.add_argument("--strata", type=Path, required=True)
    parser.add_argument("--distribution", type=Path, required=True)
    parser.add_argument("--class-axis", default=STRATA_CLASS_AXIS)
    parser.add_argument("--negative-class", default=STRATA_NEGATIVE_CLASS)
    parser.add_argument("--pi-neg", type=float, default=None)
    parser.add_argument("--tolerance", type=float, default=STRATA_TOLERANCE_PP)
    parser.add_argument("--resamples", type=int, default=STRATA_RESAMPLES)
    parser.add_argument("--seed", type=int, default=STRATA_SEED)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, evaluate, print the summary and optionally write JSON.

    Returns
    -------
    int:
        The process exit code: 0 on success.
    """
    args = build_parser().parse_args(argv)
    inputs = StrataInputs(
        entries_paths=args.entries,
        decisions_paths=args.decisions,
        labels_path=args.labels,
        classes_path=args.classes,
        buckets_path=args.buckets,
        strata_path=args.strata,
        distribution_path=args.distribution,
        alias_path=args.alias_map,
        duplicate_classes_path=args.duplicate_classes,
        joint_entries_path=args.joint_entries,
        works_path=args.works,
        version_groups_path=args.version_groups,
        entry_years_path=args.entry_years,
    )
    settings = StrataSettings(
        class_axis=args.class_axis,
        negative=args.negative_class,
        pi_neg=args.pi_neg,
        tolerance_pp=args.tolerance,
        resamples=args.resamples,
        seed=args.seed,
        form_axis=args.form_axis,
    )
    report = run(inputs, settings)
    print(format_text(report))
    if args.out is not None:
        with open_atomic_text(args.out) as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
