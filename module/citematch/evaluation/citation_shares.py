"""Estimate the shares of reference types with a paper bootstrap.

Hand tools only. ``estimate_shares`` turns weighted labels into shares with
confidence intervals. The weight of an entry is the number of references of
its paper divided by the number of its entries that were looked at (a
Horvitz-Thompson weight), so that a sample with few entries per paper still
estimates the share among all references of the corpus. A labelled
subsample is handled by post-stratification: each stratum counts with its
total weight, and the labels of the subsample give the mix inside the
stratum. The confidence interval is a percentile interval of a bootstrap
that resamples whole papers, because the references of one paper share a
citing style and are not independent.

Calibration. ``estimate_calibrated_shares`` corrects the shares of the rule
labels with a hand-check table, which counts for each predicted class what
the hand check found. The corrected share of a class is the sum over the
predicted classes of the predicted share times the hand-checked share of that
class in the predicted class. The interval also redraws the rows of the
table.

The module follows the import rules for package code: it imports ``core``
only.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from citematch.core.constants import LOWER_QUANTILE, UPPER_QUANTILE
from citematch.core.contracts import CitematchError, InvariantError


class TypeLabelError(CitematchError):
    """A hand-check table cannot be used."""


@dataclass(frozen=True)
class ShareRecord:
    """One weighted label, the input of ``estimate_shares``.

    Attributes
    ----------
    paper_id:
        The citing paper; whole papers are resampled by the bootstrap.
    stratum:
        The stratum of the entry. Use ``SINGLE_STRATUM`` without strata.
    weight:
        The weight of the entry.
    label:
        The label of the entry, or ``None`` if the entry is not in the
        labelled subsample of its stratum.
    """

    paper_id: str
    stratum: str
    weight: float
    label: str | None


@dataclass(frozen=True)
class ShareEstimate:
    """A share with the percentile interval of the paper bootstrap."""

    share: float
    low: float
    high: float


@dataclass(frozen=True)
class ShareTable:
    """The shares of all classes and the bootstrap that produced the intervals.

    Attributes
    ----------
    estimates:
        One estimate per class, in the order of the given classes.
    valid_replicates:
        The number of bootstrap replicates that entered the intervals.
    requested_replicates:
        The number of replicates that were drawn. A replicate is dropped if
        it contains a stratum without any labelled entry.
    """

    estimates: dict[str, ShareEstimate]
    valid_replicates: int
    requested_replicates: int


# ---------------------------------------------------------------- shares


@dataclass
class _PaperTotals:
    """What one paper contributes to the stratified ratio estimator."""

    stratum_weight: dict[str, float]
    labelled_weight: dict[str, float]
    label_weight: dict[str, dict[str, float]]


def _group_by_paper(
    records: Iterable[ShareRecord], classes: Sequence[str]
) -> list[_PaperTotals]:
    """Sum the weights of each paper, per stratum and per label."""
    known = set(classes)
    papers: dict[str, _PaperTotals] = {}
    for record in records:
        if record.weight <= 0:
            raise InvariantError("an entry weight must be positive")
        totals = papers.setdefault(
            record.paper_id, _PaperTotals(defaultdict(float), defaultdict(float), {})
        )
        totals.stratum_weight[record.stratum] += record.weight
        if record.label is None:
            continue
        if record.label not in known:
            raise InvariantError(f"unknown class {record.label!r}")
        totals.labelled_weight[record.stratum] += record.weight
        per_label = totals.label_weight.setdefault(record.stratum, defaultdict(float))
        per_label[record.label] += record.weight
    return list(papers.values())


def _combine(
    papers: Iterable[_PaperTotals], classes: Sequence[str]
) -> dict[str, float] | None:
    """Compute the shares of the given papers, or ``None`` if a stratum is blind.

    A stratum is blind if it has weight but none of its entries is labelled;
    its mix is unknown, so no share can be given.
    """
    stratum_weight: dict[str, float] = defaultdict(float)
    labelled_weight: dict[str, float] = defaultdict(float)
    label_weight: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for paper in papers:
        for stratum, weight in paper.stratum_weight.items():
            stratum_weight[stratum] += weight
        for stratum, weight in paper.labelled_weight.items():
            labelled_weight[stratum] += weight
        for stratum, per_label in paper.label_weight.items():
            for label, weight in per_label.items():
                label_weight[stratum][label] += weight
    total = sum(stratum_weight.values())
    if total <= 0:
        raise InvariantError("there are no entries to estimate shares from")
    shares = dict.fromkeys(classes, 0.0)
    for stratum, weight in stratum_weight.items():
        if labelled_weight[stratum] <= 0:
            return None
        for label in classes:
            shares[label] += (
                weight * label_weight[stratum][label] / labelled_weight[stratum]
            )
    return {label: value / total for label, value in shares.items()}


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Return the ``q`` quantile of sorted values, by linear interpolation."""
    position = q * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (
        position - low
    )


def _draw_replicates(
    papers: Sequence[_PaperTotals],
    classes: Sequence[str],
    n_boot: int,
    rng: random.Random,
) -> list[dict[str, float] | None]:
    """Resample whole papers with replacement and compute the shares each time."""
    return [
        _combine(rng.choices(papers, k=len(papers)), classes) for _ in range(n_boot)
    ]


def _summarise(
    point: Mapping[str, float],
    replicates: Sequence[Mapping[str, float]],
    n_requested: int,
) -> ShareTable:
    """Combine the point estimate and the replicates into a ``ShareTable``."""
    if not replicates:
        raise InvariantError("no bootstrap replicate was usable")
    estimates: dict[str, ShareEstimate] = {}
    for label, share in point.items():
        values = sorted(r[label] for r in replicates)
        estimates[label] = ShareEstimate(
            share, _quantile(values, LOWER_QUANTILE), _quantile(values, UPPER_QUANTILE)
        )
    return ShareTable(estimates, len(replicates), n_requested)


def estimate_shares(
    records: Iterable[ShareRecord],
    classes: Sequence[str],
    n_boot: int,
    seed: int,
) -> ShareTable:
    """Estimate the weighted share of each class with a paper bootstrap.

    The share of a class is the sum over the strata of the stratum weight
    times the weighted share of the class among the labelled entries of the
    stratum, divided by the total weight. With one stratum and all entries
    labelled this is the weighted share of the class.

    Parameters
    ----------
    records:
        One record per entry, labelled or not.
    classes:
        All possible labels; the shares are reported for these, in order.
    n_boot:
        The number of bootstrap replicates.
    seed:
        The seed of the resampling.

    Raises
    ------
    InvariantError:
        If a stratum has weight but no labelled entry, or a label is not in
        ``classes``, or a weight is not positive.
    """
    papers = _group_by_paper(records, classes)
    point = _combine(papers, classes)
    if point is None:
        raise InvariantError("a stratum has entries but none of them is labelled")
    drawn = _draw_replicates(papers, classes, n_boot, random.Random(seed))
    return _summarise(point, [r for r in drawn if r is not None], n_boot)


# ---------------------------------------------------------------- calibration

type HandCheckTable = Mapping[str, Mapping[str, int]]


def _row_shares(
    table: HandCheckTable, predicted: Sequence[str], classes: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Turn the counts of the hand-check table into shares per predicted class.

    Raises
    ------
    TypeLabelError:
        If a predicted class has no row or an empty row, or a row names a
        class that is not in ``classes``, or a count is negative.
    """
    known = set(classes)
    rows: dict[str, dict[str, float]] = {}
    for name in predicted:
        counts = table.get(name)
        if not counts or sum(counts.values()) <= 0:
            raise TypeLabelError(f"the hand-check table has no entries for {name!r}")
        if set(counts) - known or min(counts.values()) < 0:
            raise TypeLabelError(f"the hand-check row {name!r} is invalid")
        total = sum(counts.values())
        rows[name] = {c: counts.get(c, 0) / total for c in classes}
    return rows


def calibrate_shares(
    predicted: Mapping[str, float],
    table: HandCheckTable,
    classes: Sequence[str],
) -> dict[str, float]:
    """Correct predicted shares with a hand-check table.

    Parameters
    ----------
    predicted:
        The predicted share of each predicted class.
    table:
        For each predicted class, how often the hand check found each true
        class.
    classes:
        All true classes.

    Returns
    -------
    dict[str, float]
        The corrected share of each true class. They add up to the sum of the
        predicted shares.

    Raises
    ------
    TypeLabelError:
        If the table lacks a row for a predicted class with a positive share.
    """
    present = [name for name, share in predicted.items() if share > 0]
    rows = _row_shares(table, present, classes)
    return {
        c: sum(predicted[name] * rows[name][c] for name in present) for c in classes
    }


def _redraw_table(
    table: HandCheckTable, rng: random.Random
) -> dict[str, dict[str, int]]:
    """Redraw each row of the table from its own shares, keeping the row total."""
    redrawn: dict[str, dict[str, int]] = {}
    for name, counts in table.items():
        labels = sorted(counts)
        total = sum(counts.values())
        if total <= 0:
            redrawn[name] = dict(counts)
            continue
        draws = rng.choices(labels, weights=[counts[c] for c in labels], k=total)
        redrawn[name] = {c: draws.count(c) for c in labels}
    return redrawn


def estimate_calibrated_shares(
    records: Iterable[ShareRecord],
    table: HandCheckTable,
    classes: Sequence[str],
    n_boot: int,
    seed: int,
) -> ShareTable:
    """Estimate the true share of each class from predicted labels and a table.

    The records carry the predicted class of every entry (one stratum, all
    labelled). Each bootstrap replicate resamples the papers and redraws the
    rows of the hand-check table, so the interval covers both the sampling of
    papers and the finite size of the hand check.

    Raises
    ------
    TypeLabelError:
        If the table lacks a row for a predicted class that occurs.
    """
    papers = _group_by_paper(records, classes)
    point = _combine(papers, classes)
    if point is None:
        raise InvariantError("every entry must carry a predicted class")
    estimate = calibrate_shares(point, table, classes)
    rng = random.Random(seed)
    replicates: list[Mapping[str, float]] = []
    for predicted in _draw_replicates(papers, classes, n_boot, rng):
        if predicted is None:
            continue
        redrawn = _redraw_table(table, rng)
        replicates.append(calibrate_shares(predicted, redrawn, classes))
    return _summarise(estimate, replicates, n_boot)
