"""Render figures from recorded pipeline runs (by-hand tool, not a pipeline stage).

The tool reads the files of one or more finished runs, scores them against
the gold labels and draws the figures of the evaluation chapter. It holds
its own logic and imports no other tool; the scoring rule, the Wilson
interval and the gold ranks come from ``citematch.evaluation.scoring``, which
``tools/evaluation/Evaluate.py`` and ``tools/evaluation/EvaluateRecall.py`` also use.

A run is a pipeline directory (``results/``) with
``<tag>/<year>/<chunk>/decisions.jsonl`` and, if the run had ``keep_top_k``,
``<tag>/<year>/<chunk>/retrievals.jsonl``. The tag names the retrieval
variant. The entries come from ``--entries`` or, by
default, from ``prep/*/*/entries.jsonl`` of each run. An overlay
(``--overlay NAME=DIR``, repeatable per run, applied in order) replaces the
decisions and retrievals of the tags it contains in the run of the same name;
its directory is laid out like a run.

Scoring follows ``Evaluate.py`` and ``EvaluateRecall.py``. A key is judged by
its identity bucket (a key without a bucket is its own identity); it is
strictly right if it is the identity of the gold work, and right
version-aware if it is also the identity of a member of the gold work's
version class. The rank of an entry is the 1-based file position of the first
matching candidate. The denominator is always all entries; the "titled"
subset holds the entries whose retrieval status is ok (the entries with a
usable title), whether or not they have candidates.

Figures are drawn only if their inputs are present: ``recall`` (recall at k
per retrieval variant), ``accuracy`` (accuracy per variant),
``ablation`` (accuracy per run, needs two runs), ``quality_time``
(accuracy against retrieval wall time, needs ``--benchmarks``) and
``outcomes`` (counts of correct, wrong, not linked and failed entries). Every
figure is written as PNG and PDF, and ``summary.json`` holds every plotted
number. Matplotlib is imported lazily (``uv sync --group plots``); the scoring
works without it.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from citematch.core.constants import RECALL_CUTOFFS
from citematch.core.contracts import (
    Decision,
    DecisionStatus,
    EntryId,
    InvariantError,
    RetrievalResult,
    RetrievalStatus,
)
from citematch.evaluation import plotting
from citematch.evaluation.palette import crest
from citematch.evaluation.scoring import (
    Interval,
    Judge,
    build_judge,
    rank_entries,
    read_alias_map,
    read_scoring_buckets,
    recall_table,
    wilson,
)
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_labels,
    read_retrievals,
    read_version_classes,
)

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

MARKERS = "osD^v<>pP*X"
PALETTES = ("default", "crest")
CREST_SIZE = 8
OUTCOMES = ("correct", "wrong", "not linked", "error or missing")
PANEL_COLUMNS = 3
PANEL_SIZE = (4.6, 3.6)
SINGLE_SIZE = (7.5, 4.4)
LEGEND_COLUMN_WIDTH = 2.0
IMAGE_DPI = 200


@dataclass(frozen=True)
class DecisionScore:
    """How the decision did on one retrieval variant.

    The outcome counts sum to ``n`` (all entries). ``titled`` is the number
    of entries whose retrieval has status ok (a usable title); the accuracy
    over that subset is ``None`` if the subset is empty.
    """

    n: int
    correct_strict: int
    correct_version: int
    wrong: int
    not_linked: int
    failed: int
    strict: Interval
    version: Interval
    titled: int
    titled_strict: Interval | None
    titled_version: Interval | None


@dataclass(frozen=True)
class TagScore:
    """The recall and the decision score of one retrieval variant.

    ``decision`` is ``None`` if the variant has no decision files.
    """

    titled: int
    without_title: int
    recall: dict[str, dict[str, Interval]]
    decision: DecisionScore | None


@dataclass(frozen=True)
class TimeStat:
    """Retrieval wall time of one variant over its chunks, in seconds."""

    total_s: float
    max_s: float
    chunks: int


@dataclass
class Run:
    """The recorded files of one run, keyed by retrieval variant."""

    name: str
    entry_ids: list[EntryId]
    retrievals: dict[str, list[RetrievalResult]] = field(default_factory=dict)
    decisions: dict[str, list[Decision]] = field(default_factory=dict)


def _index_by_entry[R: (RetrievalResult, Decision)](
    records: Sequence[R], known: set[EntryId], what: str
) -> dict[EntryId, R]:
    """Index records by entry id; unknown or repeated entries are errors."""
    by_entry: dict[EntryId, R] = {}
    for record in records:
        if record.entry_id not in known:
            raise InvariantError(f"{what} for unknown entry {record.entry_id}")
        if by_entry.setdefault(record.entry_id, record) is not record:
            raise InvariantError(f"entry {record.entry_id} has two of: {what}")
    return by_entry


def titled_entries(retrievals: Sequence[RetrievalResult]) -> set[EntryId]:
    """Return the entries whose retrieval is ok, that is, that had a usable title."""
    return {r.entry_id for r in retrievals if r.status == RetrievalStatus.OK}


def _required(interval: Interval | None) -> Interval:
    """Return an interval that exists because its denominator is not zero."""
    if interval is None:
        raise InvariantError("a share needs at least one entry")
    return interval


def _share(hits: int, n: int) -> Interval:
    """Return the Wilson interval of a share whose denominator is not zero."""
    return _required(wilson(hits, n))


def score_decisions(
    entry_ids: Sequence[EntryId],
    decisions: Sequence[Decision],
    titled: set[EntryId],
    judge: Judge,
) -> DecisionScore:
    """Count the outcomes of the decisions over all entries.

    An entry without a decision counts as failed; an ok decision counts as correct
    if its work is right version-aware, and as wrong otherwise.
    """
    by_entry = _index_by_entry(decisions, set(entry_ids), "decision")
    counts = dict.fromkeys(
        ("strict", "version", "wrong", "not_linked", "failed"), 0
    )
    titled_strict = 0
    titled_version = 0
    for entry_id in entry_ids:
        result = by_entry.get(entry_id)
        if result is None or result.status == DecisionStatus.ERROR:
            counts["failed"] += 1
        elif result.status == DecisionStatus.NO_MATCH:
            counts["not_linked"] += 1
        elif result.work_id is None:
            counts["wrong"] += 1
        else:
            strict, version = judge.judge(entry_id, result.work_id)
            counts["strict"] += strict
            counts["version"] += version
            counts["wrong"] += not version
            if entry_id in titled:
                titled_strict += strict
                titled_version += version
    n = len(entry_ids)
    return DecisionScore(
        n=n,
        correct_strict=counts["strict"],
        correct_version=counts["version"],
        wrong=counts["wrong"],
        not_linked=counts["not_linked"],
        failed=counts["failed"],
        strict=_share(counts["strict"], n),
        version=_share(counts["version"], n),
        titled=len(titled),
        titled_strict=wilson(titled_strict, len(titled)),
        titled_version=wilson(titled_version, len(titled)),
    )


def score_run(run: Run, judge: Judge) -> dict[str, TagScore]:
    """Score every retrieval variant of a run."""
    for entry_id in run.entry_ids:
        if entry_id not in judge.gold:
            raise InvariantError(f"entry {entry_id} has no gold label")
    scores: dict[str, TagScore] = {}
    for tag in sorted(run.retrievals):
        retrievals = run.retrievals[tag]
        titled = titled_entries(retrievals)
        rows = rank_entries(run.entry_ids, retrievals, judge)
        decisions = run.decisions.get(tag)
        scores[tag] = TagScore(
            titled=len(titled),
            without_title=len(run.entry_ids) - len(titled),
            recall={
                k: {
                    "strict": _required(row["strict"]),
                    "version": _required(row["version_aware"]),
                }
                for k, row in recall_table(rows).items()
            },
            decision=(
                None
                if decisions is None
                else score_decisions(run.entry_ids, decisions, titled, judge)
            ),
        )
    return scores


def discover_retrievals(root: Path) -> dict[str, list[RetrievalResult]]:
    """Read ``<tag>/<year>/<chunk>/retrievals.jsonl`` of a run."""
    found: dict[str, list[RetrievalResult]] = {}
    for path in sorted(root.glob("*/*/*/retrievals.jsonl")):
        found.setdefault(path.parents[2].name, []).extend(read_retrievals(path))
    return found


def discover_decisions(root: Path) -> dict[str, list[Decision]]:
    """Read ``<tag>/<year>/<chunk>/decisions.jsonl`` of a run."""
    found: dict[str, list[Decision]] = {}
    for path in sorted(root.glob("*/*/*/decisions.jsonl")):
        found.setdefault(path.parents[2].name, []).extend(read_decisions(path))
    return found


def load_entry_ids(paths: Sequence[Path]) -> list[EntryId]:
    """Read the entry ids of prep files, which must be unique."""
    entry_ids = [e.entry_id for p in paths for e in read_bib_entries(p)]
    if len(set(entry_ids)) != len(entry_ids):
        raise InvariantError("an entry id appears more than once in the entries")
    return entry_ids


def load_run(
    name: str,
    root: Path,
    entries: Sequence[Path],
    overlays: Sequence[Path] = (),
) -> Run:
    """Load one run, replacing the tags by those of the overlays in order.

    An overlay adds or replaces the retrievals and the decisions of its tags,
    so a record of further retrieval variants can be laid over a run.
    """
    paths = list(entries) or sorted(root.glob("prep/*/*/entries.jsonl"))
    if not paths:
        raise InvariantError(f"run {name}: no entries given and none in prep/")
    run = Run(name, load_entry_ids(paths))
    run.retrievals = discover_retrievals(root)
    run.decisions = discover_decisions(root)
    for overlay in overlays:
        run.retrievals.update(discover_retrievals(overlay))
        run.decisions.update(discover_decisions(overlay))
    return run


def read_benchmark_seconds(path: Path) -> float:
    """Return the wall seconds, column ``s`` of the first row, of a TSV."""
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows or "s" not in rows[0]:
        raise InvariantError(f"{path}: no benchmark row with a column s")
    return float(rows[0]["s"])


def load_benchmarks(root: Path) -> dict[str, TimeStat]:
    """Sum and maximum of the retrieval seconds per tag over the chunks."""
    stats: dict[str, TimeStat] = {}
    for tag_dir in sorted(p for p in (root / "retrieve").glob("*") if p.is_dir()):
        seconds = [read_benchmark_seconds(p) for p in sorted(tag_dir.glob("*/*.tsv"))]
        if seconds:
            stats[tag_dir.name] = TimeStat(sum(seconds), max(seconds), len(seconds))
    return stats


# The figures. Each takes the scores and returns the figure, or ``None`` if
# its inputs are missing; ``render`` decides what is written.

Scores = Mapping[str, Mapping[str, TagScore]]


def _style(index: int, colors: Sequence[str]) -> tuple[str, str]:
    """Return a colour and marker for the index-th item of any number of items."""
    return colors[index % len(colors)], MARKERS[index % len(MARKERS)]


def _panels(plt: ModuleType, n: int) -> tuple[Figure, list[Axes]]:
    """Return a constrained figure with ``n`` panels sharing the y axis."""
    columns = min(n, PANEL_COLUMNS)
    rows = math.ceil(n / columns)
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(
            SINGLE_SIZE if n == 1 else (PANEL_SIZE[0] * columns, PANEL_SIZE[1] * rows)
        ),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    flat: list[Axes] = list(axes.flat)
    for unused in flat[n:]:
        unused.set_visible(False)
    return fig, flat[:n]


def _legend(fig: Figure, handles: Sequence[Artist], labels: Sequence[str]) -> None:
    """Put one legend below the panels; its columns grow with the entries."""
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=max(1, min(len(labels), int(fig.get_figwidth() // LEGEND_COLUMN_WIDTH))),
        fontsize="small",
    )


def _error(interval: Interval) -> tuple[float, float]:
    """Return the distances of the Wilson bounds from the value."""
    return interval.value - interval.low, interval.high - interval.value


def figure_recall(plt: ModuleType, scores: Scores, colors: Sequence[str]) -> Figure:
    """Draw recall at k per retrieval variant, one panel per run."""
    from matplotlib.lines import Line2D

    tags = sorted({t for run in scores.values() for t in run})
    labels = ["all" if k is None else str(k) for k in RECALL_CUTOFFS]
    fig, axes = _panels(plt, len(scores))
    for ax, (name, run) in zip(axes, scores.items(), strict=True):
        for tag, tag_score in run.items():
            color, marker = _style(tags.index(tag), colors)
            for hit, line in (("strict", "--"), ("version", "-")):
                ax.plot(
                    labels,
                    [tag_score.recall[k][hit].value for k in labels],
                    line,
                    color=color,
                    marker=marker,
                    markersize=4,
                )
        ax.set_title(name)
        ax.set_xlabel("candidates kept (k)")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("recall of the gold work")
    handles: list[Artist] = [
        Line2D([], [], color=_style(i, colors)[0], marker=_style(i, colors)[1])
        for i in range(len(tags))
    ]
    handles += [
        Line2D([], [], color="black", linestyle="--"),
        Line2D([], [], color="black", linestyle="-"),
    ]
    _legend(fig, handles, [*tags, "strict", "version-aware"])
    return fig


def figure_accuracy(plt: ModuleType, scores: Scores, colors: Sequence[str]) -> Figure:
    """Draw accuracy per retrieval variant, one panel per run."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, axes = _panels(plt, len(scores))
    for ax, (name, run) in zip(axes, scores.items(), strict=True):
        present = [
            (i, tag, t.decision)
            for i, (tag, t) in enumerate(run.items())
            if t.decision is not None
        ]
        xs = [i for i, _, _ in present]
        ax.bar(
            xs,
            [s.version.value for _, _, s in present],
            0.8,
            yerr=[
                [_error(s.version)[0] for _, _, s in present],
                [_error(s.version)[1] for _, _, s in present],
            ],
            color=_style(0, colors)[0],
            capsize=2,
        )
        ax.plot(
            xs,
            [s.strict.value for _, _, s in present],
            linestyle="none",
            marker="D",
            color="black",
            markersize=4,
        )
        ax.set_xticks(range(len(run)), list(run), rotation=20, ha="right")
        ax.set_title(name)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("accuracy over all entries")
    handles: list[Artist] = [
        Patch(color=_style(0, colors)[0]),
        Line2D([], [], color="black", linestyle="none", marker="D"),
    ]
    _legend(fig, handles, ["version-aware (bars, 95 % Wilson)", "strict (marker)"])
    return fig


def figure_ablation(
    plt: ModuleType, scores: Scores, colors: Sequence[str]
) -> Figure | None:
    """Draw the accuracy per run, one bar per retrieval variant."""
    tags = sorted(
        {t for run in scores.values() for t, s in run.items() if s.decision}
    )
    runs = [
        n for n, run in scores.items() if any(s.decision for s in run.values())
    ]
    if not tags or len(runs) < 2:
        return None
    fig, (ax,) = _panels(plt, 1)
    width = 0.8 / len(tags)
    for j, tag in enumerate(tags):
        present = [
            (i, decision)
            for i, n in enumerate(runs)
            if tag in scores[n] and (decision := scores[n][tag].decision)
        ]
        ax.bar(
            [i + (j - (len(tags) - 1) / 2) * width for i, _ in present],
            [s.version.value for _, s in present],
            width,
            yerr=[
                [_error(s.version)[0] for _, s in present],
                [_error(s.version)[1] for _, s in present],
            ],
            color=_style(j, colors)[0],
            capsize=2,
        )
    ax.set_xticks(range(len(runs)), runs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("version-aware accuracy")
    ax.set_xlabel("extractor (run)")
    from matplotlib.patches import Patch

    _legend(fig, [Patch(color=_style(j, colors)[0]) for j in range(len(tags))], tags)
    return fig


def figure_quality_time(
    plt: ModuleType,
    scores: Scores,
    times: Mapping[str, Mapping[str, TimeStat]],
    colors: Sequence[str],
) -> Figure | None:
    """Draw accuracy against retrieval wall time, one point per run and variant."""
    from matplotlib.lines import Line2D

    names = [n for n in times if n in scores]
    points = [
        (n, t, decision, stat)
        for n in names
        for t, stat in times[n].items()
        if t in scores[n] and (decision := scores[n][t].decision)
    ]
    if not points:
        return None
    tags = sorted({t for _, t, _, _ in points})
    fig, (ax,) = _panels(plt, 1)
    for n, t, score, stat in points:
        color = _style(names.index(n), colors)[0]
        marker = _style(tags.index(t), colors)[1]
        ax.errorbar(
            stat.total_s,
            score.version.value,
            yerr=[[_error(score.version)[0]], [_error(score.version)[1]]],
            color=color,
            marker=marker,
            capsize=2,
        )
        ax.plot(
            [stat.total_s, stat.max_s],
            [score.version.value] * 2,
            color=color,
            marker="|",
            linestyle=":",
        )
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("retrieval wall time (s, log scale; dotted to the slowest chunk)")
    ax.set_ylabel("version-aware accuracy")
    handles: list[Artist] = [
        Line2D([], [], color=_style(names.index(n), colors)[0]) for n in names
    ]
    handles += [
        Line2D(
            [],
            [],
            color="black",
            linestyle="none",
            marker=_style(tags.index(t), colors)[1],
        )
        for t in tags
    ]
    _legend(fig, handles, [*names, *tags])
    return fig


def figure_outcomes(
    plt: ModuleType, scores: Scores, colors: Sequence[str]
) -> Figure | None:
    """Draw the outcome counts per run and retrieval variant."""
    rows = [
        (f"{n} / {t}", s.decision)
        for n, run in scores.items()
        for t, s in run.items()
        if s.decision
    ]
    if not rows:
        return None
    fig, (ax,) = _panels(plt, 1)
    left = [0] * len(rows)
    for j in range(len(OUTCOMES)):
        counts = [outcome_counts(s)[j] for _, s in rows]
        ax.barh(range(len(rows)), counts, left=left, color=_style(j, colors)[0])
        left = [a + b for a, b in zip(left, counts, strict=True)]
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.invert_yaxis()
    ax.set_xlabel("entries")
    from matplotlib.patches import Patch

    _legend(
        fig, [Patch(color=_style(j, colors)[0]) for j in range(len(OUTCOMES))], OUTCOMES
    )
    return fig


def outcome_counts(score: DecisionScore) -> tuple[int, int, int, int]:
    """Return the counts in the order of ``OUTCOMES``."""
    return (
        score.correct_version,
        score.wrong,
        score.not_linked,
        score.failed,
    )


def load_pyplot(palette: str = "default") -> tuple[ModuleType, list[str]]:
    """Import matplotlib headless with the betterplots style, and pick colours.

    With the palette ``crest`` the colours are those of
    ``citematch.evaluation.palette``; otherwise they are those of the style.

    Raises
    ------
    ImportError:
        If matplotlib is not installed (``uv sync --group plots``).
    """
    plt = plotting.load_pyplot(True)
    if palette == "crest":
        return plt, crest(CREST_SIZE)
    colors = [c["color"] for c in plt.rcParams["axes.prop_cycle"]]
    return plt, colors


def render(
    scores: Scores,
    times: Mapping[str, Mapping[str, TimeStat]],
    out: Path,
    palette: str = "default",
) -> tuple[list[str], dict[str, str]]:
    """Write every figure whose inputs are present as PNG and PDF.

    Returns
    -------
    written, skipped:
        The names of the written figures, and the reason for each skipped one.
    """
    plt, colors = load_pyplot(palette)
    builders: dict[str, Callable[[], Figure | None]] = {
        "recall": lambda: figure_recall(plt, scores, colors),
        "accuracy": lambda: (
            figure_accuracy(plt, scores, colors)
            if any(t.decision for r in scores.values() for t in r.values())
            else None
        ),
        "ablation": lambda: figure_ablation(plt, scores, colors),
        "quality_time": lambda: figure_quality_time(plt, scores, times, colors),
        "outcomes": lambda: figure_outcomes(plt, scores, colors),
    }
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    skipped: dict[str, str] = {}
    for name, build in builders.items():
        fig = build()
        if fig is None:
            skipped[name] = "inputs missing"
            continue
        for suffix in ("png", "pdf"):
            fig.savefig(
                out / f"{name}.{suffix}",
                dpi=IMAGE_DPI,
                metadata={"CreationDate": None} if suffix == "pdf" else None,
            )
        plt.close(fig)
        written.append(name)
    return written, skipped


def default_out(run_dir: Path) -> Path:
    """Return ``<record>/plots`` for a run directory inside a ``runs/`` record.

    The record is the directory directly below ``runs/`` that contains the run
    directory (for example ``runs/<record>/pipeline``); a run directory outside
    any ``runs/`` record gets ``plots`` next to it.
    """
    resolved = run_dir.resolve()
    for parent in [resolved, *resolved.parents]:
        if parent.parent.name == "runs":
            return parent / "plots"
    return resolved.parent / "plots"


def _named(text: str) -> tuple[str, Path]:
    """Parse ``NAME=DIR``."""
    name, separator, directory = text.partition("=")
    if not separator or not name or not directory:
        raise argparse.ArgumentTypeError(f"expected NAME=DIR, got {text!r}")
    return name, Path(directory)


def _named_dict(items: Sequence[tuple[str, Path]], what: str) -> dict[str, Path]:
    """Build a dict from NAME=DIR pairs; a repeated name is an error."""
    named: dict[str, Path] = {}
    for name, path in items:
        if name in named:
            raise InvariantError(f"{what} name {name} is given twice")
        named[name] = path
    return named


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="PlotRun", description=__doc__)
    parser.add_argument("--run", type=_named, action="append", required=True)
    parser.add_argument("--overlay", type=_named, action="append", default=[])
    parser.add_argument("--benchmarks", type=_named, action="append", default=[])
    parser.add_argument("--entries", type=Path, nargs="*", default=[])
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--buckets", type=Path, required=True)
    parser.add_argument(
        "--version-groups",
        type=Path,
        default=None,
        help="version groups of BuildIdentityBuckets.py; required by buckets "
        "with a sidecar, else off by default",
    )
    parser.add_argument("--alias-map", type=Path, default=None)
    parser.add_argument(
        "--palette",
        choices=PALETTES,
        default="default",
        help="colours: the plotting style, or the crest palette of the thesis",
    )
    parser.add_argument(
        "--out",
        "--out-dir",
        type=Path,
        default=None,
        help="output directory; by default <record>/plots of the first --run",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv``, score the runs, write ``summary.json`` and the figures.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code; 1 if matplotlib is missing (summary still written).
    """
    args = build_parser().parse_args(argv)
    runs = _named_dict(args.run, "run")
    if args.out is None:
        args.out = default_out(next(iter(runs.values())))
    overlays: dict[str, list[Path]] = {}
    for name, path in args.overlay:
        overlays.setdefault(name, []).append(path)
    benchmarks = _named_dict(args.benchmarks, "benchmarks")
    for name in (*overlays, *benchmarks):
        if name not in runs:
            raise InvariantError(f"{name} names no --run")
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    judge = build_judge(
        read_labels(args.labels),
        read_version_classes(args.classes),
        scoring,
        read_alias_map(args.alias_map) if args.alias_map else None,
    )
    scores = {
        name: score_run(
            load_run(name, root, args.entries, overlays.get(name, ())), judge
        )
        for name, root in runs.items()
    }
    times = {name: load_benchmarks(root) for name, root in benchmarks.items()}
    summary: dict[str, object] = {
        "runs": {
            n: {t: asdict(s) for t, s in run.items()} for n, run in scores.items()
        },
        "benchmarks": {
            n: {t: asdict(s) for t, s in b.items()} for n, b in times.items()
        },
        "figures": [],
        "skipped": {},
    }
    if scoring.version_groups_sha256 is not None:
        summary["version_groups_sha256"] = scoring.version_groups_sha256
    status = 0
    try:
        summary["figures"], summary["skipped"] = render(
            scores, times, args.out, args.palette
        )
    except ImportError as error:
        print(f"no figures: {error}; install them with uv sync --group plots")
        status = 1
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
