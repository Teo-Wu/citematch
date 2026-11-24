"""Render the runtime figures from the files of ``tools/evaluation/RuntimeLatency.py``.

This is a by-hand tool, not a pipeline stage. It reads the run files and the
summary that ``RuntimeLatency.py`` wrote and never times anything itself, so
a figure is always a product of recorded data. It holds its own logic and
imports no other tool; only the plotting style is shared in spirit with
``tools/plots/PlotRun.py``.

Figure ``latency_grid``: a 3 x 3 grid, one row per retriever and one column
per extractor, with the per-reference latency of every reference. Each panel
draws three boxes with the single references as points: ``compute`` (the
``compute_total`` layer, the cost of citematch itself), ``extract`` (the
language-model or GROBID call) and ``total``. They share one panel, and not
three figures, because the point of the grid is the ratio between them: where
extraction dominates, the retriever axis is a small difference at the foot of
the boxes. All panels share one logarithmic y axis, so cells are comparable.
A logarithmic axis cannot show 0.0 s, so only references for which the step
ran (status ``ok``) are drawn; the number of drawn references is in the panel
title and the skipped ones are counted in ``runtime_summary.json``. Cold
probes (status ``cold``) are never drawn. An extractor that was not timed (a
stored ``extractions.jsonl``) has only a ``compute`` box.

Figure ``scaling``: the measured speedup ``S(N)`` with the ideal line, the
Amdahl curve of the serial fraction fitted to the points and the curve of the
serial fraction measured at one worker, and beside it the wall time ``L(N)``.
Both come from the ``scaling`` entry of the summary of ``RuntimeLatency.py
summarize``.

Extraction from separate runs. The grid runs may be compute only (a stored
``extractions.jsonl`` extractor), with the extraction latency measured in other,
live runs at another worker count. ``--extract-from GRID=LIVE`` (repeatable)
takes the ``extract`` layer of grid column GRID from the extractor LIVE of the
given run files and joins it per entry with the compute of every cell of the
column: ``total = compute + extract``. The LIVE columns themselves are not
drawn. An entry without an ``ok`` extract record (missing or an extraction
error) gets no extract and no total, but its compute stays; the counts are
``n_left_out`` in the summary. The extraction run keeps its own worker count
(``extract_n_workers`` in the summary), which is not the grid's. Live latency
has a long tail (a log axis and 5 to 95 whiskers with every reference drawn as
a point keep it visible; the summary has the 95th percentile and the maximum).

Inputs: ``--runs`` run files (every cell uses its records of the fewest workers
that it was measured at, shown as N in the panel title) and
``--summary`` (optional; without it no scaling figure). Outputs: every figure as
PNG and PDF and ``runtime_summary.json`` with every plotted number, by default
in the ``plots/`` directory of the ``runs/<record>`` that holds the first run
file. Matplotlib is imported lazily (``uv sync --group plots``); the summary
is written without it, and the exit code is then 1.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from citematch.evaluation.palette import crest
from citematch.evaluation.plotting import load_pyplot
from citematch.evaluation.runtime import (
    amdahl_speedup,
    get_number,
    percentile,
    read_run,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

RETRIEVER_ORDER = ("title_bm25", "exact_title", "biblio")
EXTRACTOR_ORDER = ("llama", "gemma", "grobid")
LAYERS = (("compute_total", "compute"), ("extract", "extract"), ("total", "total"))
STATUS_OK = "ok"
STATUS_COLD = "cold"
STATUS_SKIPPED = "skipped"
LAYER_RETRIEVE = "retrieve"
LAYER_EXTRACT = "extract"
LAYER_COMPUTE_TOTAL = "compute_total"
LAYER_TOTAL = "total"
KIND_MEASUREMENT = "measurement"
PANEL_SIZE = (3.6, 3.0)
SCALING_SIZE = (9.0, 3.8)
JITTER_WIDTH = 0.28
JITTER_SEED = 0
POINT_SIZE = 4
TAIL_QUANTILE = 0.95
CURVE_POINTS = 200
IMAGE_DPI = 200
SUMMARY_FILE = "runtime_summary.json"

# (retriever, extractor) -> layer label -> drawn seconds
Cells = dict[tuple[str, str], dict[str, list[float]]]


def _order(value: str, order: Sequence[str]) -> tuple[int, str]:
    """Sort known names in the given order and unknown names after them."""
    return (order.index(value) if value in order else len(order), value)


@dataclass(frozen=True)
class Loaded:
    """The plotted values and what was left out.

    Attributes
    ----------
    cells:
        The values per cell and layer (status ok, no cold probe).
    left_out:
        The number of references per cell and layer that were left out.
    workers:
        For every cell, the worker count of the grid runs that were used (the
        fewest that the cell was measured at).
    dropped:
        The cells that were measured but have no plotted value, with the reason.
    extract_workers:
        For every extractor label that was combined with an extraction run, the
        worker count of the runs its extract values come from.
    """

    cells: Cells
    left_out: dict[tuple[str, str], dict[str, int]]
    workers: dict[tuple[str, str], int]
    extract_workers: dict[str, int]
    dropped: dict[str, str]


def load_cells(
    paths: Sequence[Path], extract_from: Mapping[str, str] | None = None
) -> Loaded:
    """Collect the plotted values, per cell from its runs with the fewest workers.

    A cell (retriever and extractor) may have been measured at another worker
    count than the others (for example a slow retriever at 8 workers). Each
    cell therefore uses the records of its own fewest worker count, and
    ``Loaded.workers`` names it; no cell is dropped for its worker count.

    With ``extract_from`` (grid label to extraction-run label) the ``extract``
    layer of a grid column comes from the records of the named extraction run
    (another set of files, usually live runs at another worker count, whose
    own columns are not drawn) and is joined per entry with the compute of
    each cell of the column: ``total = compute + extract``. The extraction run
    is used at its own fewest workers, and its records are taken from the
    first retriever that has them, because extraction does not depend on the
    retriever. An entry without an ``ok`` extract record (missing, error or
    skipped) has no extract and no total; its compute is still drawn, and it
    is counted as left out.

    Raises
    ------
    ValueError:
        If the files hold no measurement, or an extraction run has no extract
        record.
    """
    extract_from = dict(extract_from or {})
    sources = set(extract_from.values())
    records = [r for path in paths for r in read_run(path)]
    measured = [r for r in records if r["kind"] == KIND_MEASUREMENT]
    grid = [r for r in measured if str(r["extractor"]) not in sources]
    if not grid:
        raise ValueError("the run files hold no measurement record of the grid")
    workers: dict[tuple[str, str], int] = {}
    for r in grid:
        key = (str(r["retriever"]), str(r["extractor"]))
        workers[key] = min(workers.get(key, 10**9), int(get_number(r, "n_workers")))
    cells, left_out, compute, entries = _collect_grid(grid, workers, extract_from)
    extract_workers: dict[str, int] = {}
    for grid_label, live_label in extract_from.items():
        live, live_workers = _load_extract_run(measured, live_label)
        extract_workers[grid_label] = live_workers
        for cell in [c for c in entries if c[1] == grid_label]:
            for entry in sorted(entries[cell]):
                seconds = live.get(entry)
                if seconds is None:
                    left_out[cell]["extract"] += 1
                    if entry in compute[cell]:
                        left_out[cell]["total"] += 1
                    continue
                cells[cell]["extract"].append(seconds)
                if entry in compute[cell]:
                    cells[cell]["total"].append(compute[cell][entry] + seconds)
    dropped = {
        f"cell {retriever}/{extractor}": "no plotted value (every step skipped)"
        for retriever, extractor in workers
        if not any(cells.get((retriever, extractor), {}).values())
    }
    return Loaded(cells, left_out, workers, extract_workers, dropped)


def _collect_grid(
    grid: Sequence[Mapping[str, object]],
    workers: Mapping[tuple[str, str], int],
    extract_from: Mapping[str, str],
) -> tuple[
    Cells,
    dict[tuple[str, str], dict[str, int]],
    dict[tuple[str, str], dict[str, float]],
    dict[tuple[str, str], set[str]],
]:
    """Sort the grid records into plotted values and left-out counts per cell.

    Returns the values per cell and layer, the left-out counts, the compute
    seconds per cell and entry, and the entries that were retrieved per cell.
    """
    labels = dict(LAYERS)
    cells: Cells = defaultdict(lambda: defaultdict(list))
    left_out: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: defaultdict(int)
    )
    # A reference without a retrieval (no usable title) costs only its export,
    # which would pull the distributions down; its compute and total are left
    # out like any other step that did not run.
    no_retrieval = {
        (str(r["retriever"]), str(r["extractor"]), str(r["entry_id"]))
        for r in grid
        if r["layer"] == LAYER_RETRIEVE and r["status"] == STATUS_SKIPPED
    }
    compute: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    entries: dict[tuple[str, str], set[str]] = defaultdict(set)
    for record in grid:
        cell = (str(record["retriever"]), str(record["extractor"]))
        if int(get_number(record, "n_workers")) != workers[cell]:
            continue
        layer = str(record["layer"])
        entry = str(record["entry_id"])
        if layer == LAYER_RETRIEVE and record["status"] != STATUS_COLD:
            entries[cell].add(entry)
        if layer not in labels or (
            cell[1] in extract_from and layer in (LAYER_EXTRACT, LAYER_TOTAL)
        ):
            continue
        status = str(record["status"])
        if status == STATUS_COLD:
            continue
        if layer != LAYER_EXTRACT and (*cell, entry) in no_retrieval:
            status = STATUS_SKIPPED
        if status == STATUS_OK:
            cells[cell][labels[layer]].append(get_number(record, "seconds"))
            if layer == LAYER_COMPUTE_TOTAL:
                compute[cell][entry] = get_number(record, "seconds")
        else:
            left_out[cell][labels[layer]] += 1
    return cells, left_out, compute, entries


def _load_extract_run(
    measured: Sequence[Mapping[str, object]], label: str
) -> tuple[dict[str, float], int]:
    """Return the ok extract seconds per entry of an extraction run, and its N."""
    own = [
        r
        for r in measured
        if r["extractor"] == label and r["layer"] == LAYER_EXTRACT
    ]
    if not own:
        raise ValueError(f"no extract record of the extraction run {label}")
    workers = min(int(get_number(r, "n_workers")) for r in own)
    found: dict[str, float] = {}
    for record in own:
        entry = str(record["entry_id"])
        if (
            int(get_number(record, "n_workers")) == workers
            and record["status"] == STATUS_OK
            and entry not in found
        ):
            found[entry] = get_number(record, "seconds")
    return found, workers


def load_scaling(path: Path) -> dict[str, object]:
    """Read the ``scaling`` entry of a ``RuntimeLatency.py summarize`` file."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    scaling = summary["scaling"] if isinstance(summary, dict) else None
    if not isinstance(scaling, dict):
        raise ValueError(f"{path} holds no scaling entry")
    return scaling


def summarise_cells(
    cells: Cells,
    left_out: Mapping[tuple[str, str], Mapping[str, int]],
    workers: Mapping[tuple[str, str], int],
) -> list[dict[str, object]]:
    """Return the median, the 95th percentile and the counts of every box."""
    rows: list[dict[str, object]] = []
    for (retriever, extractor), layers in sorted(
        cells.items(),
        key=lambda item: (
            _order(item[0][0], RETRIEVER_ORDER),
            _order(item[0][1], EXTRACTOR_ORDER),
        ),
    ):
        for label, values in layers.items():
            rows.append(
                {
                    "retriever": retriever,
                    "extractor": extractor,
                    "layer": label,
                    "n_workers": workers[(retriever, extractor)],
                    "n_drawn": len(values),
                    "n_left_out": left_out.get((retriever, extractor), {}).get(
                        label, 0
                    ),
                    "median_seconds": statistics.median(values),
                    "p95_seconds": percentile(values, TAIL_QUANTILE),
                    "min_seconds": min(values),
                    "max_seconds": max(values),
                }
            )
    return rows


def _draw_panel(
    ax: Axes,
    layers: Mapping[str, Sequence[float]],
    name: str,
    n_workers: int | str,
    colors: Sequence[str],
    rng: random.Random,
) -> None:
    """Draw the boxes and the single references of one retriever and extractor."""
    present = [(k, label) for k, (_, label) in enumerate(LAYERS) if label in layers]
    for position, (k, label) in enumerate(present):
        values = layers[label]
        ax.boxplot(
            [values],
            positions=[position],
            widths=0.55,
            whis=(5, 95),
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": colors[k % len(colors)], "alpha": 0.35},
            medianprops={"color": "black"},
        )
        ax.plot(
            [position + rng.uniform(-JITTER_WIDTH, JITTER_WIDTH) for _ in values],
            values,
            linestyle="none",
            marker="o",
            markersize=POINT_SIZE,
            markeredgewidth=0,
            alpha=0.5,
            color=colors[k % len(colors)],
        )
    if not present:
        ax.text(
            0.5,
            0.5,
            "no data",
            transform=ax.transAxes,
            ha="center",
            va="center",
            color="gray",
        )
    ax.set_xticks(range(len(present)), [label for _, label in present])
    ax.set_xlim(-0.6, max(len(present), 3) - 0.4)
    ax.set_yscale("log")
    n_drawn = max((len(layers[label]) for _, label in present), default=0)
    ax.set_title(
        f"{name} (n = {n_drawn}, N = {n_workers})"
        if present
        else f"{name}: no data",
        fontsize="small",
    )


def figure_latency_grid(
    plt: ModuleType,
    cells: Cells,
    workers: Mapping[tuple[str, str], int],
    palette: str = "default",
) -> Figure:
    """Draw the grid of per-reference latencies, retriever by extractor."""
    retrievers = sorted(
        {r for r, _ in cells}, key=lambda r: _order(r, RETRIEVER_ORDER)
    )
    extractors = sorted(
        {e for _, e in cells}, key=lambda e: _order(e, EXTRACTOR_ORDER)
    )
    fig, axes = plt.subplots(
        len(retrievers),
        len(extractors),
        figsize=(PANEL_SIZE[0] * len(extractors), PANEL_SIZE[1] * len(retrievers)),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    colors = (
        crest(len(LAYERS))
        if palette == "crest"
        else [c["color"] for c in plt.rcParams["axes.prop_cycle"]]
    )
    rng = random.Random(JITTER_SEED)
    for i, retriever in enumerate(retrievers):
        for j, extractor in enumerate(extractors):
            _draw_panel(
                axes[i][j],
                cells.get((retriever, extractor), {}),
                f"{retriever} / {extractor}",
                workers.get((retriever, extractor), "?"),
                colors,
                rng,
            )
    for row in axes:
        row[0].set_ylabel("seconds per reference")
    figure: Figure = fig
    return figure


def figure_scaling(plt: ModuleType, scaling: Mapping[str, object]) -> Figure:
    """Draw ``S(N)`` with the Amdahl curves, and ``L(N)``."""
    points = scaling["points"]
    assert isinstance(points, list)
    ns = [int(p["n_workers"]) for p in points]
    speedups = [float(p["speedup"]) for p in points]
    walls = [float(p["wall_seconds"]) for p in points]
    measured = float(scaling["serial_fraction_measured"])  # type: ignore[arg-type]
    fitted = scaling["serial_fraction_fit"]
    grid = [
        1 + (max(ns) - 1) * i / (CURVE_POINTS - 1) for i in range(CURVE_POINTS)
    ]
    fig, (ax_speed, ax_wall) = plt.subplots(
        1, 2, figsize=SCALING_SIZE, layout="constrained"
    )
    ax_speed.plot(grid, grid, linestyle=":", color="gray", label="ideal S = N")
    ax_speed.plot(
        grid,
        [amdahl_speedup(measured, n) for n in grid],
        linestyle="--",
        label=f"Amdahl, measured f = {measured:.2g} (fixed serial cost)",
    )
    if fitted is not None:
        f = float(fitted)  # type: ignore[arg-type]
        ax_speed.plot(
            grid,
            [amdahl_speedup(f, n) for n in grid],
            label=f"Amdahl, fitted f = {f:.3f}",
        )
    ax_speed.plot(
        ns, speedups, linestyle="none", marker="o", color="black", label="measured"
    )
    ax_speed.set_xlabel("workers N")
    ax_speed.set_ylabel("speedup S(N) = L(1) / L(N)")
    ax_speed.set_xticks(ns)
    ax_speed.legend(fontsize="small")
    ax_wall.plot(ns, walls, marker="o", color="black")
    ax_wall.set_xlabel("workers N")
    ax_wall.set_ylabel("wall time L(N) in seconds")
    ax_wall.set_xticks(ns)
    ax_wall.set_ylim(bottom=0)
    figure: Figure = fig
    return figure


def render(
    cells: Cells | None,
    workers: Mapping[tuple[str, str], int],
    scaling: Mapping[str, object] | None,
    out: Path,
    palette: str = "default",
) -> tuple[list[str], dict[str, str]]:
    """Write every figure whose inputs are present as PNG and PDF.

    Returns
    -------
    written, skipped:
        The names of the written figures, and the reason for each skipped one.
    """
    plt = load_pyplot(True)
    out.mkdir(parents=True, exist_ok=True)
    figures: dict[str, Figure | None] = {
        "latency_grid": (
            None
            if cells is None
            else figure_latency_grid(plt, cells, workers, palette)
        ),
        "scaling": None if scaling is None else figure_scaling(plt, scaling),
    }
    written: list[str] = []
    skipped: dict[str, str] = {}
    for name, fig in figures.items():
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


def default_out(run_file: Path) -> Path:
    """Return ``<record>/plots`` for a file inside a ``runs/<record>`` directory.

    A file outside any ``runs/`` record gets ``plots`` next to it.
    """
    resolved = run_file.resolve()
    for parent in resolved.parents:
        if parent.parent.name == "runs":
            return parent / "plots"
    return resolved.parent / "plots"


def _pair(text: str) -> tuple[str, str]:
    """Parse ``GRID=LIVE``."""
    grid, separator, live = text.partition("=")
    if not separator or not grid or not live:
        raise argparse.ArgumentTypeError(f"expected GRID=LIVE, got {text!r}")
    return grid, live


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="PlotRuntime", description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--extract-from",
        type=_pair,
        action="append",
        default=[],
        metavar="GRID=LIVE",
        help="take the extract layer of grid extractor GRID from the run LIVE",
    )
    parser.add_argument("--summary", type=Path, default=None)
    parser.add_argument(
        "--palette",
        choices=("default", "crest"),
        default="default",
        help="colours: the plotting style, or the crest palette of the thesis",
    )
    parser.add_argument(
        "--out",
        "--out-dir",
        type=Path,
        default=None,
        help="output directory; by default <record>/plots of the first input",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv``, write ``runtime_summary.json`` and the figures.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code; 1 if matplotlib is missing (summary still written).

    Raises
    ------
    ValueError:
        If neither run files nor a summary are given.
    """
    args = build_parser().parse_args(argv)
    first = args.runs[0] if args.runs else args.summary
    if first is None:
        raise ValueError("give run files with --runs or a --summary")
    out = args.out if args.out is not None else default_out(first)
    cells: Cells | None = None
    workers: dict[tuple[str, str], int] = {}
    dropped: dict[str, str] = {}
    summary: dict[str, object] = {"figures": [], "skipped": {}}
    if args.runs:
        loaded = load_cells(args.runs, dict(args.extract_from))
        cells, workers, dropped = loaded.cells, loaded.workers, loaded.dropped
        summary["cell_n_workers"] = [
            {"retriever": r, "extractor": e, "n_workers": n}
            for (r, e), n in sorted(
                loaded.workers.items(),
                key=lambda item: (
                    _order(item[0][0], RETRIEVER_ORDER),
                    _order(item[0][1], EXTRACTOR_ORDER),
                ),
            )
        ]
        summary["extract_from"] = dict(args.extract_from)
        summary["extract_n_workers"] = loaded.extract_workers
        summary["cells"] = summarise_cells(cells, loaded.left_out, loaded.workers)
    scaling = None if args.summary is None else load_scaling(args.summary)
    summary["scaling"] = scaling
    status = 0
    try:
        summary["figures"], figure_skips = render(
            cells, workers, scaling, out, args.palette
        )
        summary["skipped"] = {**dropped, **figure_skips}
    except ImportError as error:
        summary["skipped"] = dropped
        print(f"no figures: {error}; install them with uv sync --group plots")
        status = 1
    out.mkdir(parents=True, exist_ok=True)
    (out / SUMMARY_FILE).write_text(json.dumps(summary, indent=2) + "\n")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
