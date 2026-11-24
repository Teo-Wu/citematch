"""Draw the per-reference extraction latency figure on dev207.

Matches the visual style of ``PlotThesis.py latency`` (font size, width,
crest palette, markers, line widths, log x-axis, grid, and margins).

Source data: live extraction runs on dev207 at 8 workers with fresh caches:

- GROBID 0.8.2 (local, n = 207): median 0.0066 s, p95 0.013 s
- Llama-3.3-70B (ScaDS.AI, n = 204): median 1.00 s, p95 1.62 s
- Gemma-4-26B-A4B (ScaDS.AI, n = 207): median 1.83 s, p95 61.7 s

Usage:
    uv run --frozen python tools/plots/PlotExtractLatency.py \\
        --out runs/2026-10-18-runtime-latency-v7/figures/extract-latency.pdf
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from citematch.evaluation.palette import crest
from citematch.evaluation.plotting import load_pyplot

CREST = crest(5)

LATENCY_FONT_SIZE = 9

EXTRACT_LATENCY_TICKS = (
    (1e-2, "10 ms"),
    (1e-1, "100 ms"),
    (1.0, "1 s"),
    (10.0, "10 s"),
    (100.0, "100 s"),
)


@dataclass(frozen=True)
class ExtractLatencyRow:
    """Per-reference extraction latency of one extractor."""

    label: str
    n: int
    median: float
    p95: float
    colour: str
    marker: str


DEV207_EXTRACT_ROWS: tuple[ExtractLatencyRow, ...] = (
    ExtractLatencyRow(
        label="GROBID 0.8.2 (local)",
        n=207,
        median=0.0066,
        p95=0.013,
        colour=CREST[0],
        marker="s",
    ),
    ExtractLatencyRow(
        label="Llama-3.3-70B (ScaDS.AI)",
        n=204,
        median=1.00,
        p95=1.62,
        colour=CREST[2],
        marker="^",
    ),
    ExtractLatencyRow(
        label="Gemma-4-26B-A4B (ScaDS.AI)",
        n=207,
        median=1.83,
        p95=61.7,
        colour=CREST[4],
        marker="o",
    ),
)


def format_latency(seconds: float) -> str:
    """Return a latency with two significant digits in µs, ms or s."""
    if seconds < 1e-3:
        return f"{seconds * 1e6:.2g} µs"
    if seconds < 1.0:
        return f"{seconds * 1e3:.2g} ms"
    return f"{seconds:.2g} s"


def draw_extract_latency(rows: Sequence[ExtractLatencyRow], out: Path) -> None:
    """Draw per-reference extraction latency (median + line to p95) and save PDF."""
    plt = load_pyplot()

    out.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": LATENCY_FONT_SIZE}):
        fig, ax = plt.subplots(figsize=(5.4, 0.32 * len(rows) + 0.75))
        for position, row in enumerate(rows):
            ax.plot(
                [row.median, row.p95],
                [position, position],
                color=row.colour,
                linewidth=1.6,
            )
            ax.plot(
                [row.p95],
                [position],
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
                f"{format_latency(row.median)} (p95 {format_latency(row.p95)})",
                (row.p95, position),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=LATENCY_FONT_SIZE - 1,
            )
        ax.set_xscale("log")
        ax.set_xticks([tick for tick, _ in EXTRACT_LATENCY_TICKS])
        ax.set_xticklabels([label for _, label in EXTRACT_LATENCY_TICKS])
        ax.minorticks_off()
        ax.set_xlim(3e-3, 1.2e3)
        ax.set_yticks(
            range(len(rows)),
            [f"{row.label}\n(n = {row.n})" for row in rows],
        )
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.grid(axis="x", linewidth=0.4, color="0.85")
        ax.set_xlabel(
            "extraction latency per reference (median marker, line to 95th percentile)"
        )
        fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Draw dev207 extraction latency figure.")
    parser.add_argument("--out", type=Path, required=True, help="Output PDF path.")
    return parser


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("runs/2026-10-18-runtime-latency-v7/figures/extract-latency.pdf"),
        help="Output PDF path.",
    )
    args = parser.parse_args()
    draw_extract_latency(DEV207_EXTRACT_ROWS, args.out)


if __name__ == "__main__":
    main()
