"""Draw synthetic-extractors.pdf and acceptance-tradeoff.pdf in PlotThesis.py style.

Matches PlotThesis.py 100%: uses ``citematch.evaluation.plotting.load_pyplot``,
``label_segments``, ``CREST`` palette, ``OUTCOME_SEGMENTS`` fills/hatches,
``edgecolor="black"``, ``linewidth=0.5``, 9 pt base font, 8 pt annotations,
``bbox_inches="tight"``, and deterministic ``CreationDate: None``.

Usage:
    uv run --frozen --group plots python tools/plots/PlotSyntheticAndAcceptance.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from citematch.evaluation.palette import crest
from citematch.evaluation.plotting import SegmentLabel, label_segments, load_pyplot

CREST = crest(5)

FONT_SIZE = 9
NUM_FONT_SIZE = 8
BAR_HEIGHT = 0.62

# Match PlotThesis.py OUTCOME_SEGMENTS
COL_CORRECT = CREST[4]
COL_WRONG = CREST[0]
COL_UNLINKED = CREST[2]
HATCH_WRONG = "/////"
HATCH_UNLINKED = "xx"


def draw_synthetic_extractors(
    out: Path,
    score_json: Path = Path("runs/2026-11-15-synthetic-run/evaluation/synthetic-score.json"),
) -> None:
    """Draw two-panel horizontal 100%-stacked bar chart for synthetic real & invented works."""
    plt = load_pyplot()
    out.parent.mkdir(parents=True, exist_ok=True)

    scores = json.loads(score_json.read_text(encoding="utf-8"))["arms"]
    arm_order = [("Gemma", "gemma"), ("GROBID", "grobid"), ("Llama", "llama")]
    extractors = [label for label, _ in arm_order]
    real_data = []
    invented_data = []
    for _, key in arm_order:
        pres = scores[key]["present"]["overall"]["all"]
        n_p = pres["n"]
        real_data.append(
            (
                round(100.0 * pres["correct"] / n_p, 1),
                round(100.0 * pres["wrong"] / n_p, 1),
                round(100.0 * pres["unlinked"] / n_p, 1),
            )
        )
        abst = scores[key]["absent"]["overall"]["all"]
        n_a = abst["n"]
        invented_data.append(
            (
                round(100.0 * abst["links"] / n_a, 1),
                round(100.0 * abst["unlinked"] / n_a, 1),
            )
        )

    with plt.rc_context({"font.size": FONT_SIZE}):
        fig, (ax_l, ax_r) = plt.subplots(
            1, 2, figsize=(6.2, 2.0), sharey=True, gridspec_kw={"wspace": 0.14}
        )
        y = list(range(len(extractors)))
        pill = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85)

        # Left panel: Real works
        for i, (cor, wrg, unl) in enumerate(real_data):
            ax_l.barh(
                i,
                cor,
                height=BAR_HEIGHT,
                color=COL_CORRECT,
                edgecolor="black",
                linewidth=0.5,
                label="correct" if i == 0 else None,
            )
            ax_l.barh(
                i,
                wrg,
                left=cor,
                height=BAR_HEIGHT,
                color=COL_WRONG,
                hatch=HATCH_WRONG,
                edgecolor="black",
                linewidth=0.5,
                label="wrong link" if i == 0 else None,
            )
            ax_l.barh(
                i,
                unl,
                left=cor + wrg,
                height=BAR_HEIGHT,
                color=COL_UNLINKED,
                hatch=HATCH_UNLINKED,
                edgecolor="black",
                linewidth=0.5,
                label="unlinked" if i == 0 else None,
            )
            ax_l.text(
                cor / 2,
                i,
                f"{cor:.1f}",
                ha="center",
                va="center",
                color="white",
                fontsize=7.5,
            )
            ax_l.text(
                cor + wrg / 2,
                i,
                f"{wrg:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=6.5,
                bbox=pill,
            )
            ax_l.text(
                cor + wrg + unl / 2,
                i,
                f"{unl:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=7.5,
                bbox=pill,
            )

        ax_l.set_title("Real works (n = 1,006)", fontsize=FONT_SIZE, fontweight="bold", pad=6)
        ax_l.set_xlim(0, 100)
        ax_l.set_xticks([0, 25, 50, 75, 100])
        ax_l.set_xlabel("references of the set (%)")
        ax_l.set_yticks(y, extractors)
        ax_l.set_ylim(len(extractors) - 0.5, -0.5)
        ax_l.grid(axis="x", linewidth=0.4, color="0.85")
        ax_l.set_axisbelow(True)

        # Right panel: Invented works
        for i, (wrg, unl) in enumerate(invented_data):
            ax_r.barh(
                i,
                wrg,
                height=BAR_HEIGHT,
                color=COL_WRONG,
                hatch=HATCH_WRONG,
                edgecolor="black",
                linewidth=0.5,
            )
            ax_r.barh(
                i,
                unl,
                left=wrg,
                height=BAR_HEIGHT,
                color=COL_UNLINKED,
                hatch=HATCH_UNLINKED,
                edgecolor="black",
                linewidth=0.5,
            )
            ax_r.text(
                wrg / 2,
                i,
                f"{wrg:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=7.5,
                bbox=pill,
            )
            ax_r.text(
                wrg + unl / 2,
                i,
                f"{unl:.1f}",
                ha="center",
                va="center",
                color="black",
                fontsize=7.5,
                bbox=pill,
            )

        ax_r.set_title("Invented works (n = 994)", fontsize=FONT_SIZE, fontweight="bold", pad=6)
        ax_r.set_xlim(0, 100)
        ax_r.set_xticks([0, 25, 50, 75, 100])
        ax_r.set_xlabel("references of the set (%)")
        ax_r.tick_params(axis="y", length=0)
        ax_r.grid(axis="x", linewidth=0.4, color="0.85")
        ax_r.set_axisbelow(True)

        handles, labels = ax_l.get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.52, 1.01),
            ncol=3,
            frameon=False,
            fontsize=FONT_SIZE - 1,
            columnspacing=1.2,
        )
        fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)


def draw_acceptance_tradeoff(tables_dir: Path, out: Path) -> None:
    """Draw two-panel acceptance trade-off figure from silver-dev.json and synthetic-gemma.json."""
    plt = load_pyplot()
    out.parent.mkdir(parents=True, exist_ok=True)

    silver = json.loads((tables_dir / "silver-dev.json").read_text(encoding="utf-8"))[
        "groups"
    ]["present"]
    n_cor = silver["n_correct"]
    n_wrg = silver["n_wrong"]

    bm25_curve: list[tuple[float, float, float]] = []
    meta_points: dict[str, tuple[float, float]] = {}
    for rule in silver["rules"]:
        lost_pct = 100.0 * rule["correct_lost"] / n_cor
        rem_pct = 100.0 * rule["wrong_removed"] / n_wrg
        if rule["name"] == "R1_score":
            bm25_curve.append((float(rule["parameter"]), lost_pct, rem_pct))
        elif rule["name"] in ("R3_author", "R4_year", "R3_or_R4", "R3_and_R4"):
            meta_points[rule["name"]] = (lost_pct, rem_pct)
    bm25_curve.sort(key=lambda t: t[0])

    synth = json.loads(
        (tables_dir / "synthetic-gemma.json").read_text(encoding="utf-8")
    )["groups"]["absent"]
    n_abs = synth["n_links"]
    synth_lookup: dict[tuple[str, float | None], float] = {}
    for rule in synth["rules"]:
        param = float(rule["parameter"]) if rule["parameter"] is not None else None
        synth_lookup[(rule["name"], param)] = 100.0 * rule["wrong_removed"] / n_abs

    bar_rows = [
        ("author and year", synth_lookup[("R3_and_R4", None)], True),
        ("first-author", synth_lookup[("R3_author", None)], True),
        ("year (\u00b11)", synth_lookup[("R4_year", None)], True),
        ("author or year", synth_lookup[("R3_or_R4", None)], True),
        ("BM25 \u2265 50", synth_lookup[("R1_score", 50.0)], False),
        ("BM25 \u2265 40", synth_lookup[("R1_score", 40.0)], False),
        ("BM25 \u2265 30", synth_lookup[("R1_score", 30.0)], False),
    ]

    with plt.rc_context({"font.size": FONT_SIZE}):
        fig, (ax_l, ax_r) = plt.subplots(
            1,
            2,
            figsize=(6.6, 3.15),
            gridspec_kw={"width_ratios": [1.45, 0.95], "wspace": 0.55},
        )

        # Left panel: Silver dev trade-off
        xs = [p[1] for p in bm25_curve]
        ys = [p[2] for p in bm25_curve]
        ax_l.plot(
            xs,
            ys,
            color=CREST[2],
            linewidth=1.8,
            label="BM25 score",
            zorder=2,
        )
        for threshold, x, y in bm25_curve:
            if threshold in (30.0, 40.0, 50.0):
                ax_l.plot(
                    x,
                    y,
                    marker="o",
                    markersize=4.5,
                    color=CREST[2],
                    markeredgecolor="black",
                    markeredgewidth=0.5,
                    zorder=3,
                )
                bm25_pos = {
                    30.0: (11, 7),
                    40.0: (19, 31),
                    50.0: (39, 52),
                }
                label_txt = f"{int(threshold)}: ({x:.1f}%, {y:.1f}%)"
                ax_l.annotate(
                    label_txt,
                    xy=(x, y),
                    xytext=bm25_pos[threshold],
                    textcoords="data",
                    ha="left",
                    va="center",
                    fontsize=NUM_FONT_SIZE - 1.3,
                    color="0.2",
                    zorder=5,
                    bbox=dict(
                        boxstyle="round,pad=0.12",
                        facecolor="white",
                        edgecolor="0.75",
                        linewidth=0.5,
                        alpha=0.95,
                    ),
                    arrowprops=dict(
                        arrowstyle="->",
                        color="0.45",
                        linewidth=0.6,
                        shrinkA=2,
                        shrinkB=3,
                    ),
                )

        meta_specs = [
            ("R3_and_R4", "author and year", "v", (18, 108)),
            ("R3_author", "first-author", "D", (18, 96)),
            ("R4_year", "year (\u00b11)", "s", (18, 84)),
            ("R3_or_R4", "author or year", "^", (18, 72)),
        ]
        for key, label, marker, text_xy in meta_specs:
            x, y = meta_points[key]
            ax_l.plot(
                x,
                y,
                linestyle="",
                marker=marker,
                markersize=6.0,
                color=CREST[4],
                markeredgecolor="black",
                markeredgewidth=0.5,
                label=label,
                zorder=4,
            )
            ax_l.annotate(
                f"({x:.1f}%, {y:.1f}%)",
                xy=(x, y),
                xytext=text_xy,
                textcoords="data",
                ha="left",
                va="center",
                fontsize=NUM_FONT_SIZE - 1.0,
                color="black",
                zorder=5,
                bbox=dict(
                    boxstyle="round,pad=0.14",
                    facecolor="white",
                    edgecolor="0.75",
                    linewidth=0.5,
                    alpha=0.95,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color="0.35",
                    linewidth=0.6,
                    shrinkA=2,
                    shrinkB=4,
                ),
            )

        ax_l.set_title("(a) Silver dev trade-off (n = 584)", fontsize=FONT_SIZE, fontweight="bold", pad=6)
        ax_l.set_xlabel("correct lost (%)")
        ax_l.set_ylabel("wrong removed (%)")
        ax_l.set_xlim(-6, 105)
        ax_l.set_ylim(-5, 119)
        ax_l.set_xticks([0, 25, 50, 75, 100])
        ax_l.set_yticks([0, 25, 50, 75, 100])
        ax_l.grid(linewidth=0.4, color="0.85")
        ax_l.set_axisbelow(True)
        ax_l.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="0.85",
            fontsize=NUM_FONT_SIZE - 1.5,
            handlelength=1.2,
            borderpad=0.35,
            labelspacing=0.25,
        )

        # Right panel: Invented works horizontal bar chart
        y_pos = list(range(len(bar_rows)))
        seen_meta = False
        seen_bm25 = False
        for i, (label, val, is_meta) in enumerate(bar_rows):
            colour = CREST[4] if is_meta else CREST[2]
            lbl = None
            if is_meta and not seen_meta:
                lbl = "metadata check"
                seen_meta = True
            elif not is_meta and not seen_bm25:
                lbl = "BM25 threshold"
                seen_bm25 = True
            ax_r.barh(
                i,
                val,
                height=BAR_HEIGHT,
                color=colour,
                edgecolor="black",
                linewidth=0.5,
                label=lbl,
            )
            ax_r.text(
                val + 2.0,
                i,
                f"{val:.1f}%",
                ha="left",
                va="center",
                fontsize=NUM_FONT_SIZE - 0.5,
                color="black",
            )

        ax_r.set_title(
            "(b) Invented works: wrong removed (n = 745)",
            fontsize=FONT_SIZE,
            fontweight="bold",
            pad=6,
        )
        ax_r.set_xlabel("wrong removed (%)")
        ax_r.set_xlim(0, 122)
        ax_r.set_xticks([0, 25, 50, 75, 100])
        ax_r.set_yticks(y_pos, [r[0] for r in bar_rows], fontsize=NUM_FONT_SIZE)
        ax_r.set_ylim(len(bar_rows) - 0.5, -0.5)
        ax_r.grid(axis="x", linewidth=0.4, color="0.85")
        ax_r.set_axisbelow(True)
        ax_r.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            framealpha=0.95,
            edgecolor="0.85",
            fontsize=NUM_FONT_SIZE - 1.0,
            handlelength=1.2,
            borderpad=0.4,
        )

        fig.savefig(out, bbox_inches="tight", metadata={"CreationDate": None})
        plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Draw synthetic-extractors and acceptance-tradeoff figures.")
    parser.add_argument("--synthetic-out", type=Path, required=True)
    parser.add_argument("--acceptance-out", type=Path, required=True)
    return parser


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--synthetic-out",
        type=Path,
        default=Path("runs/2026-11-15-synthetic-run/figures/synthetic-extractors.pdf"),
    )
    parser.add_argument(
        "--acceptance-tables",
        type=Path,
        default=Path("runs/2026-11-16-acceptance-tradeoff/tables"),
    )
    parser.add_argument(
        "--acceptance-out",
        type=Path,
        default=Path(
            "runs/2026-11-16-acceptance-tradeoff/figures/acceptance-tradeoff.pdf"
        ),
    )
    args = parser.parse_args()
    draw_synthetic_extractors(args.synthetic_out)
    draw_acceptance_tradeoff(args.acceptance_tables, args.acceptance_out)


if __name__ == "__main__":
    main()
