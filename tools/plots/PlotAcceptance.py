"""Draw the trade-off curves of the acceptance rules for BM25 title links.

This is a by-hand tool. It reads the tables of ``tools/evaluation/
AcceptanceTradeoff.py`` (``silver-dev.json`` and ``synthetic-gemma.json``)
and recomputes nothing but percentages. One curve per rule: the x axis is the
share of correct BM25 links on the silver development part that the rule loses, the
y axis is the share of the wrong BM25 links on the absent references of the
synthetic set that it removes. The rules with a threshold (R1, R2) are lines
through their grid points; the rules without a parameter are single points.
Plain percentages, no error bars. The curve of the rule closest to the upper
left corner costs least for the most gain.

Figure ``acceptance_tradeoff`` is written as PNG and PDF, and the small
figure ``acceptance_score`` with only the minimum BM25 score and its floors 30,
40 and 50 marked. The tool also writes ``thesis-table.md`` (all columns,
counts and percentages) and ``thesis-table.tex`` into the tables directory:
counts only, the checks and the three score floors as two row blocks, the best
value of each column within a block in bold (fewest correct links lost, most
wrong links removed).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

from citematch.evaluation.palette import crest
from citematch.evaluation.plotting import load_pyplot

IMAGE_DPI = 200
SCORE_STEP = 5.0
REAL_TABLE = "silver-dev"
SYNTHETIC_TABLE = "synthetic-gemma"
LINE_RULES = ("R1_score", "R2_title_similarity")
POINT_RULES = ("R3_author", "R4_year", "R3_or_R4", "R3_and_R4")
LABELS = {
    "R1_score": "minimum BM25 score",
    "R2_title_similarity": "minimum title similarity (circular on the synthetic set)",
    "R3_author": "first-author check",
    "R4_year": "year check (\u00b11)",
    "R3_or_R4": "author or year",
    "R3_and_R4": "author and year",
}
MARKERS = {"R3_author": "D", "R4_year": "s", "R3_or_R4": "^", "R3_and_R4": "v"}
# Where the direct label of a point rule sits: offset in points.
LABEL_OFFSETS = {
    "R3_author": (-10, -9),
    "R4_year": (-10, 3),
    "R3_or_R4": (-10, -10),
    "R3_and_R4": (-10, 4),
}
ANNOTATED_SCORES = (30.0, 40.0, 50.0)
REAL_DEV207 = "dev207-gemma"
# Rows of the thesis table: (label, rule name, parameter).
TABLE_ROWS = (
    ("first-author check", "R3_author", None),
    ("year check (\u00b11)", "R4_year", None),
    ("author or year", "R3_or_R4", None),
    ("author and year", "R3_and_R4", None),
    ("minimum BM25 score 30", "R1_score", 30.0),
    ("minimum BM25 score 40", "R1_score", 40.0),
    ("minimum BM25 score 50", "R1_score", 50.0),
)

Points = dict[str, list[tuple[float, float]]]


def read_group(path: Path, group: str) -> Mapping[str, object]:
    """Read one group of a table file."""
    groups = json.loads(path.read_text(encoding="utf-8"))["groups"]
    result: Mapping[str, object] = groups[group]
    return result


def percent(part: int, whole: int) -> float:
    """Return ``part`` as a percentage of ``whole``; 0 if ``whole`` is 0."""
    return 100.0 * part / whole if whole else 0.0


def build_silver_points(tables: Path) -> Points:
    """Return, for each rule, the silver-dev points (correct lost %, wrong removed %).

    Both axes come from the 584 BM25 title links of the silver development
    part (385 correct, 199 wrong).
    """
    real = read_group(tables / f"{REAL_TABLE}.json", "present")
    rules = real["rules"]
    assert isinstance(rules, list)
    n_correct, n_wrong = as_int(real["n_correct"]), as_int(real["n_wrong"])
    points: Points = {}
    for rule in rules:
        points.setdefault(rule["name"], []).append(
            (
                percent(rule["correct_lost"], n_correct),
                percent(rule["wrong_removed"], n_wrong),
            )
        )
    return points


def build_points(tables: Path) -> Points:
    """Return, for each rule, the points (correct lost %, absent removed %).

    The points of a rule with a threshold are ordered by the threshold.
    """
    real = read_group(tables / f"{REAL_TABLE}.json", "present")
    synthetic = read_group(tables / f"{SYNTHETIC_TABLE}.json", "absent")
    real_rules = real["rules"]
    synthetic_rules = synthetic["rules"]
    assert isinstance(real_rules, list) and isinstance(synthetic_rules, list)
    n_correct, n_absent = real["n_correct"], synthetic["n_links"]
    assert isinstance(n_correct, int) and isinstance(n_absent, int)
    points: Points = {}
    for lost, removed in zip(real_rules, synthetic_rules, strict=True):
        key = (lost["name"], lost["parameter"])
        if key != (removed["name"], removed["parameter"]):
            raise ValueError(f"tables disagree on the rule {key}")
        points.setdefault(lost["name"], []).append(
            (
                percent(lost["correct_lost"], n_correct),
                percent(removed["wrong_removed"], n_absent),
            )
        )
    return points


def draw(plt: ModuleType, points: Points, palette: str) -> object:
    """Draw the figure."""
    names = [*LINE_RULES, *POINT_RULES]
    colours = dict(
        zip(
            names,
            crest(len(names))
            if palette == "crest"
            else [c["color"] for c in plt.rcParams["axes.prop_cycle"]],
            strict=False,
        )
    )
    fig, axis = plt.subplots(figsize=(7.0, 5.0), layout="constrained")
    score = points["R1_score"]
    grid = ANNOTATED_SCORES
    axis.plot(
        *zip(*score, strict=True),
        "-o",
        markersize=3,
        color=colours["R1_score"],
        label=LABELS["R1_score"],
    )
    axis.plot(
        *zip(*points["R2_title_similarity"], strict=True),
        "--o",
        markersize=3,
        color=colours["R2_title_similarity"],
        label=LABELS["R2_title_similarity"],
    )
    for threshold in grid:
        x, y = score[round(threshold / SCORE_STEP)]
        axis.plot(x, y, "o", markersize=6, color=colours["R1_score"])
        axis.annotate(
            f"minimum {threshold:g}",
            (x, y),
            textcoords="offset points",
            xytext=(8, -12),
            fontsize="small",
        )
    for name in POINT_RULES:
        (x, y), *_ = points[name]
        axis.plot(
            x,
            y,
            MARKERS[name],
            markersize=8,
            color=colours[name],
            markeredgecolor="black",
            markeredgewidth=0.6,
            label=LABELS[name],
        )
        axis.annotate(
            LABELS[name],
            (x, y),
            textcoords="offset points",
            xytext=LABEL_OFFSETS[name],
            ha="right",
            fontsize="small",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0},
            zorder=5,
        )
    axis.set_xlabel("correct BM25 links lost on the silver development part (%)")
    axis.set_ylabel("wrong BM25 links removed on the synthetic absent references (%)")
    axis.set_xlim(-28, 102)
    axis.set_xticks(range(0, 101, 20))
    axis.set_ylim(-2, 104)
    axis.legend(
        [axis.lines[0], axis.lines[1]],
        [LABELS["R1_score"], LABELS["R2_title_similarity"]],
        fontsize="small",
        loc="lower right",
    )
    return fig


# ------------------------------------------------------------------ table


def as_int(value: object) -> int:
    """Return an integer field of a table file."""
    assert isinstance(value, int)
    return value


def find_rule(
    path: Path, group: str, name: str, parameter: float | None
) -> dict[str, int]:
    """Return the counts of one rule in one group of a table file."""
    body = read_group(path, group)
    rules = body["rules"]
    assert isinstance(rules, list)
    for rule in rules:
        if rule["name"] == name and rule["parameter"] == parameter:
            counts: dict[str, int] = {
                "n_correct": as_int(body["n_correct"]),
                "n_wrong": as_int(body["n_wrong"]),
                "n_links": as_int(body["n_links"]),
                "correct_lost": rule["correct_lost"],
                "wrong_removed": rule["wrong_removed"],
            }
            return counts
    raise ValueError(f"{path}: no rule {name} {parameter}")


def cell(count: int, whole: int) -> str:
    """Format a count with its percentage of ``whole``."""
    return f"{count} ({percent(count, whole):.1f}\\%)" if whole else f"{count}"


def build_table(tables: Path) -> list[list[str]]:
    """Return the header and the rows of the thesis table (plain strings).

    Columns: silver development lost and removed, dev207 lost and removed,
    synthetic present lost and removed, synthetic absent removed. A count is
    followed by its percentage of the number of links of its kind.
    """
    header = [
        "rule",
        "silver development part: correct lost",
        "silver development part: wrong removed",
        "dev207: correct lost",
        "dev207: wrong removed",
        "synthetic present: correct lost",
        "synthetic present: wrong removed",
        "synthetic absent: wrong removed",
    ]
    rows = [header]
    for label, name, parameter in TABLE_ROWS:
        silver = find_rule(tables / "silver-dev.json", "present", name, parameter)
        dev = find_rule(tables / f"{REAL_DEV207}.json", "present", name, parameter)
        present = find_rule(
            tables / f"{SYNTHETIC_TABLE}.json", "present", name, parameter
        )
        absent = find_rule(
            tables / f"{SYNTHETIC_TABLE}.json", "absent", name, parameter
        )
        rows.append(
            [
                label,
                cell(silver["correct_lost"], silver["n_correct"]),
                cell(silver["wrong_removed"], silver["n_wrong"]),
                cell(dev["correct_lost"], dev["n_correct"]),
                cell(dev["wrong_removed"], dev["n_wrong"]),
                cell(present["correct_lost"], present["n_correct"]),
                cell(present["wrong_removed"], present["n_wrong"]),
                cell(absent["wrong_removed"], absent["n_links"]),
            ]
        )
    return rows


def render_markdown(rows: Sequence[Sequence[str]]) -> str:
    """Render the table as Markdown."""
    plain = [[c.replace("\\%", "%") for c in row] for row in rows]
    lines = ["| " + " | ".join(plain[0]) + " |", "|" + "---|" * len(plain[0])]
    lines += ["| " + " | ".join(row) + " |" for row in plain[1:]]
    return "\n".join(lines) + "\n"


COMPACT_GROUPS = (("silver development part", 2), ("synthetic set", 2))
# The row blocks of the thesis table: the block title and its rows of
# ``TABLE_ROWS`` with the label shown inside the block.
THESIS_BLOCKS = (
    (
        "Checks",
        (
            ("first-author check", "R3_author", None),
            ("year check ($\\pm$1)", "R4_year", None),
            ("author or year", "R3_or_R4", None),
            ("author and year", "R3_and_R4", None),
        ),
    ),
    (
        "Minimum BM25 score",
        (
            ("30", "R1_score", 30.0),
            ("40", "R1_score", 40.0),
            ("50", "R1_score", 50.0),
        ),
    ),
)


def build_compact(tables: Path) -> list[list[str]]:
    """Return the compact thesis table: a header and one row per rule.

    The four data columns are, under the groups of ``COMPACT_GROUPS``, silver
    development correct lost and wrong removed, synthetic present correct lost
    and synthetic absent wrong removed, each with the number of links it is a
    share of. The dev207 columns are left out: it has too few BM25 links for a
    percentage (the Markdown table keeps them).
    """
    rows = build_table(tables)
    silver = read_group(tables / f"{REAL_TABLE}.json", "present")
    present = read_group(tables / f"{SYNTHETIC_TABLE}.json", "present")
    absent = read_group(tables / f"{SYNTHETIC_TABLE}.json", "absent")
    header = [
        "rule",
        f"correct lost (of {as_int(silver['n_correct'])})",
        f"wrong removed (of {as_int(silver['n_wrong'])})",
        f"present: correct lost (of {as_int(present['n_correct'])})",
        f"absent: wrong removed (of {as_int(absent['n_links'])})",
    ]
    return [header] + [[r[0], r[1], r[2], r[5], r[7]] for r in rows[1:]]


def render_latex(
    rows: Sequence[Sequence[str]],
    groups: Sequence[tuple[str, int]] = (),
) -> str:
    """Render the table as a LaTeX booktabs tabular.

    ``groups`` are (title, number of columns) pairs over the data columns;
    they make a first header row with a ``\\cmidrule`` under each group. The
    data columns are fixed-width (package ``array``), so that the headers wrap.
    """

    def line(row: Sequence[str]) -> str:
        return " & ".join(c.replace("\u00b1", "$\\pm$") for c in row) + r" \\"

    spec = "l" + r">{\raggedleft\arraybackslash}p{2.2cm}" * (len(rows[0]) - 1)
    out = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]
    if groups:
        cells = [""] + [rf"\multicolumn{{{n}}}{{c}}{{{t}}}" for t, n in groups]
        out.append(" & ".join(cells) + r" \\")
        first = 2
        for _, n in groups:
            out.append(rf"\cmidrule(lr){{{first}-{first + n - 1}}}")
            first += n
    out += [line(rows[0]), r"\midrule"]
    out += [line(row) for row in rows[1:]]
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def thesis_counts(tables: Path, name: str, parameter: float | None) -> list[int]:
    """Return silver (lost, removed), synthetic present (lost, removed) and absent removed."""
    silver = find_rule(tables / f"{REAL_TABLE}.json", "present", name, parameter)
    present = find_rule(
        tables / f"{SYNTHETIC_TABLE}.json", "present", name, parameter
    )
    absent = find_rule(
        tables / f"{SYNTHETIC_TABLE}.json", "absent", name, parameter
    )
    return [
        silver["correct_lost"],
        silver["wrong_removed"],
        present["correct_lost"],
        present["wrong_removed"],
        absent["wrong_removed"],
    ]


def render_thesis_latex(tables: Path) -> str:
    """Render the 5-column thesis table: count with share, two row blocks, bold best.

    The five data columns cover the silver development part (correct lost,
    wrong removed), the synthetic real works (correct lost, wrong removed)
    and the synthetic invented works (wrong removed); each share is of the
    base shown in its column header. Within each block, the lowest correct
    links lost and the highest wrong links removed are bold; ties are all bold.
    """
    silver = read_group(tables / f"{REAL_TABLE}.json", "present")
    present = read_group(tables / f"{SYNTHETIC_TABLE}.json", "present")
    absent = read_group(tables / f"{SYNTHETIC_TABLE}.json", "absent")
    wholes = [
        as_int(silver["n_correct"]),
        as_int(silver["n_wrong"]),
        as_int(present["n_correct"]),
        as_int(present["n_wrong"]),
        as_int(absent["n_links"]),
    ]
    out = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Silver development part}"
        r" & \multicolumn{2}{c}{Synthetic, real works}"
        r" & Invented works \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}",
        r"Rule & Correct lost & Wrong removed"
        r" & Correct lost & Wrong removed & Wrong removed \\",
        f" & (of {wholes[0]}) & (of {wholes[1]})"
        f" & (of {wholes[2]}) & (of {wholes[3]}) & (of {wholes[4]}) \\\\",
    ]
    for title, rows in THESIS_BLOCKS:
        out.append(r"\midrule")
        out.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        counts = [thesis_counts(tables, name, value) for _, name, value in rows]
        best = [
            min(row[0] for row in counts),
            max(row[1] for row in counts),
            min(row[2] for row in counts),
            max(row[3] for row in counts),
            max(row[4] for row in counts),
        ]
        for (label, _, _), row in zip(rows, counts, strict=True):
            cells = []
            for column, value in enumerate(row):
                text = f"{value} ({percent(value, wholes[column]):.1f}\\,\\%)"
                cells.append(
                    rf"\textbf{{{text}}}" if value == best[column] else text
                )
            out.append(f"\\quad {label} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(out) + "\n"


def draw_score(plt: ModuleType, points: Points) -> object:
    """Draw the small figure: the minimum BM25 score with 30, 40, 50 marked."""
    colour = crest(len(LINE_RULES) + len(POINT_RULES))[-1]
    fig, axis = plt.subplots(figsize=(3.6, 2.3), layout="constrained")
    score = points["R1_score"]
    axis.plot(*zip(*score, strict=True), "-o", markersize=2, color=colour, lw=1)
    for threshold in ANNOTATED_SCORES:
        x, y = score[round(threshold / SCORE_STEP)]
        axis.plot(x, y, "o", markersize=5, color=colour)
        axis.annotate(
            f"{threshold:g}",
            (x, y),
            textcoords="offset points",
            xytext=(5, -8),
            fontsize=8,
        )
    axis.set_xlabel("correct links lost,\nsilver development part (%)", fontsize=8)
    axis.set_ylabel("wrong links removed,\nsilver development part (%)", fontsize=8)
    axis.tick_params(labelsize=8)
    axis.set_xlim(-2, 102)
    axis.set_xticks(range(0, 101, 20))
    axis.set_ylim(-2, 104)
    return fig


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="PlotAcceptance", description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--palette", choices=("default", "crest"), default="default")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Write the figure; return 1 if matplotlib is missing."""
    args = build_parser().parse_args(argv)
    points = build_points(args.tables)
    silver_points = build_silver_points(args.tables)
    rows = build_table(args.tables)
    (args.tables / "thesis-table.md").write_text(
        render_markdown(rows), encoding="utf-8"
    )
    (args.tables / "thesis-table.tex").write_text(
        render_thesis_latex(args.tables), encoding="utf-8"
    )
    try:
        plt = load_pyplot(True)
    except ImportError:
        print("PlotAcceptance: matplotlib is missing", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    for stem, fig in (
        ("acceptance_tradeoff", draw(plt, points, args.palette)),
        ("acceptance_score", draw_score(plt, silver_points)),
    ):
        for suffix in ("png", "pdf"):
            fig.savefig(  # type: ignore[attr-defined]
                args.out / f"{stem}.{suffix}",
                dpi=IMAGE_DPI,
                metadata={"CreationDate": None} if suffix == "pdf" else None,
            )
        plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
