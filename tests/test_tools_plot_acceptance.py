"""Tests of the by-hand tool ``tools/plots/PlotAcceptance.py``."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from golden import load_script

tool = load_script("tools", "plots/PlotAcceptance")
ROOT = Path(__file__).parents[1]
RECORD = ROOT / "runs" / "2026-11-16-acceptance-tradeoff" / "tables"


def _rules(lost: int, removed: int) -> list[dict[str, object]]:
    rules: list[dict[str, object]] = [
        {
            "name": "R1_score",
            "parameter": t,
            "correct_lost": int(t) % 7 + lost,
            "wrong_removed": int(t) % 5 + removed,
        }
        for t in (0.0, 30.0, 40.0, 50.0)
    ]
    rules += [
        {
            "name": name,
            "parameter": None,
            "correct_lost": len(name) % 3 + lost,
            "wrong_removed": len(name) % 4 + removed,
        }
        for name in ("R3_author", "R4_year", "R3_or_R4", "R3_and_R4")
    ]
    return rules


def _write(path: Path, groups: dict[str, tuple[int, int, int, int]]) -> None:
    body = {
        group: {
            "n_links": n_correct + n_wrong,
            "n_correct": n_correct,
            "n_wrong": n_wrong,
            "rules": _rules(lost, removed),
        }
        for group, (n_correct, n_wrong, lost, removed) in groups.items()
    }
    path.write_text(json.dumps({"groups": body}))


def _fixture(tmp_path: Path) -> Path:
    _write(tmp_path / "silver-dev.json", {"present": (20, 10, 1, 2)})
    _write(tmp_path / "dev207-gemma.json", {"present": (13, 1, 0, 0)})
    _write(
        tmp_path / "synthetic-gemma.json",
        {"present": (46, 13, 1, 1), "absent": (0, 40, 0, 3)},
    )
    return tmp_path


def test_points_are_percentages_of_the_two_tables(tmp_path: Path) -> None:
    points = tool.build_points(_fixture(tmp_path))
    first = points["R1_score"][0]
    assert first == (100.0 * 1 / 20, 100.0 * 3 / 40)
    assert len(points["R3_author"]) == 1


def test_table_values_equal_the_json_tables() -> None:
    rows = tool.build_table(RECORD)
    silver = json.loads((RECORD / "silver-dev.json").read_text())["groups"]["present"]
    synth = json.loads((RECORD / "synthetic-gemma.json").read_text())["groups"]
    by_key = {(r["name"], r["parameter"]): r for r in silver["rules"]}
    absent = {(r["name"], r["parameter"]): r for r in synth["absent"]["rules"]}
    assert len(rows) == 1 + len(tool.TABLE_ROWS)
    for (label, name, parameter), row in zip(tool.TABLE_ROWS, rows[1:], strict=True):
        assert row[0] == label
        lost = int(re.match(r"(\d+) ", row[1]).group(1))  # type: ignore[union-attr]
        assert lost == by_key[(name, parameter)]["correct_lost"]
        removed = int(re.match(r"(\d+) ", row[2]).group(1))  # type: ignore[union-attr]
        assert removed == by_key[(name, parameter)]["wrong_removed"]
        gain = int(re.match(r"(\d+) ", row[7]).group(1))  # type: ignore[union-attr]
        assert gain == absent[(name, parameter)]["wrong_removed"]
    assert silver["n_correct"] == 385 and silver["n_wrong"] == 199
    assert rows[1][1].endswith("(2.6\\%)")


def test_table_renderings(tmp_path: Path) -> None:
    rows = tool.build_table(_fixture(tmp_path))
    markdown = tool.render_markdown(rows).splitlines()
    assert len(markdown) == 2 + len(tool.TABLE_ROWS)
    assert "\\%" not in "".join(markdown)
    compact = tool.build_compact(tmp_path)
    latex = tool.render_latex(compact, tool.COMPACT_GROUPS)
    assert latex.startswith("\\begin{tabular}{l")
    assert latex.count("p{2.2cm}") == 4
    assert "\\multicolumn{2}{c}{silver development part}" in latex
    assert "\\multicolumn{2}{c}{synthetic set}" in latex
    assert "\\cmidrule(lr){2-3}" in latex and "\\cmidrule(lr){4-5}" in latex
    assert "dev207" not in latex and "Note" not in latex
    assert "$\\pm$" in latex and latex.rstrip().endswith("\\end{tabular}")
    assert "(of 20)" in compact[0][1] and "(of 40)" in compact[0][4]


def test_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    points = {
        name: [(float(i), float(i)) for i in range(25)]
        for name in (*tool.LINE_RULES, *tool.POINT_RULES)
    }
    plt = tool.load_pyplot(True)
    fig = tool.draw(plt, points, "crest")
    fig.savefig(tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 0


def test_thesis_table_blocks_and_bold() -> None:
    latex = tool.render_thesis_latex(RECORD)
    assert latex.startswith("\\begin{tabular}{@{}lrrrrr@{}}")
    assert "(of 385) & (of 199) & (of 46) & (of 13) & (of 745)" in latex
    assert "\\emph{Checks}" in latex and "\\emph{Minimum BM25 score}" in latex
    rows = {
        line.split("&")[0].strip(): line
        for line in latex.splitlines()
        if line.startswith("\\quad")
    }
    assert rows["\\quad first-author check"].endswith(
        "10 (2.6\\,\\%) & 119 (59.8\\,\\%)"
        " & \\textbf{0 (0.0\\,\\%)} & \\textbf{2 (15.4\\,\\%)}"
        " & 720 (96.6\\,\\%) \\\\"
    )
    assert "\\textbf{0 (0.0\\,\\%)}" in rows["\\quad author or year"]
    assert "\\textbf{140 (70.4\\,\\%)}" in rows["\\quad author and year"]
    assert "\\textbf{739 (99.2\\,\\%)}" in rows["\\quad author and year"]
    assert "\\textbf{6 (1.6\\,\\%)}" in rows["\\quad 30"]
    assert "\\textbf{4 (8.7\\,\\%)}" in rows["\\quad 30"]
    assert "\\textbf{117 (58.8\\,\\%)}" in rows["\\quad 50"]
    assert "\\textbf{4 (30.8\\,\\%)}" in rows["\\quad 50"]
    assert "\\textbf{585 (78.5\\,\\%)}" in rows["\\quad 50"]


def test_score_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    points = tool.build_silver_points(RECORD)
    plt = tool.load_pyplot(True)
    fig = tool.draw_score(plt, points)
    fig.savefig(tmp_path / "s.pdf")
    assert (tmp_path / "s.pdf").stat().st_size > 0
    assert (tmp_path / "s.pdf").stat().st_size > 0
