"""Tests of the by-hand tool ``tools/plots/PlotRuntime.py``.

The tool is loaded by path because nothing may import a tool by name. The
numbers are tested on a small committed fixture of run records and a
committed summary; the figure tests need matplotlib (dependency group
``plots``) and are skipped without it.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest
from golden import load_script

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "runtime_latency"
RUN = FIXTURE / "run-n1.jsonl"
LIVE = FIXTURE / "run-live-n8.jsonl"
SUMMARY = FIXTURE / "summary.json"


tool = load_script("tools", "plots/PlotRuntime")


def _fixture_values(retriever: str, extractor: str, layer: str) -> list[float]:
    """The seconds of the fixture that a figure must draw, read independently.

    Cold probes, steps that did not run and references without a retrieval
    are not drawn.
    """
    rows = [json.loads(line) for line in RUN.read_text().splitlines()]
    rows = [
        r
        for r in rows
        if r["kind"] == "measurement"
        and (r["retriever"], r["extractor"]) == (retriever, extractor)
    ]
    skipped = {
        r["entry_id"]
        for r in rows
        if r["layer"] == "retrieve" and r["status"] == "skipped"
    }
    return [
        r["seconds"]
        for r in rows
        if r["layer"] == layer
        and r["status"] == "ok"
        and (layer == "extract" or r["entry_id"] not in skipped)
    ]


def test_cells_hold_the_fixture_values_without_cold_or_skipped() -> None:
    # expects: every cell and layer holds exactly the ok values of the fixture;
    # the cold probes and the skipped reference are not among them
    loaded = tool.load_cells([RUN])
    cells, left_out = loaded.cells, loaded.left_out
    assert set(loaded.workers.values()) == {1}
    assert len(cells) == 9
    for (retriever, extractor), layers in cells.items():
        assert sorted(layers["compute"]) == sorted(
            _fixture_values(retriever, extractor, "compute_total")
        )
        assert len(layers["compute"]) == 4
        assert 9.9 not in layers["compute"]
    assert left_out[("title_bm25", "gemma")]["compute"] == 1
    assert left_out[("title_bm25", "grobid")]["extract"] == 1


def test_citations_extractor_has_only_a_compute_layer() -> None:
    # expects: the extractor without timed extraction has no extract and no
    # total values
    cells = tool.load_cells([RUN]).cells
    assert set(cells[("biblio", "llama")]) == {"compute"}


def test_summary_numbers_match_the_fixture() -> None:
    # expects: median, 95th percentile and counts of every box equal the
    # values computed from the raw fixture lines
    loaded = tool.load_cells([RUN])
    rows = tool.summarise_cells(loaded.cells, loaded.left_out, loaded.workers)
    # llama: compute only (3 cells); gemma and grobid: three layers (6 cells)
    assert len(rows) == 3 + 6 * 3
    row = next(
        r
        for r in rows
        if (r["retriever"], r["extractor"], r["layer"])
        == ("biblio", "gemma", "extract")
    )
    values = _fixture_values("biblio", "gemma", "extract")
    assert row["n_drawn"] == len(values) == 5
    assert row["median_seconds"] == pytest.approx(statistics.median(values))
    assert row["max_seconds"] == max(values)
    assert row["p95_seconds"] == pytest.approx(tool.percentile(values, 0.95))


def test_extract_from_joins_live_extraction_with_each_cell_per_entry() -> None:
    # expects: the llama column takes its extract from the live run at its own
    # worker count (8); total is compute plus extract per entry; the entry with
    # an extraction error and the one without a record have no extract, the
    # error entry has no total either but keeps its compute; the live column is
    # not drawn
    loaded = tool.load_cells([RUN, LIVE], {"llama": "llama-live"})
    assert set(loaded.workers.values()) == {1}
    assert loaded.extract_workers == {"llama": 8}
    assert {e for _, e in loaded.cells} == {"llama", "gemma", "grobid"}
    cell = loaded.cells[("title_bm25", "llama")]
    compute = dict(
        zip(
            ("p1#k0", "p1#k1", "p2#k2", "p3#k3"),
            _fixture_values("title_bm25", "llama", "compute_total"), strict=True,
        )
    )
    assert sorted(cell["extract"]) == [2.5, 4.0, 61.0]
    joined = (("p1#k0", 2.5), ("p1#k1", 4.0), ("p2#k2", 61.0))
    assert sorted(cell["total"]) == pytest.approx(
        sorted(compute[entry] + seconds for entry, seconds in joined)
    )
    assert len(cell["compute"]) == 4
    left = loaded.left_out[("title_bm25", "llama")]
    assert left["extract"] == 2 and left["total"] == 1
    # the other columns keep their own extraction
    assert len(loaded.cells[("title_bm25", "gemma")]["extract"]) == 5


def test_amdahl_curve_has_the_limits() -> None:
    # expects: S(1) = 1 and S tends to 1/f for many workers
    assert tool.amdahl_speedup(0.1, 1) == pytest.approx(1.0)
    assert tool.amdahl_speedup(0.1, 1e9) == pytest.approx(10.0, rel=1e-6)


@pytest.mark.plots
def test_figures_and_summary_are_written(tmp_path: Path) -> None:
    # expects: both figures as PNG and PDF, and a runtime_summary.json whose
    # cell numbers are those of the fixture
    pytest.importorskip("matplotlib")
    out = tmp_path / "plots"
    status = tool.main(
        ["--runs", str(RUN), "--summary", str(SUMMARY), "--out", str(out)]
    )
    assert status == 0
    for name in ("latency_grid", "scaling"):
        for suffix in ("png", "pdf"):
            assert (out / f"{name}.{suffix}").stat().st_size > 0
    summary = json.loads((out / "runtime_summary.json").read_text())
    assert summary["figures"] == ["latency_grid", "scaling"]
    row = next(
        c
        for c in summary["cells"]
        if (c["retriever"], c["extractor"], c["layer"])
        == ("exact_title", "grobid", "total")
    )
    values = _fixture_values("exact_title", "grobid", "total")
    assert row["median_seconds"] == pytest.approx(statistics.median(values))


def _with_biblio_at_eight_workers(tmp_path: Path) -> Path:
    """A copy of the fixture whose biblio cells were measured at N = 8."""
    rows = [json.loads(line) for line in RUN.read_text().splitlines()]
    for row in rows:
        if row.get("retriever") == "biblio":
            row["n_workers"] = 8
    path = tmp_path / "mixed.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_each_cell_uses_its_own_fewest_workers(tmp_path: Path) -> None:
    # expects: the biblio cells, measured only at N = 8 beside N = 1 cells,
    # are kept with their values and their own worker count; the others keep 1
    mixed = _with_biblio_at_eight_workers(tmp_path)
    loaded = tool.load_cells([mixed])
    assert len(loaded.cells) == 9
    assert {c: n for c, n in loaded.workers.items() if c[0] == "biblio"} == {
        ("biblio", e): 8 for e in ("llama", "gemma", "grobid")
    }
    assert {n for (r, _), n in loaded.workers.items() if r != "biblio"} == {1}
    for extractor in ("llama", "gemma", "grobid"):
        values = loaded.cells[("biblio", extractor)]["compute"]
        assert sorted(values) == sorted(
            _fixture_values("biblio", extractor, "compute_total")
        )
    assert loaded.dropped == {}


def test_a_cell_without_plotted_values_is_named_as_skipped(tmp_path: Path) -> None:
    # expects: a cell whose every step was skipped is not silently absent; it
    # is in dropped with a reason
    rows = [json.loads(line) for line in RUN.read_text().splitlines()]
    for row in rows:
        if row.get("retriever") == "exact_title" and row.get("extractor") == "llama":
            row["status"] = "skipped"
    path = tmp_path / "skipped.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    loaded = tool.load_cells([path])
    assert list(loaded.dropped) == ["cell exact_title/llama"]


@pytest.mark.plots
def test_two_renders_give_byte_equal_pdfs(tmp_path: Path) -> None:
    # expects: the PDF carries no creation date, so a rerun reproduces it
    pytest.importorskip("matplotlib")
    for name in ("first", "second"):
        out = tmp_path / name
        status = tool.main(
            ["--runs", str(RUN), "--summary", str(SUMMARY), "--out", str(out)]
        )
        assert status == 0
    for figure in ("latency_grid", "scaling"):
        first = (tmp_path / "first" / f"{figure}.pdf").read_bytes()
        assert first == (tmp_path / "second" / f"{figure}.pdf").read_bytes()
