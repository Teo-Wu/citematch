"""Tests of the by-hand tool ``tools/plots/PlotThesis.py``.

The tool is loaded by path because nothing may import a tool by name. The
rows and the tables are checked against the committed run records; the figure
tests need matplotlib (dependency group ``plots``) and are skipped without it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from citematch.core.contracts import BucketId, IdentityBucket, KeyScheme, WorkKey
from citematch.storage.jsonl import write_identity_buckets
from golden import load_script

ROOT = Path(__file__).parents[1]
PHASES = ROOT / "runs/2026-10-18-index-build-v7/phases.json"
AUDIT = ROOT / "runs/2026-09-24-preliminary-error-audit"
RUNTIME = ROOT / "runs/2026-10-18-runtime-latency-v7"
FINAL = ROOT / "runs/2026-10-18-dev207-final"
DROPIN = ROOT / "runs/2026-11-18-dropin"
RELEASED = ROOT / "runs/2026-11-18-silver-released"


tool = load_script("tools", "plots/PlotThesis")


def test_index_build_phases_add_up_to_the_recorded_times() -> None:
    # expects: the phases of the v7 build as in the README of the record: the
    # index rule (5817.4 s) plus the corpus hash, and the builder total 2701.8 s;
    # the download and projection of the download record (20:58:15 to 23:20:21,
    # 8526 s) comes first
    record = json.loads(PHASES.read_text())
    seconds = {p["name"]: p["seconds"] for p in record["phases"]}
    assert record["works"] == 464765485
    assert seconds["download and projection"] == 8526
    assert sum(seconds.values()) == pytest.approx(5827.87 + 8526, abs=0.05)
    builder = sum(v for k, v in seconds.items() if k.startswith(("builder", "commit")))
    assert builder == pytest.approx(2701.8, abs=0.05)
    assert not any("snapshot" in name for name in seconds)
    assert tool.format_duration(103) == "103 s"
    assert tool.format_duration(10926) == "3 h 02 min"
    assert tool.format_duration(14353.85) == "3 h 59 min"
    assert tool.format_duration(14370) == "4 h 00 min"
    assert tool.format_duration(1895.2) == "32 min"


def test_download_phase_equals_the_times_of_the_refetch_record() -> None:
    refetch = (ROOT / "runs/2026-10-17-openalex-download-v6/README.md").read_text()
    started = re.search(r"started (\d\d):(\d\d):(\d\d) CEST", refetch)
    finished = re.search(r"Finished (\d\d):(\d\d):(\d\d)\.", refetch)
    assert started is not None and finished is not None

    def clock(match: re.Match[str]) -> int:
        hours, minutes, seconds = (int(part) for part in match.groups())
        return hours * 3600 + minutes * 60 + seconds

    phase = json.loads(PHASES.read_text())["phases"][0]
    assert phase["name"] == "download and projection"
    assert phase["seconds"] == clock(finished) - clock(started)


@pytest.mark.plots
def test_index_build_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "indexbuild.pdf"
    assert tool.main(["index-build", f"--phases={PHASES}", f"--out={out}"]) == 0
    assert out.stat().st_size > 0


@pytest.mark.plots
def test_index_build_figure_has_no_legend_and_one_label_per_phase() -> None:
    # expects: every phase named once, labels (inside or arrow) never overlap
    pytest.importorskip("matplotlib")
    from matplotlib.text import Text

    phases = json.loads(PHASES.read_text())["phases"]
    fig, labels = tool.index_build_figure(phases)
    try:
        assert all(ax.get_legend() is None for ax in fig.axes)
        # the names without their parenthesis, each phase once, in order
        names = [re.sub(r" \(.*\)$", "", p["name"]) for p in phases]
        assert [name for name, _ in labels] == names
        texts = [t.get_text() for t in fig.axes[0].texts]
        for name in names:
            hits = [t for t in texts if " ".join(t.split()).startswith(name)]
            assert len(hits) == 1, name
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        # the plain text box: an annotation's own extent includes its arrow
        boxes = [Text.get_window_extent(t, renderer) for t in fig.axes[0].texts]
        for i, first in enumerate(boxes):
            for second in boxes[i + 1 :]:
                assert not first.overlaps(second)
        assert "  total 3 h 59 min" in texts
        assert not any("about" in t for t in texts)
    finally:
        fig.clf()


@pytest.mark.plots
def test_index_build_figure_is_byte_stable(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    outs = [tmp_path / "a.pdf", tmp_path / "b.pdf"]
    for out in outs:
        assert tool.main(["index-build", f"--phases={PHASES}", f"--out={out}"]) == 0
    assert outs[0].read_bytes() == outs[1].read_bytes()


def test_the_audit_table_is_recomputed_from_the_record() -> None:
    table = tool.audit_table(AUDIT)
    assert table["resolved"] == {"correct": 277, "incorrect": 4, "uncertain": 48}
    assert table["identifier"] == {"correct": 21, "incorrect": 0, "uncertain": 17}
    assert table["metadata"] == {"correct": 112, "incorrect": 4, "uncertain": 73}
    assert table["no title"] == {"correct": 0, "incorrect": 0, "uncertain": 108}
    assert table["unresolved"] == {"correct": 133, "incorrect": 4, "uncertain": 198}


@pytest.mark.plots
def test_the_audit_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "audit.pdf"
    assert tool.main(["audit", f"--record={AUDIT}", f"--out={out}"]) == 0
    assert out.stat().st_size > 0


def test_latency_rows_are_read_from_the_idle_measurement() -> None:
    # expects: the compute_total medians and p90 of the README of the record
    # (0.56 / 1051 / 34.5 ms and 0.78 / 2173 / 56.3 ms) over the executed
    # references (166, 166 and 40), one worker
    rows = tool.latency_rows(RUNTIME)
    assert [(row.label, row.n_workers, row.n) for row in rows] == [
        ("exact-title step", 1, 166),
        ("BM25 title step", 1, 166),
        ("metadata step", 1, 40),
    ]
    assert [round(row.median * 1000, 2) for row in rows] == [0.56, 1050.73, 34.45]
    assert [round(row.p90 * 1000, 1) for row in rows] == [0.8, 2172.6, 56.3]
    assert all(row.p10 <= row.median <= row.p90 for row in rows)


def test_latency_series_are_grouped_by_step() -> None:
    # expects: one row per step and series, ordered by step, then by series
    idle = RUNTIME / "out-idle"
    rows = tool.latency_series(RUNTIME, [f"a={idle}", f"b={idle}"])
    assert [row.label for row in rows] == [
        "exact-title step, a",
        "exact-title step, b",
        "BM25 title step, a",
        "BM25 title step, b",
        "metadata step, a",
        "metadata step, b",
    ]


def test_latency_labels_carry_the_unit() -> None:
    assert tool.format_latency(1.8318) == "1.8 s"
    assert tool.format_latency(0.9991) == "1.0 s"
    assert tool.format_latency(61.386) == "61 s"
    assert tool.format_latency(0.0006191) == "620 µs"
    assert tool.format_latency(7.507e-05) == "75 µs"


@pytest.mark.plots
def test_latency_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "latency.pdf"
    assert tool.main(["latency", f"--record={RUNTIME}", f"--out={out}"]) == 0
    assert out.stat().st_size > 0


def test_outcome_bars_equal_the_record_metrics() -> None:
    # expects: the result table of the README of the record (correct, wrong,
    # not_linked, error of 207, version-aware, with the alias map)
    bars = tool.outcome_bars(FINAL)
    assert [
        (bar.label, bar.correct, bar.wrong, bar.not_linked, bar.error) for bar in bars
    ] == [
        ("unarXive released links", 103, 7, 97, 0),
        ("exact-title step alone", 145, 7, 55, 0),
        ("BM25 title step alone", 158, 8, 41, 0),
        ("metadata step alone", 25, 3, 179, 0),
        ("full chain", 164, 11, 32, 0),
    ]
    for bar in bars:
        assert bar.correct + bar.wrong + bar.not_linked + bar.error == 207


@pytest.mark.plots
def test_outcomes_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "outcomes.pdf"
    assert tool.main(["outcomes", f"--record={FINAL}", f"--out={out}"]) == 0
    assert out.stat().st_size > 0


@pytest.mark.plots
def test_steps_figure_without_released_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "steps-dev207.pdf"
    argv = ["outcomes", f"--record={FINAL}", "--without-released", f"--out={out}"]
    assert tool.main(argv) == 0
    assert out.stat().st_size > 0


def test_extractor_bars_equal_the_record() -> None:
    # expects: the metrics-*-chain.json files of the record (correct, wrong,
    # not_linked, error) and the steps.jsonl decided_by counts per step
    bars = tool.extractor_bars(
        FINAL, tool.GOLD_LABELS, tool.GOLD_CLASSES, tool.GOLD_ALIAS_MAP
    )
    assert [(bar.label, *bar.counts()) for bar in bars] == [
        ("Gemma (default extractor)", 145, 13, 6, 11, 32, 0),
        ("Llama", 147, 12, 6, 12, 30, 0),
        ("GROBID", 132, 21, 6, 16, 32, 0),
    ]
    stems = ("gemma-chain", "llama-chain", "grobid-chain")
    for bar, stem in zip(bars, stems, strict=True):
        outcome = tool.outcome_bar(FINAL, bar.label, stem)
        assert sum(bar.correct_by_step) == outcome.correct
        assert (bar.wrong, bar.not_linked, bar.error) == (
            outcome.wrong,
            outcome.not_linked,
            outcome.error,
        )


@pytest.mark.plots
def test_extractors_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "extractors.pdf"
    assert tool.main(["extractors", f"--record={FINAL}", f"--out={out}"]) == 0
    assert out.stat().st_size > 0


class _JudgeSeenError(Exception):
    """Raised by the spy that replaces ``build_judge`` in the tests below."""


def _judge_arguments(monkeypatch: pytest.MonkeyPatch, groups: Path | None) -> object:
    """Return the version groups that ``extractor_bars`` hands to the judge."""
    seen: list[tuple[object, ...]] = []

    def spy(*args: object) -> None:
        seen.append(args)
        raise _JudgeSeenError

    monkeypatch.setattr(tool, "build_judge", spy)
    with pytest.raises(_JudgeSeenError):
        tool.extractor_bars(
            FINAL,
            tool.GOLD_LABELS,
            tool.GOLD_CLASSES,
            tool.GOLD_ALIAS_MAP,
            groups,
        )
    # the third argument is the ScoringBuckets of the buckets and the groups
    return seen[0][2].version_groups  # type: ignore[attr-defined]


def test_extractor_bars_pass_no_version_groups_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # expects: without the argument the judge gets an empty tuple of groups
    assert _judge_arguments(monkeypatch, None) == ()


def test_extractor_bars_read_the_version_groups(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # expects: the buckets of the given file reach the judge as version groups
    groups = tmp_path / "groups.jsonl"
    works = (
        WorkKey(KeyScheme.OPENALEX, "W1"),
        WorkKey(KeyScheme.ARXIV, "2001.00001"),
    )
    write_identity_buckets(groups, [IdentityBucket(BucketId("G1"), works)])
    given = _judge_arguments(monkeypatch, groups)
    assert isinstance(given, list) and len(given) == 1
    assert str(given[0].bucket_id) == "G1" and len(given[0].members) == 2


def test_extractors_command_takes_version_groups() -> None:
    # expects: the optional argument is parsed and defaults to None
    parser = tool.build_parser()
    base = ["extractors", f"--record={FINAL}", "--out=x.pdf"]
    assert parser.parse_args(base).version_groups is None
    given = parser.parse_args([*base, "--version-groups=g.jsonl"])
    assert given.version_groups == Path("g.jsonl")


SILVER = ROOT / "runs/2026-11-08-silver-extractors-full"
SILVER_GOLD = ROOT / "runs/2026-11-08-f5b-silver/chain-test/gold"
SILVER_GEMMA = ROOT / "runs/2026-11-08-f5c-silver/chain-test/pipeline"


def test_explicit_bars_equal_the_default_bars() -> None:
    # expects: naming the pipeline directories of the record by --bar gives
    # the bars of the default layout, with the given labels
    default = tool.extractor_bars(
        FINAL, tool.GOLD_LABELS, tool.GOLD_CLASSES, tool.GOLD_ALIAS_MAP
    )
    explicit = tool.extractor_bars(
        FINAL,
        tool.GOLD_LABELS,
        tool.GOLD_CLASSES,
        tool.GOLD_ALIAS_MAP,
        bars=[
            (f"bar {name}", FINAL / "pipeline" / name)
            for _, name in tool.EXTRACTOR_BARS
        ],
        split=tool.EXTRACTOR_SPLIT,
        labelled_only=True,
    )
    assert [bar.counts() for bar in explicit] == [bar.counts() for bar in default]
    assert next(bar.label for bar in explicit) == "bar gemma"


@pytest.mark.skipif(
    not (SILVER_GOLD / "labels.jsonl").exists(),
    reason="the F5b silver labels are regenerated, not committed",
)
def test_silver_extractor_bars_equal_the_record() -> None:
    # expects: on the kept positives of the silver test split, without the
    # alias map, the correct links are the paired counts of the record
    # (19,462 / 18,315 / 19,313) and the other outcomes those of the
    # metrics files
    bars = tool.extractor_bars(
        SILVER,
        SILVER_GOLD / "labels.jsonl",
        SILVER_GOLD / "version_classes.jsonl",
        None,
        SILVER / "evaluation/version-groups.jsonl",
        bars=[
            ("Gemma (default extractor)", SILVER_GEMMA),
            ("Llama", SILVER / "llama/pipeline"),
            ("GROBID", SILVER / "grobid/pipeline"),
        ],
        split="test",
        labelled_only=True,
    )
    assert [sum(bar.correct_by_step) for bar in bars] == [19462, 18315, 19313]
    for bar, name in zip(bars, ("gemma", "llama", "grobid"), strict=True):
        metrics = json.loads((SILVER / f"evaluation/metrics-{name}.json").read_text())
        assert sum(bar.correct_by_step) + bar.wrong == metrics["n_ok"]
        assert bar.not_linked == metrics["n_no_match"] + metrics["n_missing"]
        assert bar.error == metrics["n_error"]
        assert sum(bar.counts()) == metrics["n"]


def test_parse_bars_splits_label_and_directory() -> None:
    # expects: the first "=" separates the label from the directory
    assert tool.parse_bars(["Gemma (default extractor)=a/b", "L=c=d"]) == [
        ("Gemma (default extractor)", Path("a/b")),
        ("L", Path("c=d")),
    ]
    with pytest.raises(ValueError):
        tool.parse_bars(["no-separator"])
    with pytest.raises(ValueError):
        tool.parse_bars(["=dir"])


def test_extractors_command_layout_options_default_to_dev207() -> None:
    # expects: without the new options the figure of dev207 is drawn as before
    parser = tool.build_parser()
    args = parser.parse_args(["extractors", f"--record={FINAL}", "--out=x.pdf"])
    assert args.bar is None
    assert args.split == "dev207"
    assert not args.labelled_only and not args.thesis_names
    assert not args.no_alias_map
    assert args.axis_label == "references of dev207"
    assert args.min_label == tool.OUTCOME_MIN_LABEL
    assert args.label_offset == tool.OUTCOME_LABEL_OFFSET


def test_thesis_segment_names_follow_the_thesis_vocabulary() -> None:
    # expects: the thesis names of the steps and outcomes, same fills
    assert [name for name, *_ in tool.EXTRACTOR_SEGMENTS_THESIS] == [
        "correct, exact-title step",
        "correct, BM25 title step",
        "correct, metadata step",
        "wrong link",
        "unlinked",
        "error",
    ]
    assert [style for _, *style in tool.EXTRACTOR_SEGMENTS_THESIS] == [
        style for _, *style in tool.EXTRACTOR_SEGMENTS
    ]


@pytest.mark.plots
@pytest.mark.skipif(
    not (SILVER_GOLD / "labels.jsonl").exists(),
    reason="the F5b silver labels are regenerated, not committed",
)
def test_silver_extractors_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "extractors-silver.pdf"
    argv = [
        "extractors",
        f"--record={SILVER}",
        f"--labels={SILVER_GOLD / 'labels.jsonl'}",
        f"--classes={SILVER_GOLD / 'version_classes.jsonl'}",
        "--no-alias-map",
        f"--version-groups={SILVER / 'evaluation/version-groups.jsonl'}",
        f"--bar=Gemma (default extractor)={SILVER_GEMMA}",
        f"--bar=Llama={SILVER / 'llama/pipeline'}",
        f"--bar=GROBID={SILVER / 'grobid/pipeline'}",
        "--split=test",
        "--labelled-only",
        "--thesis-names",
        "--axis-label=references of the silver test split",
        "--min-label=2100",
        "--label-offset=29",
        f"--out={out}",
    ]
    assert tool.main(argv) == 0
    assert out.stat().st_size > 0


def test_realuse_bars_equal_the_records() -> None:
    # expects: the headline counts of the drop-in and the released-links records
    bars = tool.realuse_bars(DROPIN, RELEASED)
    assert [
        (bar.label, bar.correct, bar.wrong, bar.not_linked, bar.error) for bar in bars
    ] == [
        ("citematch", 200, 3, 4, 0),
        ("unarXive 2024 release", 164, 4, 39, 0),
        ("unarXive 2022 release", 106, 4, 97, 0),
    ]


@pytest.mark.plots
def test_realuse_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "realuse-dev207.pdf"
    argv = ["realuse", f"--dropin={DROPIN}", f"--released={RELEASED}", f"--out={out}"]
    assert tool.main(argv) == 0
    assert out.stat().st_size > 0


def test_matching_groups_equal_the_released_record() -> None:
    groups = tool.matching_groups(RELEASED)
    assert [group.header for group in groups] == [
        "test89 (n = 89)",
        "dev207 (n = 207)",
    ]
    assert [
        [(bar.label, bar.correct, bar.wrong, bar.not_linked) for bar in group.bars]
        for group in groups
    ] == [
        [("citematch", 75, 4, 10), ("unarXive 2022", 55, 1, 33)],
        [("citematch", 164, 11, 32), ("unarXive 2022", 106, 4, 97)],
    ]


@pytest.mark.plots
def test_matching_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "matching-released.pdf"
    argv = ["matching", f"--released={RELEASED}", f"--out={out}"]
    assert tool.main(argv) == 0
    assert out.stat().st_size > 0
