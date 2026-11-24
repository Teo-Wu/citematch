"""Tests of the by-hand tool ``tools/plots/PlotSilver.py``.

The tool is loaded by path because nothing may import a tool by name. The
rows are checked against the committed run records; the figure tests need
matplotlib (dependency group ``plots``) and are skipped without it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from golden import load_script

ROOT = Path(__file__).parents[1]
RECORD = ROOT / "runs/2026-11-03-silver-poc"


tool = load_script("tools", "plots/PlotSilver")


def test_accuracy_rows_equal_the_silver_strata() -> None:
    # expects: classes with an interval only, the numbers of the record, and
    # the standardised overall last
    groups = tool.accuracy_groups(RECORD)
    strata = json.loads((RECORD / "chain/evaluation/strata-chain.json").read_text())
    assert groups[-1].label == tool.OVERALL_LABEL
    assert groups[-1].estimates[0].value == pytest.approx(
        strata["overall"]["overall_strict"]["value"]
    )
    assert len(groups) == 9
    assert not any(g.label.startswith("N2") for g in groups)
    for group in groups:
        for estimate in group.estimates:
            assert estimate.low <= estimate.value <= estimate.high


def test_accuracy_rows_leave_out_a_negative_class_with_an_interval(
    tmp_path: Path,
) -> None:
    # expects: N2 is skipped even when it has an interval (n >= 20), because it
    # has a false-link rate and no accuracy
    strata = json.loads((RECORD / "chain/evaluation/strata-chain.json").read_text())
    strata["classes"]["N2"] = {"n": 339, "has_interval": True, "linked": {}}
    path = tmp_path / "chain/evaluation/strata-chain.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(strata))
    groups = tool.accuracy_groups(tmp_path)
    assert len(groups) == 9
    assert not any(g.label.startswith("N2") for g in groups)


def test_dev_references_are_the_dev207_chain_accuracies() -> None:
    # expects: strict 71 and version-aware 79 percent, none without the record
    lines = tool.dev_references(RECORD)
    assert [round(v, 2) for v, _ in lines] == [0.71, 0.79]
    assert "strict" in lines[0][1] and "version-aware" in lines[1][1]
    assert tool.dev_references(ROOT / "runs/none/x") == []


def test_robustness_rows_are_percentage_points_and_mark_missing_levels() -> None:
    # expects: drops in pp as the record's text file, one level only for
    # title_removed, venue present with a zero drop
    groups = {g.label: g for g in tool.robustness_groups(RECORD)}
    assert groups["OCR noise"].estimates[1].value == pytest.approx(34.4, abs=0.05)
    assert groups["title removed"].estimates[1] is None
    assert groups["venue rewritten (anchor only)"].estimates[0].value == 0.0


def test_synthetic_rows_cover_the_classes_of_both_sets() -> None:
    # expects: the six classes that have an interval in both sets, four
    # estimates each
    groups = tool.synthetic_groups(RECORD)
    assert [g.label for g in groups] == [
        "book chapter",
        "conference",
        "journal",
        "report",
        "software data web",
        "thesis",
    ]
    assert all(len(g.estimates) == 4 for g in groups)


FINAL = ROOT / "runs/2026-11-08-silver-ablations-final"


def test_step_groups_are_the_era_standardised_accuracies() -> None:
    # expects: four rows in the thesis names, the full chain last; each row
    # holds the era-standardised version-aware and strict accuracy of its
    # strata file, and the full chain equals the F5c headline 70.44 / 69.93
    groups = tool.step_groups(FINAL)
    assert [g.label for g in groups] == [
        "exact-title step alone",
        "BM25 title step alone",
        "metadata step alone",
        "full chain",
    ]
    for group, (_, variant) in zip(groups, tool.STEP_BARS, strict=True):
        overall = json.loads((FINAL / f"evaluation/strata-{variant}.json").read_text())[
            "overall"
        ]
        assert [e.value for e in group.estimates] == [
            overall["era_overall_version"]["value"],
            overall["era_overall_strict"]["value"],
        ]
    assert groups[-1].estimates[0].value == pytest.approx(0.7044, abs=0.00005)
    assert groups[-1].estimates[1].value == pytest.approx(0.6993, abs=0.00005)


def test_extractor_rows_carry_the_paired_difference_to_gemma() -> None:
    # expects: Gemma is the reference; Llama is 98 and GROBID 64 correct
    # entries below it with the recorded intervals, the sign flipped
    rows = tool.extractor_rows(RECORD)
    assert [r.label for r in rows] == ["Gemma (production)", "Llama", "GROBID"]
    assert rows[0].note == "reference"
    assert rows[1].note == "\u221298 (\u2212168 to \u221243)"
    assert rows[2].note == "\u221264 (\u221289 to \u221240)"


EXTRACTORS_FULL = ROOT / "runs/2026-11-08-silver-extractors-full/evaluation"
EXTRACTOR_STRATA = [
    EXTRACTORS_FULL / f"strata-{name}.json" for name in ("gemma", "llama", "grobid")
]


def test_extractor_type_rows_are_the_version_aware_accuracies() -> None:
    # expects: one row per class with an interval, without N2 and without
    # unpublished (n=8, no interval); per extractor the recorded
    # version-aware accuracy; the era-standardised overall last (Gemma
    # 70.44, Llama 66.54, GROBID 69.95)
    groups = tool.extractor_type_groups(EXTRACTOR_STRATA)
    labels = [g.label for g in groups]
    assert "journal (n=16,358)" in labels
    assert not any(label.startswith(("N2", "unpublished")) for label in labels)
    assert labels[-1] == tool.ERA_OVERALL_LABEL
    journal = groups[labels.index("journal (n=16,358)")]
    assert [round(e.value, 3) for e in journal.estimates] == [0.646, 0.581, 0.653]
    assert [round(e.value, 4) for e in groups[-1].estimates] == [
        0.7044,
        0.6654,
        0.6995,
    ]


def test_extractor_type_rows_reject_different_entry_counts(tmp_path: Path) -> None:
    # expects: strata files of different entries are not drawn side by side
    strata = json.loads(EXTRACTOR_STRATA[0].read_text())
    strata["classes"]["journal"]["n"] += 1
    changed = tmp_path / "strata.json"
    changed.write_text(json.dumps(strata))
    with pytest.raises(ValueError):
        tool.extractor_type_groups([EXTRACTOR_STRATA[0], changed])


def test_parse_strata_splits_label_and_file() -> None:
    assert tool.parse_strata(["Llama=a.json"]) == [("Llama", Path("a.json"))]
    with pytest.raises(ValueError):
        tool.parse_strata(["a.json"])


@pytest.mark.plots
def test_extractor_types_figure_is_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / "types.pdf"
    names = ("Gemma (default extractor)", "Llama", "GROBID")
    argv = ["extractor-types", "--out", str(out)]
    for name, path in zip(names, EXTRACTOR_STRATA, strict=True):
        argv += ["--strata", f"{name}={path}"]
    assert tool.main(argv) == 0
    assert out.stat().st_size > 1000


@pytest.mark.plots
@pytest.mark.parametrize(
    ("figure", "record"),
    [
        ("accuracy", RECORD),
        ("robustness", RECORD),
        ("synthetic", RECORD),
        ("steps", FINAL),
        ("extractors", RECORD),
    ],
)
def test_figures_are_written(figure: str, record: Path, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    out = tmp_path / f"{figure}.pdf"
    assert tool.main([figure, "--record", str(record), "--out", str(out)]) == 0
    assert out.stat().st_size > 1000


HPC = ROOT / "runs/2026-11-04-silver-hpc"


def test_wilson_matches_the_recorded_interval() -> None:
    # expects: the local Wilson equals the interval of the strata file
    hand = json.loads((HPC / "chain-hand/evaluation/strata-chain.json").read_text())
    block = hand["classes"]["old_style"]
    est = tool.wilson(round(block["version_aware"]["value"] * block["n"]), block["n"])
    assert est.low == pytest.approx(block["version_aware"]["wilson"][0], abs=1e-6)
    assert est.high == pytest.approx(block["version_aware"]["wilson"][1], abs=1e-6)


def test_era_rows_have_two_wilson_estimates_and_no_n2() -> None:
    # expects: one estimate per era, N2 and classes without interval left out
    groups = tool.era_groups(HPC, "test")
    assert len(groups) == 8
    assert not any(g.label.startswith("N2") for g in groups)
    for group in groups:
        assert len(group.estimates) == 2
        for e in group.estimates:
            assert e.low <= e.value <= e.high


def test_judged_rows_show_the_judged_false_link_rate_only() -> None:
    # expects: the last row is the judged 37/84, no silver N2 link rate
    groups = tool.judged_groups(HPC)
    last = groups[-1]
    assert last.estimates[0] is None
    assert last.estimates[1].value == pytest.approx(37 / 84)
    assert groups[-3].estimates[1].value == pytest.approx(29 / 41)
    assert groups[-2].estimates[1].value == pytest.approx(6 / 37)
    assert "N2" not in " ".join(g.label for g in groups)


SYNTHETIC = ROOT / "runs/2026-11-15-synthetic-run"
SYNTH_KEYS = ("gemma", "llama", "grobid")


def present_cell(n: int, correct: int, wrong: int, unlinked: int) -> dict[str, int]:
    return {
        "n": n,
        "correct": correct,
        "wrong": wrong,
        "unlinked": unlinked,
        "error": 0,
    }


def small_synthetic_record(tmp_path: Path) -> Path:
    """Write a score file of two types with the format of the real one."""
    arms = {}
    for shift, key in enumerate(SYNTH_KEYS):
        correct = 8 - shift
        arms[key] = {
            "present": {
                "overall": {"all": present_cell(20, correct, 2, 18 - correct)},
                "type_bin": {
                    f"{t}|{b}": present_cell(5, correct // 4, 1, 4 - correct // 4)
                    for t in ("journal", "thesis")
                    for b in ("B0", "B1")
                },
                "step": {
                    "exact_title": present_cell(10, correct - 5, 1, 0),
                    "title_bm25": present_cell(4, 4, 0, 0),
                    "biblio": present_cell(1, 1, 0, 0),
                    "none": present_cell(5, 0, 0, 5),
                },
            },
            "absent": {
                "overall": {"all": {"n": 20, "links": 12, "unlinked": 8, "error": 0}},
                "type_bin": {
                    f"{t}|{b}": {"n": 5, "links": 3, "unlinked": 2, "error": 0}
                    for t in ("journal", "thesis")
                    for b in ("B0", "B1")
                },
                "step": {
                    "exact_title": {"n": 2, "links": 2, "unlinked": 0, "error": 0},
                    "title_bm25": {"n": 9, "links": 9, "unlinked": 0, "error": 0},
                    "biblio": {"n": 1, "links": 1, "unlinked": 0, "error": 0},
                    "none": {"n": 8, "links": 0, "unlinked": 8, "error": 0},
                },
            },
        }
    path = tmp_path / "evaluation/synthetic-score.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"arms": arms, "pairs": {}}))
    return tmp_path


def test_synthetic_present_rows_of_a_small_record(tmp_path: Path) -> None:
    # expects: one row per type with the counts of both bins together (correct,
    # wrong, unlinked, error) per extractor, then the overall row
    groups = tool.synthetic_present_groups(small_synthetic_record(tmp_path))
    assert [g.label for g in groups] == [
        "journal article (n=10)",
        "thesis (n=10)",
        "all present references (n=20)",
    ]
    assert [b.counts for b in groups[0].bars] == [
        (4, 2, 4, 0),
        (2, 2, 6, 0),
        (2, 2, 6, 0),
    ]
    assert [b.counts for b in groups[-1].bars] == [
        (8, 2, 10, 0),
        (7, 2, 11, 0),
        (6, 2, 12, 0),
    ]


def test_synthetic_stacks_add_up_to_the_references(tmp_path: Path) -> None:
    # expects: present = three steps, wrong, unlinked, error; absent = three
    # steps, unlinked, error; both sum to the 20 references
    record = small_synthetic_record(tmp_path)
    present = tool.synthetic_stacks(record, "present")
    absent = tool.synthetic_stacks(record, "absent")
    assert present[0].counts == (3, 4, 1, 2, 10, 0)
    assert absent[0].counts == (2, 9, 1, 8, 0)
    assert all(sum(s.counts) == 20 for s in (*present, *absent))
    assert len(tool.synthetic_segments("present")) == 6
    assert len(tool.synthetic_segments("absent")) == 5


def test_synthetic_stacks_reject_counts_that_do_not_add_up(tmp_path: Path) -> None:
    record = small_synthetic_record(tmp_path)
    path = record / "evaluation/synthetic-score.json"
    score = json.loads(path.read_text())
    score["arms"]["llama"]["present"]["step"]["biblio"]["correct"] = 2
    path.write_text(json.dumps(score))
    with pytest.raises(ValueError, match="Llama"):
        tool.synthetic_stacks(record, "present")


def test_synthetic_absent_rows_are_counts_of_links_and_unlinked(
    tmp_path: Path,
) -> None:
    # expects: per type the links (all wrong), unlinked and error counts of both
    # bins together, then all
    groups = tool.synthetic_absent_groups(small_synthetic_record(tmp_path))
    assert [g.label for g in groups] == [
        "journal article (n=10)",
        "thesis (n=10)",
        f"{tool.SYNTH_ABSENT_ROW} (n=20)",
    ]
    for group in groups[:-1]:
        assert [b.counts for b in group.bars] == [(6, 4, 0)] * 3
    assert [b.counts for b in groups[-1].bars] == [(12, 8, 0)] * 3


def test_synthetic_figures_equal_the_score_file_of_the_run() -> None:
    # expects: every drawn count is a count of synthetic-score.json
    score = json.loads((SYNTHETIC / "evaluation/synthetic-score.json").read_text())
    present = tool.synthetic_present_groups(SYNTHETIC)
    absent = tool.synthetic_absent_groups(SYNTHETIC)
    stacks = {
        kind: tool.synthetic_stacks(SYNTHETIC, kind) for kind in ("present", "absent")
    }
    types = [k for k in tool.THESIS_CLASS_NAMES if k != "no_venue"]
    for index, key in enumerate(SYNTH_KEYS):
        arm = score["arms"][key]
        overall = arm["present"]["overall"]["all"]
        assert present[-1].bars[index].counts == (
            overall["correct"],
            overall["wrong"],
            overall["unlinked"],
            overall["error"],
        )
        assert sum(stacks["present"][index].counts[:3]) == overall["correct"]
        overall_absent = arm["absent"]["overall"]["all"]
        assert absent[-1].bars[index].counts == (
            overall_absent["links"],
            overall_absent["unlinked"],
            overall_absent["error"],
        )
        for groups, kind, fields in (
            (present, "present", ("correct", "wrong", "unlinked", "error")),
            (absent, "absent", ("links", "unlinked", "error")),
        ):
            for group, type_key in zip(groups[:-1], types, strict=False):
                cells = [arm[kind]["type_bin"][f"{type_key}|{b}"] for b in ("B0", "B1")]
                assert group.bars[index].counts == tuple(
                    sum(c[f] for c in cells) for f in fields
                )
    # each wrong or unlinked share of the figure is wrong plus unlinked of the
    # file, so a type row and the overall row add up to the references
    assert all(sum(b.counts) == 1006 for b in present[-1].bars)
    assert all(sum(b.counts) == 994 for b in absent[-1].bars)


@pytest.mark.plots
def test_synthetic_figures_are_written(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    record = small_synthetic_record(tmp_path)
    for argv in (
        ["synthetic-present"],
        ["synthetic-absent"],
        ["synthetic-composition", "--kind", "present"],
        ["synthetic-composition", "--kind", "absent"],
    ):
        out = tmp_path / f"{'-'.join(argv)}.pdf"
        assert tool.main([*argv, "--record", str(record), "--out", str(out)]) == 0
        assert out.stat().st_size > 1000


F5B = ROOT / "runs/2026-11-08-f5b-silver"
F5C_PIPELINE = ROOT / "runs/2026-11-08-f5c-silver/chain-test/pipeline"
ABLATION_FINAL = ROOT / "runs/2026-11-08-silver-ablations-final"
GOLD = F5B / "chain-test/gold"
# The gold labels and version classes are regenerated by the F5b record and
# ignored by git, so these tests skip on a checkout that lacks them.
needs_gold = pytest.mark.skipif(
    not (GOLD / "labels.jsonl").exists(), reason="F5b gold files not regenerated"
)


def silver_inputs(record: Path) -> object:
    return tool.ScoringInputs(
        GOLD / "labels.jsonl",
        GOLD / "version_classes.jsonl",
        F5B / "silver/strata.jsonl",
        record / "evaluation/buckets.jsonl",
        record / "evaluation/version-groups.jsonl",
    )


@pytest.fixture(scope="module")
def step_stacks() -> list[object]:
    return tool.step_outcome_stacks(
        ABLATION_FINAL, F5C_PIPELINE, silver_inputs(ABLATION_FINAL)
    )


@needs_gold
def test_step_outcomes_equal_the_ablation_record(step_stacks: list[object]) -> None:
    # expects: per variant the correct count of paired.txt, correct plus wrong
    # equal to the linked entries of the strata files, and 28,432 in all
    paired = (ABLATION_FINAL / "evaluation/paired.txt").read_text()
    for stack, (_, variant) in zip(step_stacks, tool.STEP_BARS, strict=True):
        line = next(x for x in paired.splitlines() if x.startswith(f"{variant}:"))
        correct = int(line.split()[1].split("/")[0])
        strata = json.loads(
            (ABLATION_FINAL / f"evaluation/strata-{variant}.json").read_text()
        )
        linked = sum(c["linked"] for k, c in strata["classes"].items() if k != "N2")
        assert stack.counts[0] == correct
        assert stack.counts[0] + stack.counts[1] == linked
        assert sum(stack.counts) == 28432
        assert stack.counts[3] == 0
    assert step_stacks[-1].counts == (19462, 1770, 7200, 0)


EXTRACTOR_BAR_DIRS = (
    ("gemma", F5C_PIPELINE),
    ("llama", EXTRACTORS_FULL.parent / "llama/pipeline"),
    ("grobid", EXTRACTORS_FULL.parent / "grobid/pipeline"),
)


@needs_gold
def test_type_outcomes_equal_the_extractor_record() -> None:
    # expects: per extractor the totals of metrics-<extractor>.json (linked,
    # unlinked, error, version-aware correct) and per type the linked entries of
    # the strata file; the error count is exact per type
    inputs = silver_inputs(EXTRACTORS_FULL.parent)
    groups = tool.type_outcome_groups(
        [(name, path) for name, path in EXTRACTOR_BAR_DIRS], inputs
    )
    total_row = groups[-1]
    assert total_row.label == "all references (n=28,432)"
    for index, (name, _) in enumerate(EXTRACTOR_BAR_DIRS):
        metrics = json.loads((EXTRACTORS_FULL / f"metrics-{name}.json").read_text())
        strata = json.loads((EXTRACTORS_FULL / f"strata-{name}.json").read_text())
        correct, wrong, unlinked, error = total_row.bars[index].counts
        assert correct / 28432 == pytest.approx(
            metrics["accuracy_version_aware"]["value"]
        )
        assert correct + wrong == metrics["n_ok"]
        assert unlinked == metrics["n_no_match"]
        assert error == metrics["n_error"]
        by_name = {g.label.split(" (n=")[0]: g.bars[index].counts for g in groups[:-1]}
        for key, thesis in tool.THESIS_CLASS_NAMES.items():
            cls = strata["classes"].get(key)
            if cls is None:
                continue
            c, w, u, e = by_name[thesis]
            assert c + w == cls["linked"]
            assert c + w + u + e == cls["n"]
    assert [b.counts[3] for b in total_row.bars] == [0, 6, 0]


@pytest.mark.plots
def test_outcome_figures_are_written_from_counts(tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    groups = [
        tool.OutcomeGroup(
            "type (n=10)",
            (tool.Stack("A", (5, 2, 3, 0)), tool.Stack("B (x)", (6, 1, 2, 1))),
        )
    ]
    out = tmp_path / "groups.pdf"
    tool.draw_outcome_groups(groups, list(tool.OUTCOME_SEGMENTS), "axis", out)
    assert out.stat().st_size > 1000
    out = tmp_path / "stacks.pdf"
    tool.draw_stacks(
        [tool.Stack("a", (5, 2, 3, 0)), tool.Stack("b", (6, 1, 3, 0))],
        list(tool.OUTCOME_SEGMENTS),
        "axis",
        out,
    )
    assert out.stat().st_size > 1000


def test_with_reference_counts_rejects_bars_of_different_size() -> None:
    group = tool.OutcomeGroup("x", (tool.Stack("a", (1, 2)), tool.Stack("b", (1, 3))))
    with pytest.raises(ValueError, match="different reference counts"):
        tool.with_reference_counts([group])


@needs_gold
def test_type_stacks_are_the_gemma_bars_of_the_type_outcomes() -> None:
    # expects: one bar per type plus all references, equal to the Gemma bar of
    # each group of the three-extractor figure; the last bar sums to 28,432
    inputs = silver_inputs(EXTRACTORS_FULL.parent)
    stacks = tool.type_stacks(EXTRACTOR_BAR_DIRS[0], inputs)
    groups = tool.type_outcome_groups(list(EXTRACTOR_BAR_DIRS), inputs)
    assert [s.label for s in stacks] == [g.label for g in groups]
    assert [s.counts for s in stacks] == [g.bars[0].counts for g in groups]
    assert sum(stacks[-1].counts) == 28432


def test_synthetic_type_groups_pair_present_and_absent() -> None:
    # expects: per type a present and an absent bar of Gemma, equal to the
    # score file; the absent bar has no correct link and sums to the absent n
    groups = tool.synthetic_type_groups(SYNTHETIC)
    score = json.loads((SYNTHETIC / "evaluation/synthetic-score.json").read_text())
    gemma = score["arms"]["gemma"]
    last = groups[-1]
    assert last.label == "all references (present n=1,006, absent n=994)"
    present, absent = last.bars
    assert present.label == "present"
    assert absent.label == "absent"
    assert present.counts == tuple(
        gemma["present"]["overall"]["all"][k]
        for k in ("correct", "wrong", "unlinked", "error")
    )
    assert absent.counts[0] == 0
    assert sum(absent.counts) == 994
    assert all(g.bars[1].counts[0] == 0 for g in groups)


def test_extractor_table_rows_join_by_type_and_render() -> None:
    # expects: rows joined by type, a type missing in one set gets dashes, one
    # decimal, a thousands separator, the all row last
    def group(label: str, correct: tuple[int, ...], rest: int) -> tool.OutcomeGroup:
        return tool.OutcomeGroup(
            label, tuple(tool.Stack("x", (c, rest - c, 0, 0)) for c in correct)
        )

    silver = [
        group("thesis (n=2,000)", (1000, 500, 1999), 2000),
        group("no venue (n=10)", (5, 5, 5), 10),
        group("all references (n=2,010)", (1005, 505, 2004), 2010),
    ]
    synthetic = [
        group("thesis (n=8)", (4, 2, 8), 8),
        group("all present references (n=8)", (4, 2, 8), 8),
    ]
    rows = tool.extractor_table_rows(silver, synthetic)
    assert [r.label for r in rows] == ["thesis", "no venue", "all references"]
    assert rows[1].synthetic_n is None
    md = tool.extractor_table_markdown(rows).splitlines()
    assert md[2] == "| thesis | 2,000 | 50.0 | 25.0 | 100.0 | 8 | 50.0 | 25.0 | 100.0 |"
    assert md[3] == "| no venue | 10 | 50.0 | 50.0 | 50.0 | – | – | – | – |"
    tex = tool.extractor_table_latex(rows)
    assert (
        "thesis & 2{,}000 & 50.0 & 25.0 & 100.0 & 8 & 50.0 & 25.0 & 100.0 \\\\" in tex
    )
    assert "\\multicolumn{4}{c}{silver test part}" in tex
    assert "\\toprule" in tex and "\\bottomrule" in tex


@needs_gold
def test_extractor_table_equals_the_records() -> None:
    # expects: the all row equals the version-aware accuracy of
    # metrics-<extractor>.json (silver) and the present overall of the score
    # file (synthetic), both with one decimal
    inputs = silver_inputs(EXTRACTORS_FULL.parent)
    rows = tool.extractor_table_rows(
        tool.type_outcome_groups(list(EXTRACTOR_BAR_DIRS), inputs),
        tool.synthetic_present_groups(SYNTHETIC),
    )
    last = rows[-1]
    assert (last.silver_n, last.synthetic_n) == (28432, 1006)
    score = json.loads((SYNTHETIC / "evaluation/synthetic-score.json").read_text())
    for index, (name, _) in enumerate(EXTRACTOR_BAR_DIRS):
        metrics = json.loads((EXTRACTORS_FULL / f"metrics-{name}.json").read_text())
        assert last.silver[index] == pytest.approx(
            100 * metrics["accuracy_version_aware"]["value"]
        )
        overall = score["arms"][name]["present"]["overall"]["all"]
        assert last.synthetic[index] == pytest.approx(100 * overall["correct"] / 1006)
