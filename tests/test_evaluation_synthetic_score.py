"""Contract tests of the synthetic scoring module and ``EvaluateSynthetic.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

import json
from pathlib import Path

import pytest
from citematch.core.contracts import (
    Decision,
    DecisionStatus,
    EntryId,
    ErrorInfo,
    ErrorKind,
    Extraction,
    GoldLabel,
    InvariantError,
    KeyScheme,
    Outcome,
    RecordFormatError,
    StepAssignment,
    StepTiming,
    WorkKey,
)
from citematch.evaluation.synthetic_score import (
    Json,
    Presence,
    Row,
    breakdowns,
    compare_arms,
    paired_counts,
    precision_figures,
    read_assignments,
    read_expected,
    read_strata,
    read_twin_sources,
    report_arm,
    score_arm,
    score_real,
    split_unlabelled_pairs,
    twin_figures,
)
from citematch.storage.jsonl import (
    StrataRecord,
    TwinSourceRecord,
    read_step_record,
    write_decisions,
    write_extractions,
    write_labels,
    write_step_record,
)
from golden import load_script

ROOT = Path(__file__).parents[1]


tool = load_script("tools", "evaluation/EvaluateSynthetic")


def oa(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def eid(name: str) -> EntryId:
    return EntryId(f"synth-0#{name}")


IDS = [eid(n) for n in ("a1", "a2", "a3", "a4", "a5", "a6")]
# (type, bin, presence, expected work number or None)
SPEC = {
    "a1": ("journal", "B0", "present", 1),
    "a2": ("journal", "B1", "present", 2),
    "a3": ("thesis", "B0", "present", 3),
    "a4": ("journal", "B0", "absent", None),
    "a5": ("journal", "B1", "absent", None),
    "a6": ("thesis", "B1", "absent", None),
}
STRATA = {eid(n): StrataRecord(eid(n), t, b, p) for n, (t, b, p, _) in SPEC.items()}
EXPECTED = {eid(n): None if w is None else oa(w) for n, (_, _, _, w) in SPEC.items()}


def ok(name: str, work: int) -> Decision:
    return Decision(eid(name), DecisionStatus.OK, oa(work))


def no_match(name: str) -> Decision:
    return Decision(eid(name), DecisionStatus.NO_MATCH)


def failed(name: str) -> Decision:
    info = ErrorInfo(ErrorKind.PERMANENT, "X", "boom")
    return Decision(eid(name), DecisionStatus.ERROR, error=info)


def judge(entry_id: EntryId, key: WorkKey) -> tuple[bool, bool]:
    """Strict is right for the expected work; version-aware also for W99."""
    gold = EXPECTED[entry_id]
    strict = key == gold
    return strict, strict or key == oa(99)


# Arm A: a1 right (exact), a2 wrong (bm25), a3 unlinked, a4 wrong link (bm25),
# a5 unlinked, a6 error.
DECISIONS_A = [
    ok("a1", 1),
    ok("a2", 7),
    no_match("a3"),
    ok("a4", 8),
    no_match("a5"),
    failed("a6"),
]
STEPS_A = {
    eid("a1"): "exact_title",
    eid("a2"): "title_bm25",
    eid("a3"): "none",
    eid("a4"): "title_bm25",
    eid("a5"): "none",
    eid("a6"): "exact_title",
}
TITLES_A = {"a1": "T", "a2": "T", "a3": None, "a4": "T", "a5": None, "a6": "T"}
# Arm B: a1 wrong, a2 right by version (W99), a3 right (biblio), a4 unlinked,
# a5 and a6 unlinked.
DECISIONS_B = [
    ok("a1", 5),
    ok("a2", 99),
    ok("a3", 3),
    no_match("a4"),
    no_match("a5"),
    no_match("a6"),
]


def extractions(titles: dict[str, str | None]) -> list[Extraction]:
    return [Extraction(eid(n), title=t) for n, t in titles.items()]


def rows_a() -> list[Row]:
    return score_arm(IDS, EXPECTED, DECISIONS_A, STEPS_A, extractions(TITLES_A), judge)


def rows_b() -> list[Row]:
    steps = {e: "biblio" for e in IDS}
    return score_arm(IDS, EXPECTED, DECISIONS_B, steps, extractions(TITLES_A), judge)


def test_outcomes_of_one_arm() -> None:
    assert [r.outcome for r in rows_a()] == [
        "correct",
        "wrong",
        "unlinked",
        "wrong",
        "unlinked",
        "error",
    ]
    assert [r.has_title for r in rows_a()] == [True, True, False, True, False, True]


def test_version_correct_is_not_strict_correct() -> None:
    row = rows_b()[1]
    assert row.outcome == Outcome.CORRECT and not row.is_strict_correct


def test_present_breakdown_counts() -> None:
    present = breakdowns(rows_a(), STRATA, Presence.PRESENT)
    assert present["overall"]["all"] == {
        "n": 3,
        "correct": 1,
        "correct_strict": 1,
        "wrong": 1,
        "unlinked": 1,
        "error": 0,
        "accuracy_pct": 33.3,
        "accuracy_strict_pct": 33.3,
        "resolution_rate_pct": 66.7,
        "precision_pct": 50.0,
    }
    assert present["type_bin"]["journal|B0"]["correct"] == 1
    assert present["type_bin"]["thesis|B0"]["unlinked"] == 1
    assert present["step"]["exact_title"]["correct"] == 1
    assert present["step"]["title_bm25"]["wrong"] == 1
    assert present["title"]["no_title"]["n"] == 1


def test_absent_breakdown_counts_links_per_step_and_title() -> None:
    absent = breakdowns(rows_a(), STRATA, Presence.ABSENT)
    assert absent["overall"]["all"] == {
        "n": 3,
        "links": 1,
        "unlinked": 1,
        "error": 1,
        "link_rate_pct": 33.3,
    }
    assert absent["step"]["title_bm25"]["links"] == 1
    assert absent["step_title"]["title_bm25|title"]["links"] == 1
    assert absent["title"]["no_title"]["links"] == 0
    assert absent["type_bin"]["journal|B0"]["links"] == 1


def test_precision_over_all_and_over_present_only() -> None:
    figures = precision_figures(rows_a(), STRATA)
    # Links: a1 right, a2 wrong, a4 wrong link -> 1 of 3 over all, 1 of 2 present.
    assert figures["all_entries"] == {
        "n": 6,
        "links": 3,
        "correct": 1,
        "precision_pct": 33.3,
    }
    assert figures["present_only"] == {
        "n": 3,
        "links": 2,
        "correct": 1,
        "precision_pct": 50.0,
    }


def test_paired_counts_and_arm_comparison() -> None:
    assert paired_counts(
        {eid("a1"): True, eid("a2"): False}, {eid("a1"): False, eid("a2"): False}
    ) == {"n": 2, "both": 0, "only_first": 1, "only_second": 0, "neither": 1}
    pairs = compare_arms(rows_a(), rows_b(), STRATA)
    present = pairs["present_version"]["overall"]
    assert (present["both"], present["only_first"], present["only_second"]) == (0, 1, 2)
    absent = pairs["absent_links"]["overall"]
    assert (absent["only_first"], absent["only_second"], absent["neither"]) == (1, 0, 2)
    assert pairs["absent_links"]["by_type"]["journal"]["only_first"] == 1


def test_twins_are_paired_with_their_real_entries() -> None:
    twin_ids = [EntryId("twin-0#b0"), EntryId("twin-0#b1")]
    real_ids = [EntryId("1#r0"), EntryId("1#r1")]
    sources = [
        TwinSourceRecord(t, r, "journal")
        for t, r in zip(twin_ids, real_ids, strict=True)
    ]
    twin_rows = [
        Row(twin_ids[0], Outcome.CORRECT, True, "exact_title", True),
        Row(twin_ids[1], Outcome.WRONG, False, "title_bm25", True),
    ]
    real_rows = {
        real_ids[0]: Row(real_ids[0], Outcome.CORRECT, True, "none", False),
        real_ids[1]: Row(real_ids[1], Outcome.UNLINKED, False, "none", False),
    }
    figures = twin_figures(twin_rows, real_rows, sources)
    overall = figures["version"]["overall"]
    assert (overall["both"], overall["only_first"], overall["only_second"]) == (1, 0, 0)
    assert overall["neither"] == 1
    assert overall["twin_accuracy_pct"] == 50.0
    assert figures["strict"]["by_class"]["journal"]["n"] == 2


def test_pairs_without_a_real_label_are_excluded_and_listed() -> None:
    twin_ids = [EntryId("twin-0#b0"), EntryId("twin-0#b1")]
    real_ids = [EntryId("1#r0"), EntryId("1#r1")]
    sources = [
        TwinSourceRecord(t, r, "journal")
        for t, r in zip(twin_ids, real_ids, strict=True)
    ]
    kept, excluded = split_unlabelled_pairs(sources, [GoldLabel(real_ids[0], oa(1))])
    assert kept == sources[:1] and excluded == sources[1:]
    twin_rows = [Row(t, Outcome.CORRECT, True, "exact_title", True) for t in twin_ids]
    real_rows = {real_ids[0]: Row(real_ids[0], Outcome.CORRECT, True, "none", False)}
    figures = twin_figures(twin_rows, real_rows, kept, excluded)
    assert figures["strict"]["overall"]["twin_accuracy_pct"] == 100.0
    assert figures["excluded_pairs"] == {
        "n": 1,
        "entry_ids": ["twin-0#b1 / 1#r1"],
    }
    document = {"arms": {"a": {"twins": figures}}}
    text = tool.render_text(document)  # type: ignore[arg-type]
    assert "twin-0#b1 / 1#r1" in text
    assert "excluded_pairs" not in twin_figures(twin_rows, real_rows, kept)


def test_missing_records_are_errors() -> None:
    with pytest.raises(InvariantError, match="no decision"):
        score_arm(
            IDS, EXPECTED, DECISIONS_A[:-1], STEPS_A, extractions(TITLES_A), judge
        )
    with pytest.raises(InvariantError, match="no extraction"):
        score_arm(
            IDS, EXPECTED, DECISIONS_A, STEPS_A, extractions(TITLES_A)[:-1], judge
        )
    with pytest.raises(InvariantError, match="no step assignment"):
        score_arm(IDS, EXPECTED, DECISIONS_A, {}, extractions(TITLES_A), judge)
    with pytest.raises(InvariantError, match="no gold label"):
        score_real(IDS[:1], [], [], judge)


def test_render_text_has_the_counts() -> None:
    present = breakdowns(rows_a(), STRATA, Presence.PRESENT)
    document = {"arms": {"a": {"present": present}}}
    text = tool.render_text(document)  # type: ignore[arg-type]
    assert "journal|B0" in text and "accuracy_pct" in text


# ------------------------------------------------------------- the tool


def _jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _pipeline(
    root: Path,
    decisions: list[Decision],
    steps: dict[EntryId, str],
    titles: dict[str, str | None],
    year: str = "2024",
) -> Path:
    chain = root / "chain_exact_title+title_bm25+biblio" / year / "synth"
    chain.mkdir(parents=True)
    write_decisions(chain / "decisions.jsonl", decisions)
    timings = [StepTiming("exact_title", 0.0, len(decisions), 0, 0, 0)]
    assignments = [
        StepAssignment(e, None if s == "none" else s) for e, s in steps.items()
    ]
    write_step_record(chain / "steps.jsonl", timings, assignments)
    extract = root / "extract" / year / "synth"
    extract.mkdir(parents=True)
    write_extractions(extract / "extractions.jsonl", extractions(titles))
    return root


def _gold_files(root: Path) -> tuple[Path, Path]:
    expected = root / "expected.jsonl"
    _jsonl(
        expected,
        [
            {"entry_id": e, "expected": "unlinked" if w is None else f"W{w}"}
            for e, (_, _, _, w) in ((eid(n), v) for n, v in SPEC.items())
        ],
    )
    strata = root / "strata.jsonl"
    _jsonl(
        strata,
        [
            {
                "entry_id": eid(n),
                "class": "x",
                "axes": {"type_class": t, "bin": b, "presence": p},
            }
            for n, (t, b, p, _) in SPEC.items()
        ],
    )
    return expected, strata


def test_read_inputs(tmp_path: Path) -> None:
    expected, strata = _gold_files(tmp_path)
    assert read_expected(expected) == EXPECTED
    assert read_strata(strata) == STRATA


def test_committed_synthetic_files_parse() -> None:
    generated = ROOT / "runs" / "2026-11-08-synthetic"
    for part in (generated / "generated", generated / "twins"):
        expected = read_expected(part / "gold" / "expected.jsonl")
        assert expected
    strata = read_strata(generated / "generated" / "strata.jsonl")
    assert strata.keys() == read_expected(
        generated / "generated" / "gold" / "expected.jsonl"
    ).keys()
    sources = read_twin_sources(generated / "twins" / "sources.jsonl")
    assert sources


def test_unknown_keys_and_bad_lines_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "expected.jsonl"
    _jsonl(path, [{"entry_id": "e#1", "expected": "W1", "typo": 1}])
    with pytest.raises(RecordFormatError, match=r"expected\.jsonl:1: unknown keys"):
        read_expected(path)
    _jsonl(path, [{"entry_id": "e#1"}])
    with pytest.raises(RecordFormatError, match="missing key"):
        read_expected(path)
    steps = tmp_path / "steps.jsonl"
    _jsonl(steps, [{"kind": "other"}])
    with pytest.raises(RecordFormatError, match="unknown kind"):
        read_step_record(steps)


def test_step_record_round_trip(tmp_path: Path) -> None:
    timings = [StepTiming("exact_title", 1.5, 3, 2, 1, 0)]
    assignments = [
        StepAssignment(eid("a1"), "exact_title"),
        StepAssignment(eid("a2"), None),
    ]
    path = tmp_path / "steps.jsonl"
    write_step_record(path, timings, assignments)
    assert read_step_record(path) == (timings, assignments)


def test_unknown_presence_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "strata.jsonl"
    axes = {"type_class": "t", "bin": "b", "presence": "maybe"}
    _jsonl(path, [{"entry_id": "e#1", "class": "x", "axes": axes}])
    with pytest.raises(InvariantError, match="unknown presence"):
        read_strata(path)
    pipeline = _pipeline(tmp_path / "p", DECISIONS_A, STEPS_A, TITLES_A)
    steps = read_assignments(sorted(pipeline.glob("chain_*/*/*/steps.jsonl")))
    assert steps == STEPS_A


def test_tool_scores_two_arms_with_twins(tmp_path: Path) -> None:
    expected, strata = _gold_files(tmp_path)
    arm_a = _pipeline(tmp_path / "a", DECISIONS_A, STEPS_A, TITLES_A)
    steps_b = {e: "biblio" for e in IDS}
    arm_b = _pipeline(tmp_path / "b", DECISIONS_B, steps_b, TITLES_A)
    # Twins: one entry, copying the real silver entry 1#r0.
    twin = EntryId("twin-0#b0")
    _jsonl(tmp_path / "twin-expected.jsonl", [{"entry_id": twin, "expected": "W1"}])
    _jsonl(
        tmp_path / "sources.jsonl",
        [{"entry_id": twin, "source": "1#r0", "work_id": "W1", "class": "journal"}],
    )
    write_labels(tmp_path / "real-labels.jsonl", [GoldLabel(EntryId("1#r0"), oa(1))])
    twin_arms = {}
    real_arms = {}
    for name, hit in (("a", True), ("b", False)):
        twin_arms[name] = _pipeline(
            tmp_path / f"t{name}",
            [Decision(twin, DecisionStatus.OK, oa(1 if hit else 2))],
            {twin: "exact_title"},
            {},
        )
        # The twin has an extraction row with a title.
        write_extractions(
            tmp_path / f"t{name}" / "extract" / "2024" / "synth" / "extractions.jsonl",
            [Extraction(twin, title="T")],
        )
        real_arms[name] = _pipeline(
            tmp_path / f"r{name}",
            [Decision(EntryId("1#r0"), DecisionStatus.OK, oa(1))],
            {EntryId("1#r0"): "exact_title"},
            {},
            year="2021",
        )
    out = tmp_path / "out"
    code = tool.main(
        [
            "--arm",
            f"a={arm_a}",
            "--arm",
            f"b={arm_b}",
            "--expected",
            str(expected),
            "--strata",
            str(strata),
            "--twin-arm",
            f"a={twin_arms['a']}",
            "--twin-arm",
            f"b={twin_arms['b']}",
            "--real-arm",
            f"a={real_arms['a']}",
            "--real-arm",
            f"b={real_arms['b']}",
            "--twin-expected",
            str(tmp_path / "twin-expected.jsonl"),
            "--twin-sources",
            str(tmp_path / "sources.jsonl"),
            "--real-labels",
            str(tmp_path / "real-labels.jsonl"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    document = json.loads((out / "synthetic-score.json").read_text())
    arm_a_figures = document["arms"]["a"]
    assert arm_a_figures["present"]["overall"]["all"]["correct"] == 1
    assert arm_a_figures["absent"]["overall"]["all"]["links"] == 1
    twin_a = arm_a_figures["twins"]["version"]["overall"]
    assert (twin_a["both"], twin_a["only_second"]) == (1, 0)
    twin_b = document["arms"]["b"]["twins"]["version"]["overall"]
    assert (twin_b["only_second"], twin_b["both"]) == (1, 0)
    pair = document["pairs"]["a vs b"]["present_version"]["overall"]
    assert pair["only_second"] == 1  # a3; W99 is no version here
    assert "== arms" in (out / "synthetic-score.txt").read_text()


def test_tool_rejects_bad_arm_spec() -> None:
    with pytest.raises(InvariantError, match="NAME=DIR"):
        tool.parse_arms(["nodir"])


def test_tool_rejects_real_version_groups_without_real_buckets() -> None:
    argv = ["--arm", "a=d", "--expected", "e", "--strata", "s", "--out", "o"]
    with pytest.raises(InvariantError, match="needs --real-buckets"):
        tool.main([*argv, "--real-version-groups", "g"])


def test_twin_sources_are_read_as_twin_pairs(tmp_path: Path) -> None:
    # expects: each line becomes a TwinSource of twin id, real id and class.
    path = tmp_path / "sources.jsonl"
    lines = [
        {"work_id": "W1", "entry_id": "twin-0#b0", "source": "1#r0", "class": "a"},
        {"work_id": "W2", "entry_id": "twin-0#b1", "source": "1#r1", "class": "b"},
    ]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    assert read_twin_sources(path) == [
        TwinSourceRecord(EntryId("twin-0#b0"), EntryId("1#r0"), "a"),
        TwinSourceRecord(EntryId("twin-0#b1"), EntryId("1#r1"), "b"),
    ]


def test_arm_report_holds_present_absent_and_precision_figures() -> None:
    # expects: the report carries the name and the figures of each part; the
    # twin figures are left out when there are none.
    rows = rows_a()
    report = report_arm("arm-a", rows, STRATA)
    assert report.name == "arm-a"
    assert set(report.figures) == {"present", "absent", "precision"}
    assert report.figures["present"] == breakdowns(rows, STRATA, Presence.PRESENT)
    assert report.figures["absent"] == breakdowns(rows, STRATA, Presence.ABSENT)
    assert report.figures["precision"] == precision_figures(rows, STRATA)


def test_arm_report_adds_the_twin_figures_when_given() -> None:
    # expects: given twin figures appear unchanged under "twins".
    twins: dict[str, Json] = {"version": {"overall": {"n": 0}}}
    report = report_arm("arm-a", rows_a(), STRATA, twins)
    assert report.figures["twins"] == twins
    assert set(report.figures) == {"present", "absent", "precision", "twins"}
