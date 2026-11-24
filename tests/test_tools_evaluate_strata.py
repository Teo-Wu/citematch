"""Tests of the by-hand tool ``tools/evaluation/EvaluateStrata.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from citematch.core.contracts import (
    BibEntry,
    Decision,
    DecisionStatus,
    EntryId,
    GoldLabel,
    InvariantError,
    KeyScheme,
    RecordFormatError,
    VersionClass,
    WorkKey,
)
from citematch.evaluation.scoring import write_bucket_meta
from citematch.storage.jsonl import (
    write_bib_entries,
    write_decisions,
    write_identity_buckets,
    write_labels,
    write_version_classes,
)
from golden import load_script

tool = load_script("tools", "evaluation/EvaluateStrata")

REAL = {"A": 0.6, "B": 0.2}


def _outcomes() -> list[object]:
    """Class A: 20 entries, 15 right, 18 linked; B: 5, 2 right, 4 linked;
    N2: 10 entries, 2 linked. Every paper holds one entry of each kind."""
    out: list[object] = []
    out.extend(tool.Outcome(f"a{i}", "A", i < 15, i < 10, i < 18) for i in range(20))
    out.extend(tool.Outcome(f"b{i}", "B", i < 2, i < 1, i < 4) for i in range(5))
    out.extend(tool.Outcome(f"n{i}", "N2", False, False, i < 2) for i in range(10))
    return out


def test_point_figures_standardise_to_the_real_shares() -> None:
    # expects: overall = (0.6*0.75 + 0.2*0.4) / 0.8 = 0.6625 with coverage 0.8;
    # strict (0.6*0.5 + 0.2*0.2) / 0.8; link rate 0.875; false link 0.2;
    # precision 0.9 * 0.6625 / (0.9 * 0.875 + 0.1 * 0.2)
    counts = tool._tally(_outcomes())
    figures = tool.point_figures(counts, REAL, "N2", 0.1)
    assert figures["coverage"] == pytest.approx(0.8)
    assert figures["overall_version"] == pytest.approx(0.6625)
    assert figures["overall_strict"] == pytest.approx(0.34 / 0.8)
    assert figures["link_rate_pos"] == pytest.approx(0.875)
    assert figures["falselink"] == pytest.approx(0.2)
    assert figures["precision_version"] == pytest.approx(0.59625 / 0.8075)


def test_a_class_without_real_share_is_not_standardised() -> None:
    # expects: class C has no real share, so it leaves overall and coverage alone
    outcomes = [*_outcomes(), tool.Outcome("c0", "C", True, True, True)]
    figures = tool.point_figures(tool._tally(outcomes), REAL, "N2", None)
    assert figures["overall_version"] == pytest.approx(0.6625)
    assert figures["coverage"] == pytest.approx(0.8)
    assert "precision_version" not in figures


def test_report_gives_no_interval_under_twenty_entries() -> None:
    # expects: A (n=20) has Wilson and bootstrap intervals around 0.75, B (n=5)
    # and N2 (n=10) have the point value only; paper counts are right
    rows = [tool.StrataRow(EntryId(f"x{i}#k"), "A", {}) for i in range(1)]
    report = tool.evaluate_strata(
        _outcomes(),
        rows,
        tool.RealShares(REAL, {}),
        tool.StrataSettings(pi_neg=0.1, resamples=200, seed=1),
    )
    classes = report["classes"]
    a, b = classes["A"]["version_aware"], classes["B"]["version_aware"]
    assert a["value"] == pytest.approx(0.75)
    assert a["wilson"][0] < 0.75 < a["wilson"][1]
    assert a["bootstrap"][0] <= 0.75 <= a["bootstrap"][1]
    assert classes["A"]["n_papers"] == 20
    assert b["value"] == pytest.approx(0.4)
    assert b["wilson"] is None and b["bootstrap"] is None
    assert classes["B"]["has_interval"] is False
    negative = report["negative"]
    assert negative["falselink"]["value"] == pytest.approx(0.2)
    assert negative["falselink"]["wilson"] is None
    assert "version_aware" not in classes["N2"]
    overall = report["overall"]["overall_version"]
    assert overall["bootstrap"][0] <= 0.6625 <= overall["bootstrap"][1]
    assert report["overall"]["precision_version"]["value"] == pytest.approx(
        0.59625 / 0.8075
    )


def test_bootstrap_is_deterministic_and_clusters_by_paper() -> None:
    # expects: the same seed gives the same draws; one paper holding every entry
    # of a class gives all-or-nothing draws
    real = tool.RealShares(REAL, {})
    settings = tool.StrataSettings(pi_neg=0.1, resamples=50, seed=7)
    one = tool.bootstrap_draws(_outcomes(), real, settings)
    two = tool.bootstrap_draws(_outcomes(), real, settings)
    assert one == two
    clustered = [tool.Outcome("p", "A", True, True, True)] * 3 + [
        tool.Outcome("q", "A", False, False, False)
    ] * 3
    draws, _ = tool.bootstrap_draws(
        clustered, real, tool.StrataSettings(resamples=100, seed=3)
    )
    assert {d["A"]["version"] for d in draws} == {0.0, 0.5, 1.0}


def test_axis_table_flags_differences_beyond_the_tolerance() -> None:
    # expects: set share 0.5 vs real 0.42 is +8 pp and out, 0.5 vs 0.58 -8 pp
    # out, 0.5 vs 0.46 +4 pp within; a value only the real side has counts 0
    rows = [
        tool.StrataRow(EntryId("a#1"), "A", {"form": "titled"}),
        tool.StrataRow(EntryId("a#2"), "A", {"form": "title_less"}),
    ]
    real = {"form": {"titled": (0.42, 0.4, 0.5), "title_less": (0.58, 0.5, 0.6)}}
    table = tool.axis_table(rows, real, 5.0)["form"]
    by_value = {line["value"]: line for line in table}
    assert by_value["titled"]["difference_pp"] == pytest.approx(8.0)
    assert by_value["titled"]["within_tolerance"] is False
    assert by_value["title_less"]["difference_pp"] == pytest.approx(-8.0)
    near = tool.axis_table(rows, {"form": {"titled": (0.46, 0, 1)}}, 5.0)["form"]
    assert {line["value"]: line["within_tolerance"] for line in near} == {
        "titled": True,
        "title_less": False,
    }
    assert tool.axis_table(rows, {"other": {"x": (1.0, 1.0, 1.0)}}, 5.0) == {}


def _work(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def _write_inputs(tmp_path: Path, strata_class_of_neg: str = "N2") -> None:
    ids = [EntryId(f"p{i}#b{i}") for i in range(6)]
    write_bib_entries(
        tmp_path / "entries.jsonl", [BibEntry(i, "raw", (), ()) for i in ids]
    )
    write_labels(
        tmp_path / "labels.jsonl", [GoldLabel(ids[i], _work(i)) for i in range(4)]
    )
    write_version_classes(tmp_path / "classes.jsonl", [])
    write_identity_buckets(tmp_path / "buckets.jsonl", [])
    write_decisions(
        tmp_path / "decisions.jsonl",
        [
            Decision(ids[0], DecisionStatus.OK, _work(0)),
            Decision(ids[1], DecisionStatus.OK, _work(99)),
            Decision(ids[2], DecisionStatus.NO_MATCH),
            Decision(ids[3], DecisionStatus.OK, _work(3)),
            Decision(ids[4], DecisionStatus.OK, _work(50)),
            Decision(ids[5], DecisionStatus.NO_MATCH),
        ],
    )
    strata = [
        {"entry_id": ids[i], "class": "A", "axes": {"form": "titled"}}
        for i in range(4)
    ] + [
        {"entry_id": ids[i], "class": strata_class_of_neg, "axes": {}}
        for i in (4, 5)
    ]
    (tmp_path / "strata.jsonl").write_text(
        "\n".join(json.dumps(s) for s in strata) + "\n", encoding="utf-8"
    )
    shares = {"A": {"share": 0.5, "low": 0.4, "high": 0.6}}
    (tmp_path / "dist.json").write_text(
        json.dumps(
            {
                "rule_target": {"shares": shares},
                "form": {"shares": {"titled": {"share": 0.96, "low": 0, "high": 1}}},
            }
        ),
        encoding="utf-8",
    )


def _argv(tmp_path: Path, out: Path) -> list[str]:
    return [
        "--entries", str(tmp_path / "entries.jsonl"),
        "--decisions", str(tmp_path / "decisions.jsonl"),
        "--labels", str(tmp_path / "labels.jsonl"),
        "--classes", str(tmp_path / "classes.jsonl"),
        "--buckets", str(tmp_path / "buckets.jsonl"),
        "--strata", str(tmp_path / "strata.jsonl"),
        "--distribution", str(tmp_path / "dist.json"),
        "--pi-neg", "0.2", "--resamples", "50", "--out", str(out),
    ]  # fmt: skip


def test_main_scores_files_end_to_end(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: A has 2 of 4 right (entries 0 and 3) and 3 of 4 linked, the
    # negatives are linked 1 of 2, and the JSON and text outputs are written
    _write_inputs(tmp_path)
    out = tmp_path / "out.json"
    assert tool.main(_argv(tmp_path, out)) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["classes"]["A"]["version_aware"]["value"] == pytest.approx(0.5)
    assert report["overall"]["overall_version"]["value"] == pytest.approx(0.5)
    assert report["overall"]["coverage"]["value"] == pytest.approx(0.5)
    assert report["negative"]["falselink"]["value"] == pytest.approx(0.5)
    assert report["overall"]["precision_version"]["value"] == pytest.approx(
        0.8 * 0.5 / (0.8 * 0.75 + 0.2 * 0.5)
    )
    assert report["axes"]["form"][0]["within_tolerance"] is True
    assert "false-link rate=0.500" in capsys.readouterr().out


def test_a_labelled_negative_is_an_invariant_error(tmp_path: Path) -> None:
    # expects: entries 4 and 5 in a positive class lack a gold label, which is
    # not accepted silently
    _write_inputs(tmp_path, strata_class_of_neg="A")
    with pytest.raises(InvariantError):
        tool.main(_argv(tmp_path, tmp_path / "out.json"))


def test_duplicate_classes_raise_duplicate_aware_but_not_version_aware(
    tmp_path: Path,
) -> None:
    # expects: W99 is a duplicate of the gold W1 of entry 1, so the duplicate-
    # aware figure of A is 3/4 while version-aware stays 2/4 and strict 2/4
    _write_inputs(tmp_path)
    write_version_classes(
        tmp_path / "dup.jsonl", [VersionClass(_work(1), (_work(99),))]
    )
    out = tmp_path / "out.json"
    argv = [*_argv(tmp_path, out), "--duplicate-classes", str(tmp_path / "dup.jsonl")]
    assert tool.main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["has_duplicate_classes"] is True
    a = report["classes"]["A"]
    assert a["version_aware"]["value"] == pytest.approx(0.5)
    assert a["duplicate_aware"]["value"] == pytest.approx(0.75)
    assert a["strict"]["value"] == pytest.approx(0.5)
    assert report["overall"]["overall_duplicate"]["value"] == pytest.approx(0.75)


def test_without_duplicate_classes_duplicate_aware_equals_version_aware(
    tmp_path: Path,
) -> None:
    # expects: no duplicate file leaves the two figures equal
    _write_inputs(tmp_path)
    out = tmp_path / "out.json"
    assert tool.main(_argv(tmp_path, out)) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["has_duplicate_classes"] is False
    assert report["classes"]["A"]["duplicate_aware"]["value"] == pytest.approx(0.5)


def test_cell_standardisation_weights_class_and_form_cells() -> None:
    # expects: cells A|titled (real 0.5, 3 of 4 right) and A|less (real 0.3, 0
    # of 1 right) give (0.5*0.75 + 0.3*0) / 0.8 = 0.46875 with coverage 0.8,
    # while the class-only figure is 3 of 5 = 0.6
    outcomes = [
        tool.Outcome(f"p{i}", "A", i < 3, i < 3, True, None, "A|titled")
        for i in range(4)
    ] + [tool.Outcome("q", "A", False, False, True, None, "A|less")]
    cell_real = {"A|titled": 0.5, "A|less": 0.3, "B|titled": 0.2}
    report = tool.evaluate_strata(
        outcomes,
        [],
        tool.RealShares({"A": 0.8, "B": 0.2}, {}, cell_real),
        tool.StrataSettings(resamples=20, seed=1),
    )
    overall = report["overall"]
    assert overall["cell_overall_version"]["value"] == pytest.approx(0.46875)
    assert overall["cell_coverage"]["value"] == pytest.approx(0.8)
    assert overall["overall_version"]["value"] == pytest.approx(0.6)
    assert report["cells"]["A|less"]["n"] == 1


def test_joint_shares_are_read_from_the_classify_entries(tmp_path: Path) -> None:
    # expects: the share of a cell is its weight over the total weight
    lines = [
        {"weight": 1.0, "rule_target": "A", "form": "titled"},
        {"weight": 1.0, "rule_target": "A", "form": "titled"},
        {"weight": 2.0, "rule_target": "B", "form": "less"},
    ]
    path = tmp_path / "entries.jsonl"
    path.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    shares = tool.read_joint_shares(path, "rule_target", "form")
    assert shares == {"A|titled": 0.5, "B|less": 0.5}


def test_same_title_lenient_accepts_a_link_to_a_record_with_the_gold_title(
    tmp_path: Path,
) -> None:
    # expects: entry 1 links W99, whose title is the gold W1 title up to case
    # and punctuation, so lenient is 3/4 while duplicate-aware and strict stay
    # 2/4; entry 3's right link and entry 0's stay right; W50 of a negative is
    # not scored
    _write_inputs(tmp_path)
    works = [
        {"work_id": "W1", "title": "Deep Learning: A Survey"},
        {"work_id": "W99", "title": "deep learning - a survey"},
        {"work_id": "W0", "title": "Something Else Entirely"},
        {"work_id": "W2", "title": "Gold of an unlinked entry"},
    ]
    (tmp_path / "works.jsonl").write_text(
        "\n".join(json.dumps(w) for w in works) + "\n", encoding="utf-8"
    )
    out = tmp_path / "out.json"
    argv = [*_argv(tmp_path, out), "--works", str(tmp_path / "works.jsonl")]
    assert tool.main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    a = report["classes"]["A"]
    assert a["lenient_title"]["value"] == pytest.approx(0.75)
    assert a["duplicate_aware"]["value"] == pytest.approx(0.5)
    assert a["strict"]["value"] == pytest.approx(0.5)
    assert report["overall"]["overall_lenient"]["value"] == pytest.approx(0.75)


def test_same_title_lenient_rejects_different_titles_and_missing_records() -> None:
    from citematch.evaluation.lenient import is_same_title

    assert is_same_title("Attention Is All You Need", "attention is all you need.")
    assert not is_same_title("Attention Is All You Need", "Deep Residual Learning")
    assert not is_same_title("Attention Is All You Need", "")


def test_percentile_interval_picks_both_ends_symmetrically() -> None:
    # expects: for the draws 0..999 the 2.5 and 97.5 per cent quantiles lie the
    # same distance from the smallest and the largest draw
    low, high = tool._percentile_interval([float(x) for x in range(1000)])
    assert low == pytest.approx(24.975)
    assert high == pytest.approx(974.025)
    assert low - 0 == pytest.approx(999 - high)
    assert tool._percentile_interval([0.3]) == (0.3, 0.3)
    assert tool._percentile_interval([]) is None


def test_a_class_empty_in_a_draw_keeps_its_full_sample_rate() -> None:
    # expects: class B sits in one paper and is wrong; a draw without that
    # paper keeps B at its full-sample rate 0, so every draw gives 0.5 instead
    # of jumping to 1.0, and such draws are counted
    outcomes = [tool.Outcome(f"a{i}", "A", True, True, True) for i in range(9)]
    outcomes.append(tool.Outcome("b", "B", False, False, True))
    real = {"A": 0.5, "B": 0.5}
    shares = tool.RealShares(real, {})
    settings = tool.StrataSettings(resamples=200, seed=5)
    _, overall = tool.bootstrap_draws(outcomes, shares, settings)
    assert {d["overall_version"] for d in overall} == {0.5}
    assert any((d["empty_cells"] or 0) > 0 for d in overall)
    report = tool.evaluate_strata(outcomes, [], shares, settings)
    assert report["draws_with_empty_cell"] > 0


def _era_outcomes() -> list[object]:
    """Ten entries per era bin, right in 10, 5 and 0 cases of the bins."""
    out: list[object] = []
    for era, right in (("2000-2014", 10), ("2015-2022", 5), ("2023+", 0)):
        out.extend(
            tool.Outcome(
                f"{era}-{i}", "A", i < right, i < right, True, None, "A|t", None, era
            )
            for i in range(10)
        )
    return out


def test_era_headline_weights_the_bins_with_their_real_shares() -> None:
    # expects: bins with accuracy 1.0, 0.5 and 0.0 and real shares 0.2, 0.5 and
    # 0.3 give 0.2 + 0.25 = 0.45, while the unweighted cell figure is 0.5
    era_real = {
        "2000-2014": (0.2, {"A|t": 1.0}),
        "2015-2022": (0.5, {"A|t": 1.0}),
        "2023+": (0.3, {"A|t": 1.0}),
    }
    report = tool.evaluate_strata(
        _era_outcomes(),
        [],
        tool.RealShares({"A": 1.0}, {}, {"A|t": 1.0}, era_real),
        tool.StrataSettings(resamples=50, seed=1),
    )
    overall = report["overall"]
    assert overall["era_overall_version"]["value"] == pytest.approx(0.45)
    assert overall["cell_overall_version"]["value"] == pytest.approx(0.5)
    low, high = overall["era_overall_version"]["bootstrap"]
    assert low <= 0.45 <= high
    bins = report["era_bins"]
    assert list(bins) == ["2000-2014", "2015-2022", "2023+"]
    assert bins["2015-2022"]["n"] == 10
    assert bins["2015-2022"]["cell_overall_version"] == pytest.approx(0.5)
    assert bins["2023+"]["real_share"] == pytest.approx(0.3)


def test_era_headline_fails_when_a_bin_has_no_entries() -> None:
    # expects: a set without entries of the recent bin cannot be standardised
    outcomes = [o for o in _era_outcomes() if o.era_bin != "2023+"]
    era_real = {
        "2000-2014": (0.2, {"A|t": 1.0}),
        "2015-2022": (0.5, {"A|t": 1.0}),
        "2023+": (0.3, {"A|t": 1.0}),
    }
    with pytest.raises(InvariantError, match="2023"):
        tool.evaluate_strata(
            outcomes,
            [],
            tool.RealShares({"A": 1.0}, {}, {"A|t": 1.0}, era_real),
            tool.StrataSettings(resamples=10, seed=1),
        )


def test_era_headline_end_to_end_from_entry_years(tmp_path: Path) -> None:
    # expects: entries 0 (2005, right), 1 and 2 (2016, wrong) and 3 (2024,
    # right) with real bin weights 1, 2 and 1 give 0.25 + 0 + 0.25 = 0.5; the
    # era headline without joint entries and a year outside every bin fail
    _write_inputs(tmp_path)
    years = [2005, 2016, 2016, 2024]
    (tmp_path / "years.jsonl").write_text(
        "".join(
            json.dumps({"entry_id": f"p{i}#b{i}", "year": y}) + "\n"
            for i, y in enumerate(years)
        ),
        encoding="utf-8",
    )
    joint = [
        {"weight": w, "rule_target": "A", "form": "titled", "year": y}
        for w, y in ((1.0, 2005), (2.0, 2016), (1.0, 2024))
    ]
    (tmp_path / "joint.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in joint), encoding="utf-8"
    )
    out = tmp_path / "out.json"
    argv = [*_argv(tmp_path, out), "--entry-years", str(tmp_path / "years.jsonl")]
    with pytest.raises(InvariantError, match="joint-entries"):
        tool.main(argv)
    argv += ["--joint-entries", str(tmp_path / "joint.jsonl")]
    assert tool.main(argv) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["overall"]["era_overall_version"]["value"] == pytest.approx(0.5)
    assert report["era_bins"]["2015-2022"]["real_share"] == pytest.approx(0.5)
    joint.append({"weight": 1.0, "rule_target": "A", "form": "titled", "year": 1995})
    (tmp_path / "joint.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in joint), encoding="utf-8"
    )
    with pytest.raises(RecordFormatError):
        tool.main(argv)


def test_strata_refuses_marked_buckets_without_version_groups(tmp_path: Path) -> None:
    # expects: buckets with a sidecar need their groups; with them the report
    # holds the SHA-256 of the groups
    _write_inputs(tmp_path)
    groups = tmp_path / "groups.jsonl"
    write_identity_buckets(groups, [])
    write_bucket_meta(tmp_path / "buckets.jsonl", groups)
    out = tmp_path / "out.json"
    with pytest.raises(InvariantError, match="version groups"):
        tool.main(_argv(tmp_path, out))
    assert tool.main([*_argv(tmp_path, out), "--version-groups", str(groups)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert len(report["version_groups_sha256"]) == 64
