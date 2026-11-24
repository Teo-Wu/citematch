"""Tests of the by-hand tool ``tools/plots/JudgingModes.py``.

The counts are checked against the committed records: the version-aware
totals against ``paired.txt`` and ``metrics-*.json``, the strict totals against
the strict accuracy of ``metrics-*.json``. The scoring tests need the F5b gold
files, which git ignores and the F5b run regenerates, and skip without them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from golden import load_script

ROOT = Path(__file__).parents[1]
F5B = ROOT / "runs/2026-11-08-f5b-silver"
GOLD = Path(os.environ.get("F5B_GOLD", F5B / "chain-test/gold"))
F5C_PIPELINE = ROOT / "runs/2026-11-08-f5c-silver/chain-test/pipeline"
ABLATION = ROOT / "runs/2026-11-08-silver-ablations-final"
EXTRACTORS = ROOT / "runs/2026-11-08-silver-extractors-full"
SYNTHETIC = ROOT / "runs/2026-11-15-synthetic-run"

tool = load_script("tools", "plots/JudgingModes")

needs_gold = pytest.mark.skipif(
    not (GOLD / "labels.jsonl").exists(), reason="F5b gold files not regenerated"
)


def scoring_files(record: Path) -> object:
    return tool.ScoringFiles(
        GOLD / "labels.jsonl",
        GOLD / "version_classes.jsonl",
        F5B / "silver/strata.jsonl",
        record / "evaluation/buckets.jsonl",
        record / "evaluation/version-groups.jsonl",
    )


def test_mode_counts_add_and_give_percent() -> None:
    # expects: sums of n, version-aware and strict; shares in percent, 2 digits
    total = tool.ModeCounts(4, 3, 2) + tool.ModeCounts(4, 1, 1)
    assert total == tool.ModeCounts(8, 4, 3)
    assert total.as_json()["version_aware_pct"] == 50.0
    assert total.as_json()["strict_pct"] == 37.5


@needs_gold
def test_step_modes_equal_the_ablation_record() -> None:
    # expects: version-aware per variant is the count of paired.txt; strict is
    # never above it; the full chain has 19,349 strict (68.05 %)
    report = tool.steps_report(ABLATION, F5C_PIPELINE, scoring_files(ABLATION))
    paired = (ABLATION / "evaluation/paired.txt").read_text()
    for variant, block in report["variants"].items():
        line = next(x for x in paired.splitlines() if x.startswith(f"{variant}:"))
        assert block["all"]["version_aware"] == int(line.split()[1].split("/")[0])
        assert block["all"]["strict"] <= block["all"]["version_aware"]
        assert block["all"]["n"] == 28432
    chain = report["variants"]["production"]["all"]
    assert (chain["strict"], chain["strict_pct"]) == (19349, 68.05)


@needs_gold
def test_extractor_modes_equal_the_extractor_record() -> None:
    # expects: per extractor the version-aware and strict accuracy of
    # metrics-<extractor>.json, and the types add up to the total
    bars = [
        ("gemma", F5C_PIPELINE),
        ("llama", EXTRACTORS / "llama/pipeline"),
        ("grobid", EXTRACTORS / "grobid/pipeline"),
    ]
    report = tool.extractors_report(bars, scoring_files(EXTRACTORS))
    for name, _ in bars:
        metrics = json.loads(
            (EXTRACTORS / f"evaluation/metrics-{name}.json").read_text()
        )
        block = report["variants"][name]
        assert block["all"]["version_aware"] / 28432 == pytest.approx(
            metrics["accuracy_version_aware"]["value"]
        )
        assert block["all"]["strict"] / 28432 == pytest.approx(
            metrics["accuracy_strict"]["value"]
        )
        for key in ("n", "version_aware", "strict"):
            assert sum(t[key] for t in block["types"].values()) == block["all"][key]


def test_synthetic_modes_equal_the_score_file() -> None:
    # expects: present references, 1,006 per extractor; Gemma 787 correct
    report = tool.synthetic_report(SYNTHETIC)
    for block in report["variants"].values():
        assert block["all"]["n"] == 1006
    assert report["variants"]["gemma"]["all"]["version_aware"] == 787


def test_committed_reports_match_the_tool_output() -> None:
    # expects: the written files hold the same blocks as a fresh synthetic
    # report and the 19,349 of the silver chain
    written = json.loads((SYNTHETIC / "evaluation/judging-modes.json").read_text())
    assert written == json.loads(json.dumps(tool.synthetic_report(SYNTHETIC)))
    steps = json.loads((ABLATION / "evaluation/judging-modes.json").read_text())
    assert steps["variants"]["production"]["all"]["strict"] == 19349
    assert (
        (ABLATION / "evaluation/judging-modes.txt")
        .read_text()
        .startswith("Correct links")
    )


def test_parse_bars_rejects_a_value_without_label() -> None:
    with pytest.raises(ValueError, match="LABEL=DIR"):
        tool.parse_bars(["dir"])


def outcome(status: str, version: bool = False, strict: bool = False) -> object:
    return tool.EntryOutcome("journal", tool.DecisionStatus(status), version, strict)


def test_groups_split_by_role() -> None:
    # expects: M holds every entry with role M (also M+pool); pool-only the
    # rest of the pool; all holds every entry
    assert tool.groups_of(frozenset({"M"})) == ("all", "M")
    assert tool.groups_of(frozenset({"M", "pool"})) == ("all", "M")
    assert tool.groups_of(frozenset({"pool"})) == ("all", "pool-only")


def test_tally_counts_outcomes_per_group_and_era() -> None:
    # expects: correct, wrong (linked but rejected), unlinked and error counts;
    # the era split at 2015; an entry without role raises
    outcomes = {
        "a": outcome("ok", True, True),
        "b": outcome("ok", True, False),
        "c": outcome("ok"),
        "d": outcome("no_match"),
        "e": outcome("error"),
    }
    meta = {
        "a": (frozenset({"M"}), 2014),
        "b": (frozenset({"M", "pool"}), 2015),
        "c": (frozenset({"pool"}), 2020),
        "d": (frozenset({"pool"}), 2001),
        "e": (frozenset({"M"}), 2016),
    }
    groups = tool.tally_groups(outcomes, meta)
    assert groups["all"]["all"] == tool.Tally(5, 2, 1, 1, 2, 1, 1)
    assert groups["M"]["all"].n == 3
    assert groups["pool-only"]["all"] == tool.Tally(2, 0, 1, 0, 1, 1, 0)
    assert groups["M"]["era:2000-2014"].n == 1
    assert groups["M"]["era:2015-2024"].n == 2
    assert groups["M"]["all"].as_json()["correct_pct"] == 66.67
    with pytest.raises(tool.InvariantError):
        tool.tally_groups(outcomes, {})


def test_all_group_check_rejects_a_different_count() -> None:
    # expects: the all group must equal the committed block, else an error
    cells = {"all": tool.Tally(4, 3, 1, 2, 2, 0, 0)}
    cells["type:journal"] = cells["all"]
    block = {
        "all": {"n": 4, "version_aware": 3, "strict": 2},
        "types": {"journal": {"n": 4, "version_aware": 3, "strict": 2}},
    }
    tool.check_all_group("x", cells, block)
    block["all"]["version_aware"] = 4
    with pytest.raises(tool.InvariantError):
        tool.check_all_group("x", cells, block)


def test_year_share_is_taken_from_the_frame(tmp_path: Path) -> None:
    # expects: only role M and the years 2000-2024 count; share from 2015 on
    path = tmp_path / "weights.tsv"
    path.write_text(
        "role\tyear\tframe_eligible\tnote\n"
        "M\t1998\t900\t\nM\t2010\t60\t\nM\t2020\t40\t\npool\t2020\t999\t\n"
    )
    assert tool.year_shares(path) == {"frame_from_2015_pct": 40.0}


@needs_gold
def test_role_split_reproduces_the_committed_totals() -> None:
    # expects: the all group equals the committed totals (Gemma chain 19,462
    # correct, 1,770 wrong, 7,200 unlinked) and M + pool-only add up to it
    meta = tool.read_roles(F5B / "silver/silver_meta.jsonl")
    outcomes = tool.entry_outcomes(F5C_PIPELINE, None, scoring_files(ABLATION))
    groups = tool.tally_groups(outcomes, meta)
    assert groups["all"]["all"].correct == 19462
    assert groups["all"]["all"].wrong == 1770
    assert groups["all"]["all"].unlinked == 7200
    assert groups["M"]["all"].n + groups["pool-only"]["all"].n == 28432
    assert groups["M"]["all"].correct + groups["pool-only"]["all"].correct == 19462
