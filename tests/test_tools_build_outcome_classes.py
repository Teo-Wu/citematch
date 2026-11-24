"""Tests of the by-hand tool ``tools/provenance/BuildOutcomeClasses.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from builders import entry_id, extraction
from citematch.core.contracts import (
    BucketId,
    Decision,
    DecisionStatus,
    GoldLabel,
    IdentityBucket,
    InvariantError,
    KeyScheme,
    WorkKey,
)
from citematch.evaluation.scoring import Judge
from citematch.storage.jsonl import (
    write_identity_buckets,
    write_labels,
    write_version_classes,
)
from golden import load_script

tool = load_script("tools", "provenance/BuildOutcomeClasses")


@pytest.fixture(autouse=True)
def _no_manual_judgements(monkeypatch: pytest.MonkeyPatch) -> None:
    # The table by hand names real dev207 entries, which these toy gold sets lack.
    monkeypatch.setattr(tool, "MANUAL", {})


def _work(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def _classify(
    decisions: list[Decision], no_title: set[int]
) -> dict[str, dict[str, object]]:
    judge = Judge([GoldLabel(entry_id(n), _work(n)) for n in range(2)], [], [])
    records = tool.classify(
        judge,
        {d.entry_id: d for d in decisions},
        [],
        {entry_id(n): extraction(n) for n in range(2)},
        {entry_id(n): "author_year" for n in no_title},
        set(),
    )
    return {str(r["entry_id"]): r for r in records}


def test_no_title_entry_linked_correctly_is_correct_and_flagged() -> None:
    # expects: category correct and the flag no_title for a title-less reference
    # that the bibliographic lookup links; the other entry has no flag
    rows = _classify(
        [
            Decision(entry_id(0), DecisionStatus.OK, _work(0)),
            Decision(entry_id(1), DecisionStatus.OK, _work(1)),
        ],
        no_title={0},
    )
    assert rows[entry_id(0)]["category"] == "correct"
    assert rows[entry_id(0)]["no_title"] is True
    assert "without one" in str(rows[entry_id(0)]["reason"])
    assert rows[entry_id(1)]["category"] == "correct"
    assert rows[entry_id(1)]["no_title"] is False


def test_no_title_entry_that_is_not_linked_stays_no_title() -> None:
    # expects: category no_title, flagged, when the entry is not linked or wrong
    rows = _classify(
        [
            Decision(entry_id(0), DecisionStatus.NO_MATCH),
            Decision(entry_id(1), DecisionStatus.OK, _work(1)),
        ],
        no_title={0},
    )
    assert rows[entry_id(0)]["category"] == "no_title"
    assert rows[entry_id(0)]["no_title"] is True


def test_titled_entry_without_category_stops_the_tool() -> None:
    # expects: a wrong titled entry that no rule covers raises InvariantError
    with pytest.raises(InvariantError, match="fits no category"):
        _classify(
            [
                Decision(entry_id(0), DecisionStatus.OK, _work(5)),
                Decision(entry_id(1), DecisionStatus.OK, _work(1)),
            ],
            no_title=set(),
        )


def _main_argv(tmp_path: Path, extra: list[str]) -> list[str]:
    """Write a gold set whose entry 0 is decided as W10, a bucket away from W0."""
    write_labels(tmp_path / "labels.jsonl", [GoldLabel(entry_id(0), _work(0))])
    write_version_classes(tmp_path / "classes.jsonl", [])
    write_identity_buckets(
        tmp_path / "buckets.jsonl",
        [
            IdentityBucket(BucketId("A"), (_work(0),)),
            IdentityBucket(BucketId("B"), (_work(10),)),
        ],
    )
    write_identity_buckets(
        tmp_path / "groups.jsonl",
        [IdentityBucket(BucketId("G"), (_work(0), _work(10)))],
    )
    (tmp_path / "no-title.jsonl").write_text("")
    return [
        "--run", f"x={tmp_path}",
        "--labels", str(tmp_path / "labels.jsonl"),
        "--classes", str(tmp_path / "classes.jsonl"),
        "--buckets", str(tmp_path / "buckets.jsonl"),
        "--no-title", str(tmp_path / "no-title.jsonl"),
        "--out", str(tmp_path / "out.json"),
        *extra,
    ]  # fmt: skip


def _patch_run(monkeypatch: pytest.MonkeyPatch) -> None:
    run = tool.RunFiles(
        {entry_id(0): Decision(entry_id(0), DecisionStatus.OK, _work(10))},
        [],
        {entry_id(0): extraction(0)},
    )
    monkeypatch.setattr(tool, "read_run", lambda roots, retrieval: run)


def test_version_groups_are_off_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # expects: without the argument the link to W10 fits no category
    _patch_run(monkeypatch)
    with pytest.raises(InvariantError, match="fits no category"):
        tool.main(_main_argv(tmp_path, []))


def test_version_groups_make_a_linked_pair_correct(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # expects: with the groups, W10 shares the version group of W0, so correct
    _patch_run(monkeypatch)
    groups = ["--version-groups", str(tmp_path / "groups.jsonl")]
    argv = _main_argv(tmp_path, groups)
    assert tool.main(argv) == 0
    counts = json.loads((tmp_path / "out.json").read_text())["counts"]
    assert counts["x"]["correct"] == 1
