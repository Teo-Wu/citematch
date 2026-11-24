"""Contract tests of the by-hand step analysis ``tools/evaluation/StepAnalysis.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

from pathlib import Path

import pytest
from builders import bib, entry_id
from citematch.core.contracts import (
    Decision,
    DecisionStatus,
    GoldLabel,
    InvariantError,
    KeyScheme,
    StepAssignment,
    StepTiming,
    WorkKey,
)
from citematch.storage.jsonl import (
    write_bib_entries,
    write_decisions,
    write_identity_buckets,
    write_labels,
    write_step_record,
    write_version_classes,
)
from golden import load_script

SPLIT = "dev"


tool = load_script("tools", "evaluation/StepAnalysis")


def oa(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def hit(n: int) -> Decision:
    return Decision(entry_id(n), DecisionStatus.OK, oa(n))


def miss(n: int) -> Decision:
    return Decision(entry_id(n), DecisionStatus.OK, oa(n + 50))


def none(n: int) -> Decision:
    return Decision(entry_id(n), DecisionStatus.NO_MATCH, None)


def _put(
    root: Path,
    tag: str,
    decisions: list[Decision],
    timings: list[StepTiming],
    decided_by: dict[int, str | None],
    split: str = SPLIT,
) -> None:
    chunk = root / tag / "2020" / split
    chunk.mkdir(parents=True)
    write_decisions(chunk / "decisions.jsonl", decisions)
    assignments = [StepAssignment(entry_id(n), s) for n, s in decided_by.items()]
    write_step_record(chunk / "steps.jsonl", timings, assignments)


def _timing(step: str, seconds: float, entries_in: int, ok: int) -> StepTiming:
    return StepTiming(step, seconds, entries_in, ok, entries_in - ok, 0)


def _record(
    tmp_path: Path, chain_b_entries_in: int = 3, unlabelled: bool = False
) -> list[str]:
    """Write a chain of steps a and b over 5 entries and return the arguments.

    With ``unlabelled`` a sixth entry without a gold label is added to the
    chunk; every run links it and step a decides it in the chain.
    """
    root = tmp_path / "pipeline"
    chunk = root / "prep" / "2020" / SPLIT
    chunk.mkdir(parents=True)
    extra = [5] if unlabelled else []
    n = 5 + len(extra)
    write_bib_entries(chunk / "entries.jsonl", [bib(i) for i in range(n)])
    # Step a alone: entry 0 right, 1 wrong, the rest not_linked.
    _put(
        root,
        "a",
        [hit(0), miss(1), none(2), none(3), none(4)] + [hit(i) for i in extra],
        [_timing("a", 1.0, n, 2 + len(extra))],
        {},
    )
    # Step b alone: entries 0 and 2 right, 1 and 3 wrong, 4 not_linked.
    _put(
        root,
        "b",
        [hit(0), miss(1), hit(2), miss(3), none(4)] + [hit(i) for i in extra],
        [_timing("b", 4.0, n, 4 + len(extra))],
        {},
    )
    # The chain: a decides 0 and 1, b sees 2, 3 and 4 and decides 2 and 3.
    _put(
        root,
        "chain",
        [hit(0), miss(1), hit(2), miss(3), none(4)] + [hit(i) for i in extra],
        [
            _timing("a", 1.0, n, 2 + len(extra)),
            _timing("b", 2.0, chain_b_entries_in, 2),
        ],
        {0: "a", 1: "a", 2: "b", 3: "b", 4: None} | {i: "a" for i in extra},
    )
    write_labels(
        tmp_path / "labels.jsonl", [GoldLabel(entry_id(n), oa(n)) for n in range(5)]
    )
    write_version_classes(tmp_path / "classes.jsonl", [])
    write_identity_buckets(tmp_path / "buckets.jsonl", [])
    return [
        "--pipeline", str(root), "--chain", "chain", "--steps", "a", "b",
        "--split", SPLIT, "--labels", str(tmp_path / "labels.jsonl"),
        "--classes", str(tmp_path / "classes.jsonl"),
        "--buckets", str(tmp_path / "buckets.jsonl"),
        "--out", str(tmp_path / "out"),
    ]  # fmt: skip


def test_table_of_a_two_step_chain_matches_the_hand_count(tmp_path: Path) -> None:
    # expects: step a alone 2 resolved, 1 correct, 1 wrong, 3 not_linked, 0.2 s per
    # entry; in the chain it decides 2, 1 correct, 1 wrong, ran on 5, 3 left; step b
    # alone 4 resolved, 2 correct; in the chain it decides 2, 1 correct, 1 wrong, ran on
    # 3, 2.0 s, 1 left; the chain row has 4 resolved, 2 correct, 2 wrong, 1 not_linked
    assert tool.main(_record(tmp_path)) == 0
    lines = (tmp_path / "out" / "step-analysis.csv").read_text().splitlines()
    header = lines[0].split(",")
    rows = [dict(zip(header, line.split(","), strict=True)) for line in lines[1:]]
    assert [r["step"] for r in rows] == ["a", "b", "chain"]
    a, b, chain = rows
    assert [
        a[k]
        for k in ("alone_resolved", "alone_correct", "alone_wrong", "alone_not_linked")
    ] == ["2", "1", "1", "3"]
    assert a["alone_ms_per_entry"] == "200.00"
    assert [
        a[k]
        for k in (
            "chain_decided",
            "chain_correct",
            "chain_wrong",
            "chain_entries_in",
            "chain_left",
        )
    ] == ["2", "1", "1", "5", "3"]
    assert [b[k] for k in ("alone_resolved", "alone_correct")] == ["4", "2"]
    assert [
        b[k]
        for k in (
            "chain_decided",
            "chain_correct",
            "chain_wrong",
            "chain_entries_in",
            "chain_left",
        )
    ] == ["2", "1", "1", "3", "1"]
    assert b["chain_seconds"] == "2.00"
    assert [
        chain[k]
        for k in (
            "alone_resolved",
            "alone_correct",
            "alone_wrong",
            "alone_not_linked",
            "chain_left",
        )
    ] == ["4", "2", "2", "1", "1"]
    assert (tmp_path / "out" / "step-analysis.md").read_text().startswith("| step |")


def test_a_step_that_ran_on_the_wrong_entries_fails(tmp_path: Path) -> None:
    # expects: step b with entries_in 4 where 3 entries were left raises InvariantError
    with pytest.raises(InvariantError, match="were left"):
        tool.main(_record(tmp_path, chain_b_entries_in=4))


def test_negatives_split_counts_the_false_links_per_step(tmp_path: Path) -> None:
    # expects: on 3 negatives step a alone links 2, step b alone links 3; in the chain a
    # decides 2 links and b decides 1, the chain row has 3 links
    args = _record(tmp_path)
    root = tmp_path / "pipeline"
    chunk = root / "prep" / "2020" / "neg"
    chunk.mkdir(parents=True)
    write_bib_entries(chunk / "entries.jsonl", [bib(n) for n in range(5, 8)])
    _put(root, "a", [hit(5), hit(6), none(7)], [_timing("a", 1.0, 3, 2)], {}, "neg")
    _put(root, "b", [hit(5), hit(6), hit(7)], [_timing("b", 1.0, 3, 3)], {}, "neg")
    _put(root, "chain", [hit(5), hit(6), hit(7)],
         [_timing("a", 1.0, 3, 2), _timing("b", 1.0, 1, 1)],
         {5: "a", 6: "a", 7: "b"}, "neg")  # fmt: skip
    assert tool.main([*args, "--negatives-split", "neg"]) == 0
    lines = (tmp_path / "out" / "step-analysis.csv").read_text().splitlines()
    header = lines[0].split(",")
    rows = [dict(zip(header, line.split(","), strict=True)) for line in lines[1:]]
    keys = ("neg_entries", "neg_alone_links", "neg_chain_links")
    assert [[r[k] for k in keys] for r in rows] == [
        ["3", "2", "2"],
        ["3", "3", "1"],
        ["3", "3", "3"],
    ]


def test_entries_without_a_gold_label_are_skipped(tmp_path: Path) -> None:
    # expects: a sixth, unlabelled entry linked by every run is skipped: the
    # counts equal those of the five labelled entries, step a ran on 5
    # labelled entries in the chain, its time per entry divides by the 6
    # entries of the chunk, and the skip is noted below the table
    assert tool.main(_record(tmp_path, unlabelled=True)) == 0
    lines = (tmp_path / "out" / "step-analysis.csv").read_text().splitlines()
    header = lines[0].split(",")
    rows = [dict(zip(header, line.split(","), strict=True)) for line in lines[1:]]
    a, b, chain = rows
    alone = ("alone_resolved", "alone_correct", "alone_wrong", "alone_not_linked")
    added = (
        "chain_decided", "chain_correct", "chain_wrong", "chain_entries_in",
        "chain_left",
    )  # fmt: skip
    assert [a[k] for k in alone] == ["2", "1", "1", "3"]
    assert a["alone_ms_per_entry"] == "166.67"
    assert [a[k] for k in added] == ["2", "1", "1", "5", "3"]
    assert [b[k] for k in added] == ["2", "1", "1", "3", "1"]
    assert [chain[k] for k in (*alone, "chain_left")] == ["4", "2", "2", "1", "1"]
    note = (tmp_path / "out" / "step-analysis.md").read_text()
    assert "entries without a gold label, skipped: 1" in note
