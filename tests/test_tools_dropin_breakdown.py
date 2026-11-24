"""Contract tests of the by-hand tool ``tools/evaluation/DropinBreakdown.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

import json
from pathlib import Path

import pytest
from citematch.core.contracts import InvariantError
from golden import ROOT, load_script

tool = load_script("tools", "evaluation/DropinBreakdown")

RECORD = ROOT / "runs" / "2026-11-18-dropin" / "evaluation"


def _steps(tmp_path: Path, rows: list[dict[str, object]]) -> Path:
    path = tmp_path / "steps.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_read_decided_by_reads_entry_rows_only(tmp_path: Path) -> None:
    # expects: step rows are skipped and a null decided_by maps to "undecided"
    path = _steps(
        tmp_path,
        [
            {"kind": "step", "step": "exact_title"},
            {"kind": "entry", "entry_id": "a", "decided_by": "resolve_ids"},
            {"kind": "entry", "entry_id": "b", "decided_by": None},
        ],
    )
    assert tool.read_decided_by([path]) == {"a": "resolve_ids", "b": "undecided"}


def test_read_decided_by_rejects_unknown_step(tmp_path: Path) -> None:
    # expects: a step name outside the chain is an InvariantError
    path = _steps(tmp_path, [{"kind": "entry", "entry_id": "a", "decided_by": "x"}])
    with pytest.raises(InvariantError):
        tool.read_decided_by([path])


def test_split_by_step_counts_and_totals() -> None:
    # expects: outcomes are counted per step and the total row sums them
    outcomes = {"a": "correct", "b": "wrong", "c": "correct", "d": "unlinked"}
    decided = {"a": "resolve_ids", "b": "resolve_ids", "c": "biblio", "d": "undecided"}
    table = tool.split_by_step(outcomes, decided)
    assert table["resolve_ids"] == {"correct": 1, "wrong": 1, "unlinked": 0}
    assert table["undecided"]["unlinked"] == 1
    assert table["total"] == {"correct": 2, "wrong": 1, "unlinked": 1}


def test_split_by_step_rejects_linked_undecided_entry() -> None:
    # expects: an entry no step decided must be unlinked, else InvariantError
    with pytest.raises(InvariantError):
        tool.split_by_step({"a": "correct"}, {"a": "undecided"})


def test_report_pairs_runs_and_restricts_to_not_resolve_ids() -> None:
    # expects: the cross-table has all four cells and the restricted table
    # leaves out the entries ResolveIds decided
    dropin = {"a": "correct", "b": "correct", "c": "wrong", "d": "unlinked"}
    masked = {"a": "correct", "b": "unlinked", "c": "correct", "d": "unlinked"}
    by = {"a": "exact_title", "b": "resolve_ids", "c": "resolve_ids", "d": "undecided"}
    masked_by = {"a": "exact_title", "b": "undecided", "c": "biblio", "d": "undecided"}
    report = tool.build_report(dropin, masked, by, masked_by)
    assert report["paired_all"] == {
        "both_correct": 1,
        "only_dropin": 1,
        "only_masked": 1,
        "neither": 1,
    }
    rest = report["not_resolve_ids"]
    assert rest["n"] == 2
    assert rest["paired"] == {
        "both_correct": 1,
        "only_dropin": 0,
        "only_masked": 0,
        "neither": 1,
    }
    assert rest["dropin_outcome_by_masked_outcome"]["unlinked"]["unlinked"] == 1


def test_report_rejects_different_entry_sets() -> None:
    # expects: runs over different entries are an InvariantError
    with pytest.raises(InvariantError):
        tool.build_report({"a": "correct"}, {"b": "correct"}, {}, {})


@pytest.mark.parametrize(
    ("name", "expected"),
    [("dev207", (200, 3, 4)), ("test89", (89, 0, 0))],
)
def test_recorded_breakdown_has_the_record_totals(
    name: str, expected: tuple[int, int, int]
) -> None:
    # expects: the committed breakdown of the drop-in record totals the figures
    # of its metrics file
    report = json.loads((RECORD / name / "breakdown.json").read_text("utf-8"))
    total = report["dropin_by_step"]["total"]
    assert (total["correct"], total["wrong"], total["unlinked"]) == expected
