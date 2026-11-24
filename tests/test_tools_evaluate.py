"""Contract tests of the by-hand scoring tool ``tools/evaluation/Evaluate.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

import hashlib
import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from builders import bib, entry_id
from citematch.core.contracts import (
    BibEntry,
    BucketId,
    Decision,
    DecisionStatus,
    EntryId,
    ErrorInfo,
    ErrorKind,
    GoldLabel,
    IdentityBucket,
    InvariantError,
    KeyScheme,
    VersionClass,
    WorkKey,
)
from citematch.evaluation.scoring import EvalRow, Judge, score, write_bucket_meta
from citematch.storage.jsonl import (
    write_bib_entries,
    write_decisions,
    write_identity_buckets,
    write_labels,
    write_version_classes,
)
from golden import load_script

tool = load_script("tools", "evaluation/Evaluate")


def oa(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def doi(n: int) -> WorkKey:
    return WorkKey(KeyScheme.DOI, f"10.1/{n}")


def ok(n: int, key: WorkKey) -> Decision:
    return Decision(entry_id(n), DecisionStatus.OK, key)


def failed(n: int, status: DecisionStatus) -> Decision:
    info = ErrorInfo(ErrorKind.PERMANENT, "X", "boom")
    error = info if status is DecisionStatus.ERROR else None
    return Decision(entry_id(n), status, None, error=error)


def bucket(name: str, *keys: WorkKey) -> IdentityBucket:
    return IdentityBucket(BucketId(name), tuple(keys))


def _score(
    entries: Sequence[BibEntry],
    results: Sequence[Decision],
    labels: Sequence[GoldLabel],
    classes: Sequence[VersionClass],
    buckets: Sequence[IdentityBucket],
) -> Sequence[EvalRow]:
    return score(entries, results, Judge(labels, classes, buckets))


def flags(rows: Sequence[Any]) -> dict[EntryId, tuple[bool, bool]]:
    return {r.entry_id: (r.is_version_correct, r.is_strict_correct) for r in rows}


def test_score_and_summarise_match_a_hand_computed_example() -> None:
    # expects: 6 entries give 3 version-aware and 2 strict hits, and row statuses are OK
    # x4, NO_MATCH, None
    entries = [bib(n) for n in range(6)]
    labels = [GoldLabel(entry_id(n), oa(n)) for n in range(6)]
    classes = [VersionClass(oa(2), (oa(20),))]
    buckets = [bucket("b1", oa(1), doi(1)), bucket("b20", oa(20), doi(20))]
    results = [
        ok(0, oa(0)),  # exact gold
        ok(1, doi(1)),  # other key in the gold's bucket
        ok(2, doi(20)),  # bucket of a version-class member
        ok(3, oa(99)),  # wrong work
        failed(4, DecisionStatus.NO_MATCH),
    ]
    rows = _score(entries, results, labels, classes, buckets)
    assert flags(rows) == {
        entry_id(0): (True, True),
        entry_id(1): (True, True),
        entry_id(2): (True, False),
        entry_id(3): (False, False),
        entry_id(4): (False, False),
        entry_id(5): (False, False),
    }
    assert [r.status for r in rows] == [
        DecisionStatus.OK,
        DecisionStatus.OK,
        DecisionStatus.OK,
        DecisionStatus.OK,
        DecisionStatus.NO_MATCH,
        None,
    ]
    metrics = tool.summarise(rows)
    assert metrics.n == 6
    assert metrics.accuracy_version_aware.value == pytest.approx(3 / 6)
    assert metrics.accuracy_strict.value == pytest.approx(2 / 6)


def test_wilson_interval_of_137_of_207_matches_the_original_matching() -> None:
    # expects: 137/207 gives value 0.6618 and Wilson 95% bounds 0.59496 and 0.72281,
    # i.e. 123.2 and 149.6 of 207
    rows = [
        tool.EvalRow(EntryId(f"{i:04d}#{'a' * 40}"), i < 137, i < 100)
        for i in range(207)
    ]
    interval = tool.summarise(rows).accuracy_version_aware
    assert interval.value == pytest.approx(137 / 207)
    assert interval.low == pytest.approx(0.594962, abs=1e-5)
    assert interval.high == pytest.approx(0.722812, abs=1e-5)
    assert interval.low * 207 == pytest.approx(123.2, abs=0.05)
    assert interval.high * 207 == pytest.approx(149.6, abs=0.05)


def test_strict_accuracy_never_exceeds_version_aware_accuracy() -> None:
    # expects: for random predictions every strict hit is a version-aware hit, so strict
    # <= version-aware
    rng = random.Random(0)
    universe = [oa(n) for n in range(8)] + [doi(n) for n in range(8)]
    buckets = [bucket(f"b{n}", oa(n), doi(n)) for n in range(8)]
    entries = [bib(n) for n in range(10)]
    labels = [GoldLabel(entry_id(n), oa(n % 8)) for n in range(10)]
    classes = [VersionClass(oa(n), (oa(rng.randrange(8)),)) for n in range(8)]
    results = [ok(n, rng.choice(universe)) for n in range(10) if rng.random() < 0.8]
    rows = _score(entries, results, labels, classes, buckets)
    for version, strict in flags(rows).values():
        assert version or not strict
    metrics = tool.summarise(rows)
    assert metrics.accuracy_strict.value <= metrics.accuracy_version_aware.value


def test_summarise_derives_status_counts_and_missing_from_rows() -> None:
    # expects: counts per status and n_missing come from EvalRow.status (None is
    # missing), sum to n, and accuracy is over all rows
    rows = [
        tool.EvalRow(entry_id(0), True, True, DecisionStatus.OK),
        tool.EvalRow(entry_id(1), True, False, DecisionStatus.OK),
        tool.EvalRow(entry_id(2), False, False, DecisionStatus.OK),
        tool.EvalRow(entry_id(3), False, False, DecisionStatus.NO_MATCH),
        tool.EvalRow(entry_id(4), False, False, DecisionStatus.NO_MATCH),
        tool.EvalRow(entry_id(5), False, False, DecisionStatus.ERROR),
        tool.EvalRow(entry_id(6), False, False, None),
        tool.EvalRow(entry_id(7), False, False, None),
    ]
    m = tool.summarise(rows)
    counts = (m.n, m.n_ok, m.n_no_match, m.n_error, m.n_missing)
    assert counts == (8, 3, 2, 1, 2)
    assert m.accuracy_version_aware.value == pytest.approx(2 / 8)
    assert m.accuracy_strict.value == pytest.approx(1 / 8)


def _write_inputs(tmp_path: Path, results: list[Decision]) -> list[str]:
    write_bib_entries(tmp_path / "e.jsonl", [bib(0), bib(1)])
    write_decisions(tmp_path / "r.jsonl", results)
    write_labels(
        tmp_path / "labels.jsonl", [GoldLabel(entry_id(n), oa(n)) for n in range(2)]
    )
    write_version_classes(tmp_path / "classes.jsonl", [])
    write_identity_buckets(tmp_path / "buckets.jsonl", [])
    return [
        "--entries", str(tmp_path / "e.jsonl"),
        "--decisions", str(tmp_path / "r.jsonl"),
        "--labels", str(tmp_path / "labels.jsonl"),
        "--classes", str(tmp_path / "classes.jsonl"),
        "--buckets", str(tmp_path / "buckets.jsonl"),
        "--out", str(tmp_path / "metrics.json"),
    ]  # fmt: skip


def test_main_fails_clearly_when_there_are_no_results(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: empty result files give exit code 1, a message on stderr and no metrics
    # file
    args = _write_inputs(tmp_path, [])
    assert tool.main(args) == 1
    assert "no decisions" in capsys.readouterr().err
    assert not (tmp_path / "metrics.json").exists()


def test_main_alias_map_scores_a_mapped_id_as_correct(tmp_path: Path) -> None:
    # expects: without --alias-map the new id is wrong and no alias fields are written;
    # with it the entry is strict and version correct and the mapped counts are reported
    args = _write_inputs(tmp_path, [ok(0, oa(100))])
    assert tool.main(args) == 0
    plain = json.loads((tmp_path / "metrics.json").read_text("utf-8"))
    assert plain["accuracy_strict"]["value"] == 0
    assert "n_gold_ids_mapped" not in plain
    alias_map = tmp_path / "alias.tsv"
    alias_map.write_text("old_id\trecommended_new_ids\nW0\tW100\n", "utf-8")
    assert tool.main([*args, "--alias-map", str(alias_map)]) == 0
    mapped = json.loads((tmp_path / "metrics.json").read_text("utf-8"))
    assert mapped["accuracy_strict"]["value"] == 0.5
    assert mapped["accuracy_version_aware"]["value"] == 0.5
    assert mapped["n_gold_entries_mapped"] == 1
    assert mapped["n_gold_ids_mapped"] == 1


def test_main_refuses_marked_buckets_without_their_version_groups(
    tmp_path: Path,
) -> None:
    # expects: buckets with a sidecar raise InvariantError without groups; with
    # the matching groups the metrics hold the SHA-256 of the groups
    args = _write_inputs(tmp_path, [ok(0, oa(0))])
    groups = tmp_path / "version-groups.jsonl"
    write_identity_buckets(groups, [])
    write_bucket_meta(tmp_path / "buckets.jsonl", groups)
    with pytest.raises(InvariantError, match="version groups"):
        tool.main(args)
    assert tool.main([*args, "--version-groups", str(groups)]) == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text("utf-8"))
    assert metrics["version_groups_sha256"] == hashlib.sha256(b"").hexdigest()
