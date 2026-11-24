"""Tests of the by-hand tool ``tools/plots/PlotRun.py``.

The tool is loaded by path because nothing may import a tool by name. The
scoring is tested on small synthetic run directories; the figure tests need
matplotlib (dependency group ``plots``) and are skipped without it.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from builders import bib, entry_id
from citematch.core.contracts import (
    BucketId,
    Candidate,
    Decision,
    DecisionStatus,
    EntryId,
    GoldLabel,
    IdentityBucket,
    InvariantError,
    KeyScheme,
    RetrievalResult,
    RetrievalStatus,
    VersionClass,
    WorkKey,
)
from citematch.storage.jsonl import (
    write_bib_entries,
    write_decisions,
    write_identity_buckets,
    write_labels,
    write_retrievals,
    write_version_classes,
)
from golden import load_script
from metadata_helpers import meta_work

tool = load_script("tools", "plots/PlotRun")


def _w[R](
    writer: Callable[[Path, Sequence[R]], None], path: Path, rows: Sequence[R]
) -> None:
    """Write records with ``writer``, creating the directories first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    writer(path, rows)


def _key(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def _retrieval(entry: int, status: RetrievalStatus, *works: int) -> RetrievalResult:
    candidates = tuple(Candidate(meta_work(n, f"T{n}")) for n in works)
    return RetrievalResult(entry_id(entry), status, candidates)


def _result(entry: int, status: DecisionStatus, work: int = 0) -> Decision:
    return Decision(
        entry_id(entry), status, _key(work) if status == DecisionStatus.OK else None
    )


def _labels() -> list[GoldLabel]:
    """Entries 1 to 4 have the gold works W1, W5, W7 and W9."""
    return [
        GoldLabel(entry_id(i), _key(w)) for i, w in ((1, 1), (2, 5), (3, 7), (4, 9))
    ]


def _write_gold(tmp_path: Path) -> list[str]:
    """Write labels, classes and buckets; W3 is a duplicate and W2 a version of W1."""
    write_labels(tmp_path / "labels.jsonl", _labels())
    write_version_classes(
        tmp_path / "classes.jsonl", [VersionClass(_key(1), (_key(1), _key(2)))]
    )
    write_identity_buckets(
        tmp_path / "buckets.jsonl", [IdentityBucket(BucketId("W1"), (_key(1), _key(3)))]
    )
    return [
        "--labels", str(tmp_path / "labels.jsonl"),
        "--classes", str(tmp_path / "classes.jsonl"),
        "--buckets", str(tmp_path / "buckets.jsonl"),
    ]  # fmt: skip


def _write_run(root: Path) -> Path:
    """Write a run with the tags alpha and beta, in one chunk of the year 2020."""
    chunk = Path("2020") / "c1"
    ids: list[EntryId] = [entry_id(i) for i in (1, 2, 3, 4)]
    _w(
        write_bib_entries,
        root / "prep" / chunk / "entries.jsonl",
        [bib(i) for i in (1, 2, 3, 4)],
    )
    assert len(ids) == 4
    ok, skipped = RetrievalStatus.OK, RetrievalStatus.SKIPPED
    for tag in ("alpha", "alpha2"):
        _w(
            write_retrievals,
            root / tag / chunk / "retrievals.jsonl",
            [
                _retrieval(1, ok, 2, 9, 3),
                _retrieval(2, ok, 5),
                _retrieval(3, skipped),
                _retrieval(4, ok),
            ],
        )
    _w(
        write_retrievals,
        root / "beta" / chunk / "retrievals.jsonl",
        [_retrieval(1, ok, 1)],
    )
    _w(
        write_decisions,
        root / "alpha" / chunk / "decisions.jsonl",
        [
            _result(1, DecisionStatus.OK, 2),
            _result(2, DecisionStatus.OK, 6),
            _result(3, DecisionStatus.NO_MATCH),
            _result(4, DecisionStatus.NO_MATCH),
        ],
    )
    _w(
        write_decisions,
        root / "alpha2" / chunk / "decisions.jsonl",
        [_result(1, DecisionStatus.OK, 3), _result(2, DecisionStatus.OK, 5)],
    )
    return root


def _judge() -> object:
    return tool.Judge(
        _labels(),
        [VersionClass(_key(1), (_key(1), _key(2)))],
        [IdentityBucket(BucketId("W1"), (_key(1), _key(3)))],
    )


def test_discovery_finds_tags(tmp_path: Path) -> None:
    # expects: tags come from <tag>/<year>/<chunk>/ of the run, decisions only for
    # the tags that have them, and the entry ids from prep/ when no entries are given
    run = tool.load_run("r", _write_run(tmp_path), [])
    assert sorted(run.retrievals) == ["alpha", "alpha2", "beta"]
    assert sorted(run.decisions) == ["alpha", "alpha2"]
    assert len(run.entry_ids) == 4


def test_overlay_replaces_the_decisions_of_its_tags(tmp_path: Path) -> None:
    # expects: the overlay (laid out like a run) replaces the decisions of alpha
    # and leaves those of alpha2 alone
    root = _write_run(tmp_path / "run")
    _w(
        write_decisions,
        tmp_path / "ovl" / "alpha" / "2020" / "c1" / "decisions.jsonl",
        [_result(1, DecisionStatus.OK, 1)],
    )
    run = tool.load_run("r", root, [], [tmp_path / "ovl"])
    assert [r.status for r in run.decisions["alpha"]] == [DecisionStatus.OK]
    assert len(run.decisions["alpha2"]) == 2


def test_overlay_laid_out_like_a_run_adds_retrieval_variants(tmp_path: Path) -> None:
    # expects: a second overlay adds its tag, with its retrievals and
    # decisions, after the first overlay was applied
    root = _write_run(tmp_path / "run")
    extra = _write_run(tmp_path / "extra")
    _w(
        write_retrievals,
        extra / "gamma" / "2020" / "c1" / "retrievals.jsonl",
        [_retrieval(1, RetrievalStatus.OK, 1)],
    )
    _w(
        write_decisions,
        extra / "gamma" / "2020" / "c1" / "decisions.jsonl",
        [_result(1, DecisionStatus.OK, 1)],
    )
    run = tool.load_run("r", root, [], [tmp_path / "missing", extra])
    assert sorted(run.retrievals) == ["alpha", "alpha2", "beta", "gamma"]
    assert sorted(run.decisions) == ["alpha", "alpha2", "gamma"]


def test_ranks_use_buckets_and_version_classes() -> None:
    # expects: W2 at place 1 is a version member (version rank 1), the duplicate
    # W3 at place 3 is strict rank 3; an entry without a retrieval has no rank
    rows = tool.rank_entries(
        [entry_id(1), entry_id(2)],
        [_retrieval(1, RetrievalStatus.OK, 2, 9, 3)],
        _judge(),
    )
    assert [(r.rank_strict, r.rank_version) for r in rows] == [(3, 1), (None, None)]


def test_key_in_two_buckets_is_an_error() -> None:
    # expects: InvariantError
    buckets = [
        IdentityBucket(BucketId("A"), (_key(1), _key(3))),
        IdentityBucket(BucketId("B"), (_key(3), _key(4))),
    ]
    with pytest.raises(InvariantError):
        tool.Judge(_labels(), [], buckets)


def test_recall_equals_hand_computed_values(tmp_path: Path) -> None:
    # expects: of four entries, recall@1 is strict 1 (entry 2) and version 2
    # (entries 1, 2), recall@5 and at all are 2 in both readings, and titled is
    # 3 (entries 1, 2 and 4 have retrieval status ok, 3 is skipped)
    run = tool.load_run("r", _write_run(tmp_path), [])
    alpha = tool.score_run(run, _judge())["alpha"]
    assert alpha.recall["1"]["strict"].value == 0.25
    assert alpha.recall["1"]["version"].value == 0.5
    assert alpha.recall["5"]["strict"].value == 0.5
    assert alpha.recall["all"]["version"].value == 0.5
    assert (alpha.titled, alpha.without_title) == (3, 1)
    assert tool.score_run(run, _judge())["beta"].recall["1"]["strict"].value == 0.25


def test_accuracy_counts_outcomes_over_all_entries(tmp_path: Path) -> None:
    # expects: alpha answers W2 (version only), W6 (wrong), is not linked twice;
    # alpha2 answers W3 (strict via bucket) and W5 and misses two decisions
    run = tool.load_run("r", _write_run(tmp_path), [])
    scores = tool.score_run(run, _judge())
    alpha, second = scores["alpha"].decision, scores["alpha2"].decision
    assert (alpha.correct_strict, alpha.correct_version) == (0, 1)
    assert (alpha.wrong, alpha.not_linked, alpha.failed) == (
        1,
        2,
        0,
    )
    assert alpha.version.value == 0.25
    assert (second.correct_strict, second.correct_version, second.failed) == (
        2,
        2,
        2,
    )
    assert second.titled_version is not None
    assert second.titled_version.value == pytest.approx(2 / 3)
    assert scores["beta"].decision is None


def test_benchmarks_sum_and_max_over_chunks(tmp_path: Path) -> None:
    # expects: the first data row's column s is read; time per tag is the sum
    # and the maximum over its chunks
    header = "s\th:m:s\tmax_rss\n"
    for chunk, seconds in (("c1", "1.5"), ("c2", "4.0")):
        path = tmp_path / "retrieve" / "alpha" / "2020" / f"{chunk}.tsv"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{header}{seconds}\t0:00:01\t10.0\n")
    stats = tool.load_benchmarks(tmp_path)
    assert stats == {"alpha": tool.TimeStat(5.5, 4.0, 2)}


@pytest.mark.plots
def test_all_figures_with_two_runs_and_benchmarks(tmp_path: Path) -> None:
    # expects: a second run enables the ablation, benchmarks the quality-time figure
    pytest.importorskip("matplotlib")
    args = _write_gold(tmp_path)
    first = _write_run(tmp_path / "first")
    second = _write_run(tmp_path / "second")
    bench = tmp_path / "bench" / "retrieve" / "alpha" / "2020" / "c1.tsv"
    bench.parent.mkdir(parents=True)
    bench.write_text("s\th:m:s\n2.5\t0:00:02\n")
    out = tmp_path / "out"
    argv = [
        "--run", f"a={first}", "--run", f"b={second}",
        "--benchmarks", f"a={tmp_path / 'bench'}",
        *args, "--out", str(out),
    ]  # fmt: skip
    assert tool.main(argv) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["figures"] == [
        "recall",
        "accuracy",
        "ablation",
        "quality_time",
        "outcomes",
    ]
    assert summary["benchmarks"]["a"]["alpha"]["total_s"] == 2.5


@pytest.mark.plots
def test_the_default_palette_is_the_style_and_crest_is_the_thesis_palette() -> None:
    pytest.importorskip("matplotlib")
    _, default = tool.load_pyplot()
    _, same = tool.load_pyplot("default")
    _, crest = tool.load_pyplot("crest")
    assert default == same
    assert crest != default
    assert len(crest) == tool.CREST_SIZE


def _write_linked_pair(tmp_path: Path) -> list[str]:
    """Join the buckets of W1 and W10 into a version group; alpha decides W10."""
    _write_run(tmp_path / "run")
    _w(
        write_decisions,
        tmp_path / "run" / "alpha" / "2020" / "c1" / "decisions.jsonl",
        [_result(1, DecisionStatus.OK, 10), _result(2, DecisionStatus.OK, 6)],
    )
    write_identity_buckets(
        tmp_path / "buckets.jsonl",
        [
            IdentityBucket(BucketId("W1"), (_key(1), _key(3))),
            IdentityBucket(BucketId("W10"), (_key(10),)),
        ],
    )
    write_identity_buckets(
        tmp_path / "groups.jsonl",
        [IdentityBucket(BucketId("G"), (_key(1), _key(3), _key(10)))],
    )
    return _write_gold(tmp_path)[:4]


def _version_hits(tmp_path: Path, extra: list[str]) -> int:
    base = _write_linked_pair(tmp_path)
    out = tmp_path / "out"
    argv = [
        "--run", f"a={tmp_path / 'run'}", *base,
        "--buckets", str(tmp_path / "buckets.jsonl"),
        "--out", str(out), *extra,
    ]  # fmt: skip
    tool.main(argv)
    summary = json.loads((out / "summary.json").read_text())
    return int(summary["runs"]["a"]["alpha"]["decision"]["correct_version"])


def test_version_groups_are_off_by_default(tmp_path: Path) -> None:
    # expects: W10 is a different bucket than W1, so it is not version-aware right
    assert _version_hits(tmp_path, []) == 0


def test_version_groups_count_a_linked_pair_version_aware(tmp_path: Path) -> None:
    # expects: with the groups, W10 (same version group as the gold W1) is right
    groups = ["--version-groups", str(tmp_path / "groups.jsonl")]
    assert _version_hits(tmp_path, groups) == 1


@pytest.mark.plots
def test_two_renders_give_byte_equal_pdfs(tmp_path: Path) -> None:
    # expects: the PDF carries no creation date, so a rerun reproduces it
    pytest.importorskip("matplotlib")
    args = _write_gold(tmp_path)
    run = _write_run(tmp_path / "run")
    for name in ("first", "second"):
        argv = ["--run", f"a={run}", *args, "--out", str(tmp_path / name)]
        assert tool.main(argv) == 0
    for pdf in sorted((tmp_path / "first").glob("*.pdf")):
        assert pdf.read_bytes() == (tmp_path / "second" / pdf.name).read_bytes()
