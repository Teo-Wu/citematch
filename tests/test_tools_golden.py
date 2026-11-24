"""Golden tests of the by-hand evaluation tools over the outputs of the chain.

The stage scripts run over the mini fixture (``tests/fixtures/mini``), as in the
pipeline golden tests, for the title search,
for the exact-title retrieval, and for the title search without the identifier
shortcut. The tools then read those files together with the committed labels,
version classes, gold source and verdicts of ``tests/fixtures/tools``, and what
they write is compared with ``tests/fixtures/tools/expected``. A run of every
tool therefore checks its file formats, its command line and its numbers at once.

Update the golden files with ``CITEMATCH_UPDATE_GOLDEN=1`` and review the diff.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pytest
from golden import (
    FIXTURES,
    MINI,
    ChainRun,
    Variant,
    Workspace,
    assert_golden,
    build_workspace,
    run_chain,
    run_main,
)

TOOLS = FIXTURES / "tools"
EXPECTED = TOOLS / "expected"
LATENCY = FIXTURES / "runtime_latency"
LABELS = TOOLS / "labels.jsonl"
CLASSES = TOOLS / "version_classes.jsonl"
BUCKETS = TOOLS / "buckets.jsonl"
GOLD_SOURCE = TOOLS / "gold_source.jsonl"
VERDICTS = TOOLS / "verdicts.jsonl"

TITLE_BM25 = Variant("title_bm25", "title_bm25")
EXACT_TITLE = Variant("exact_title", "exact_title")
# The identifier shortcut is off, so every entry has an extraction.
EVERY_ENTRY = Variant("every_entry", "title_bm25", use_resolve_ids=False)
# Wall-clock seconds are the only thing a latency record has that varies.
TIMING_FIELDS = ("seconds", "wall_seconds", "body_seconds")


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """The corpus, Python index and model cache of the mini fixture."""
    return build_workspace(MINI, tmp_path_factory.mktemp("tools"))


@pytest.fixture(scope="module")
def runs(workspace: Workspace) -> dict[str, ChainRun]:
    """The chain runs the tools read, by variant name."""
    variants = (TITLE_BM25, EXACT_TITLE, EVERY_ENTRY)
    return {v.name: run_chain(workspace, v) for v in variants}


def _each(run: ChainRun, attribute: str) -> list[Path]:
    """The files of one kind of every chunk of a run, in chunk order."""
    return [getattr(files, attribute) for files in run.chunks]


def _read(path: Path) -> list[dict[str, object]]:
    """The records of a JSONL file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def _golden_object(name: str, data: object) -> None:
    """Compare one JSON object with ``expected/<name>`` (floats within tolerance)."""
    assert isinstance(data, dict)
    assert_golden(EXPECTED / name, [data])


def _evaluation_inputs(run: ChainRun) -> list[object]:
    """The entries, labels, version classes and buckets of the evaluation tools."""
    return [
        "--entries", *_each(run, "entries"), "--labels", LABELS,
        "--classes", CLASSES, "--buckets", BUCKETS,
    ]  # fmt: skip


def _run(directory: str, name: str, argv: list[object]) -> None:
    """Run a tool in process and require exit code 0."""
    assert run_main(directory, name, argv) == 0, f"{name} failed"


def test_identity_buckets_equal_the_committed_buckets(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: gold DOIs join the arXiv preprint and the journal version (W7, W8),
    # a different-work verdict blocks the shared DOI of W4 and W5, and the buckets
    # that the other tests read are exactly the tool's output
    out = tmp_path / "buckets.jsonl"
    argv = [
        "--corpus", MINI / "works.jsonl", "--labels", LABELS, "--classes", CLASSES,
        "--gold-source", GOLD_SOURCE, "--verdicts", VERDICTS, "--out", out,
        "--out-version-groups", tmp_path / "version-groups.jsonl",
    ]  # fmt: skip
    _run("tools/openalex-subset", "BuildIdentityBuckets", argv)
    assert_golden(BUCKETS, out.read_text(encoding="utf-8"))
    summary = capsys.readouterr().out
    assert "merged groups: 1" in summary
    assert "blocked doi 10.1000/twin.1: W4 + W5" in summary


def test_evaluate_writes_the_metrics_of_a_run(
    runs: dict[str, ChainRun], tmp_path: Path
) -> None:
    # expects: accuracy, status counts and file hashes of the title_bm25 run
    base = runs[TITLE_BM25.name]
    results = _each(base, "decisions")
    out = tmp_path / "metrics.json"
    argv = [*_evaluation_inputs(base), "--decisions", *results, "--out", out]
    _run("tools/evaluation", "Evaluate", argv)
    metrics = json.loads(out.read_text(encoding="utf-8"))
    # The hashes are keyed by temporary paths, so only the key sets are checked.
    entries = _each(base, "entries")
    assert sorted(metrics.pop("entries_sha256")) == sorted(map(str, entries))
    assert sorted(metrics.pop("decisions_sha256")) == sorted(map(str, results))
    _golden_object("evaluate.jsonl", metrics)


def test_evaluate_recall_writes_recall_and_decision_quality(
    runs: dict[str, ChainRun], tmp_path: Path
) -> None:
    # expects: recall at every cutoff and the decision quality given recall
    base = runs[TITLE_BM25.name]
    out = tmp_path / "recall.json"
    argv = [
        *_evaluation_inputs(base), "--retrievals", *_each(base, "retrievals"),
        "--decisions", *_each(base, "decisions"), "--out", out,
    ]  # fmt: skip
    _run("tools/evaluation", "EvaluateRecall", argv)
    _golden_object("evaluate_recall.jsonl", json.loads(out.read_text("utf-8")))


def test_paired_stats_reports_intervals_tests_and_contrast(
    runs: dict[str, ChainRun], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: Wilson intervals per run, the McNemar pair counts and the seeded
    # bootstrap of a contrast, as JSON and as the text summary
    def spec(name: str, variant: Variant) -> str:
        paths = ",".join(map(str, _each(runs[variant.name], "decisions")))
        return f"{name}={paths}"

    out = tmp_path / "paired.json"
    argv = [
        *_evaluation_inputs(runs[TITLE_BM25.name]),
        "--run", spec("title_bm25", TITLE_BM25),
        "--run", spec("exact_title", EXACT_TITLE),
        "--run", spec("every_entry", EVERY_ENTRY),
        "--compare", "title_bm25", "exact_title",
        "--contrast", "title_bm25", "exact_title", "title_bm25", "every_entry",
        "--resamples", 500, "--seed", 7, "--out", out,
    ]  # fmt: skip
    _run("tools/evaluation", "PairedStats", argv)
    _golden_object("paired_stats.jsonl", json.loads(out.read_text("utf-8")))
    assert "title_bm25 vs exact_title:" in capsys.readouterr().out


def test_extend_corpus_adds_candidates_and_gold_works_from_the_index(
    runs: dict[str, ChainRun],
    workspace: Workspace,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # expects: the subset, then the works outside it that a retrieval returned, then
    # the gold works; W999 is in no index and is only reported
    base = runs[TITLE_BM25.name]
    subset = tmp_path / "subset.jsonl"
    lines = (MINI / "works.jsonl").read_text(encoding="utf-8").splitlines()
    subset.write_text("".join(f"{line}\n" for line in lines[:10]), encoding="utf-8")
    out = tmp_path / "extended.jsonl"
    argv = [
        "--corpus", subset, "--index-dir", workspace.index,
        "--corpus-hash-file", workspace.corpus_hash,
        "--decisions", *_each(base, "decisions"),
        "--retrievals", *_each(base, "retrievals"),
        "--labels", LABELS, "--classes", CLASSES, "--out", out,
    ]  # fmt: skip
    _run("tools/openalex", "ExtendCorpus", argv)
    assert "not in the index: W999" in capsys.readouterr().err
    assert_golden(EXPECTED / "extend_corpus.jsonl", _read(out))


def test_benchmark_input_masks_the_gold_text_and_writes_labels(
    tmp_path: Path,
) -> None:
    # expects: input chunks per year with identifiers masked, and one label per
    # gold entry, all byte for byte as committed
    out = tmp_path / "benchmark"
    argv = ["--gold", GOLD_SOURCE, "--mask-gold", "--split", "dev", "--out", out]
    _run("tools/openalex-subset", "BuildBenchmarkInput", argv)
    written = sorted(p for p in out.rglob("*") if p.is_file())
    assert [p.relative_to(out).as_posix() for p in written] == [
        "gold/labels.jsonl",
        "in/2018/dev.jsonl",
        "in/2022/dev.jsonl",
    ]
    for path in written:
        text = path.read_text(encoding="utf-8")
        assert_golden(EXPECTED / "benchmark" / path.relative_to(out), text)
        assert "10.5555" not in text


def _run_directory(root: Path, runs: dict[str, ChainRun]) -> Path:
    """Lay the chain files out as one run directory of the plot tool.

    The layout is ``<tag>/<year>/<chunk>/{decisions,retrievals}.jsonl``, where
    the tag is the retrieval variant.
    """
    for variant in (TITLE_BM25, EXACT_TITLE):
        tag = variant.retrieval
        for files in runs[variant.name].chunks:
            where = Path(tag) / files.chunk.parent.name / files.chunk.stem
            for source in (files.retrievals, files.decisions):
                (root / where).mkdir(parents=True, exist_ok=True)
                (root / where / source.name).write_bytes(source.read_bytes())
    return root


def test_plot_run_summary_holds_every_plotted_number(
    runs: dict[str, ChainRun], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: recall and accuracy per retrieval variant, from a run
    # directory; no figure is drawn
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    run_dir = _run_directory(tmp_path / "run", runs)
    out = tmp_path / "plots"
    argv = [
        "--run", f"r={run_dir}", *_evaluation_inputs(runs[TITLE_BM25.name]),
        "--out", out,
    ]  # fmt: skip
    # Without matplotlib the tool still writes the summary but exits with 1.
    assert run_main("tools/plots", "PlotRun", argv) == 1
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary.pop("figures") == []
    summary.pop("skipped")
    _golden_object("plot_run_summary.jsonl", summary)


def test_plot_runtime_summary_holds_the_cells_of_the_latency_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: one row per retriever, extractor and layer, and the scaling table;
    # no figure is drawn
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    out = tmp_path / "plots"
    argv = [
        "--runs", LATENCY / "run-n1.jsonl", "--summary", LATENCY / "summary.json",
        "--out", out,
    ]  # fmt: skip
    assert run_main("tools/plots", "PlotRuntime", argv) == 1
    summary = json.loads((out / "runtime_summary.json").read_text(encoding="utf-8"))
    summary.pop("figures")
    summary.pop("skipped")
    _golden_object("plot_runtime_summary.jsonl", summary)


def test_runtime_latency_records_one_row_per_reference_and_layer(
    runs: dict[str, ChainRun], workspace: Workspace, tmp_path: Path
) -> None:
    # expects: the layout of the run file (which records exist for which
    # retriever, layer and status, and the corpus hash); the timings are ignored
    run = runs[EVERY_ENTRY.name]
    out = tmp_path / "latency"
    argv = [
        "measure", "--config", run.config, "--prep-root", run.config.parent / "prep",
        "--index-dir", workspace.index, "--corpus-hash-file", workspace.corpus_hash,
        "--out-dir", out, "--dataset", "mini", "--workers", 1,
        "--extractor",
        f"label=llama,kind=citations,path={run.config.parent / 'extract'},model=m",
        "--retriever", "title_bm25", "--retriever", "exact_title",
    ]  # fmt: skip
    _run("tools/evaluation", "RuntimeLatency", argv)
    (path,) = out.glob("*.jsonl")
    records = _read(path)
    assert {r["kind"] for r in records} == {"prologue", "measurement", "wall"}
    for record in records:
        for field in TIMING_FIELDS:
            record.pop(field, None)
    layout = Counter(
        (r["retriever"], r["layer"], r["status"])
        for r in records
        if r["kind"] == "measurement"
    )
    rows = [
        {"retriever": r, "layer": layer, "status": status, "count": count}
        for (r, layer, status), count in sorted(layout.items())
    ]
    assert_golden(EXPECTED / "runtime_latency_layout.jsonl", rows)
    corpus_hashes = {r["corpus_hash"] for r in records}
    assert len(corpus_hashes) == 1
