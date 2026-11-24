"""Tests of the by-hand tool ``tools/evaluation/RuntimeLatency.py``.

The tool is loaded by path because nothing may import a tool by name. The
tests use a tiny real index and fixture extractions; nothing touches the network
or the real index.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from builders import bib, extraction
from builders import config as config_of
from citematch.core.contracts import (
    BibEntry,
    CorpusHash,
    Extraction,
    ExtractStatus,
    OpenAlexId,
    RetrievalMode,
    Work,
)
from citematch.storage.index_store import build_index
from citematch.storage.jsonl import write_bib_entries, write_extractions
from golden import load_script
from linking_helpers import forbid_network, titled_work

CORPUS_HASH = CorpusHash("ab" * 32)


tool = load_script("tools", "evaluation/RuntimeLatency")

TEI = (
    "<biblStruct><analytic><title level='a'>A title</title></analytic>"
    "<monogr><title level='j'>A Journal</title></monogr></biblStruct>"
)
CONFIG = """\
extract:
  prompt_version: 1
  model: model
  cache_dir: {cache}
top_k: 5
use_resolve_ids: false
max_error_ratio: 0.5
log_level: info
"""


class Setup:
    """The files of one tiny run: prep chunk, extractions, index, config."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp = tmp_path
        self.entries: list[BibEntry] = [bib(1), bib(2), bib(3)]
        extractions: list[Extraction] = [
            extraction(1, "A title"),
            extraction(2, "Another title"),
            extraction(3, None),
        ]
        self.prep = tmp_path / "prep"
        (self.prep / "2018" / "c1").mkdir(parents=True)
        write_bib_entries(self.prep / "2018" / "c1" / "entries.jsonl", self.entries)
        self.extract = tmp_path / "extract"
        (self.extract / "2018" / "c1").mkdir(parents=True)
        write_extractions(
            self.extract / "2018" / "c1" / "extractions.jsonl", extractions
        )
        index = build_index(
            [titled_work(1, "A title"), titled_work(2, "Another title")],
            CORPUS_HASH,
            tmp_path / "index",
        )
        self.index_dir = index.path
        self.hash_file = tmp_path / "corpus_hash.txt"
        self.hash_file.write_text(CORPUS_HASH + "\n", encoding="utf-8")
        self.config = tmp_path / "cfg.yaml"
        self.config.write_text(
            CONFIG.format(cache=tmp_path / "llm-cache"), encoding="utf-8"
        )
        self.out = tmp_path / "out"

    def argv(self, *extra: str, workers: int = 1) -> list[str]:
        """The ``measure`` command line with the extractions extractor."""
        return [
            "measure",
            "--config", str(self.config),
            "--prep-root", str(self.prep),
            "--index-dir", str(self.index_dir),
            "--corpus-hash-file", str(self.hash_file),
            "--out-dir", str(self.out),
            "--dataset", "tiny",
            "--workers", str(workers),
            "--extractor",
            f"label=llama,kind=citations,path={self.extract},model=llama-70b",
            "--retriever", "title_bm25",
            "--retriever", "exact_title",
            *extra,
        ]  # fmt: skip

    def records(self) -> list[dict[str, object]]:
        """The records of the one run file in the output directory."""
        (path,) = self.out.glob("*.jsonl")
        records: list[dict[str, object]] = tool.read_run(path)
        return records


def _measurements(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """The warm measurement records; the cold probes are separate."""
    return [r for r in records if r["kind"] == "measurement" and r["status"] != "cold"]


def test_one_record_per_configuration_reference_and_layer(tmp_path: Path) -> None:
    # expects: three references x two retrievers x five layers of an extraction
    # extractor (no extract, no total layer) give 30 distinct records, plus one
    # prologue and one wall record
    setup = Setup(tmp_path)
    assert tool.main(setup.argv()) == 0
    records = setup.records()
    rows = _measurements(records)
    keys = {(r["extractor"], r["retriever"], r["entry_id"], r["layer"]) for r in rows}
    assert len(rows) == len(keys) == 30
    assert {r["layer"] for r in rows} == {
        "resolve", "retrieve", "decide", "export", "compute_total",
    }  # fmt: skip
    assert [r["kind"] for r in records].count("prologue") == 1
    assert records[-1]["kind"] == "wall"
    first = rows[0]
    assert first["dataset"] == "tiny" and first["corpus_hash"] == CORPUS_HASH
    assert first["n_workers"] == 1 and first["model"] == "llama-70b"
    hardware = first["hardware"]
    assert isinstance(hardware, dict)
    assert set(hardware) == {"cpu_model", "cores", "ram_gib"}
    assert first["citing_paper"] == "1809.10611"


def test_grobid_cache_extractor_adds_extract_and_total_layers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: a cached GROBID reply is timed through GrobidExtract's per-entry
    # function without a request; the records then also have extract and total,
    # and total is extract plus compute_total
    setup = Setup(tmp_path)
    forbid_network(monkeypatch)
    cache = tmp_path / "tei"
    for entry in setup.entries:
        key = hashlib.sha256(entry.raw.encode("utf-8")).hexdigest()
        path = cache / key[:2] / f"{key}.xml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(TEI, encoding="utf-8")
    argv = setup.argv("--limit", "1")
    argv[argv.index("--extractor") + 1] = (
        f"label=grobid,kind=grobid,path={cache},model=grobid-0.8.2"
    )
    assert tool.main(argv) == 0
    by_layer = {
        r["layer"]: r["seconds"]
        for r in _measurements(setup.records())
        if r["retriever"] == "title_bm25"
    }
    assert {"extract", "total"} <= set(by_layer)
    assert by_layer["total"] == pytest.approx(
        by_layer["extract"] + by_layer["compute_total"]  # type: ignore[operator]
    )


def test_worker_pool_gives_the_same_records_and_worker_opens(tmp_path: Path) -> None:
    # expects: two workers time the same (configuration, reference, layer) keys
    # as one worker, and every worker that took a task reports its index open
    setup = Setup(tmp_path)
    tool.main(setup.argv(workers=2))
    records = setup.records()
    keys = {(r["retriever"], r["entry_id"], r["layer"]) for r in _measurements(records)}
    assert len(keys) == 30
    opens = [r for r in records if r["kind"] == "worker_open"]
    assert 1 <= len(opens) <= 2
    assert all("index_open_seconds" in r for r in opens)
    assert records[-1]["n_workers"] == 2


def _synthetic_points(serial_fraction: float) -> list[Any]:
    total = 100.0
    return [
        tool.WallPoint(
            n,
            total * (serial_fraction + (1 - serial_fraction) / n),
            serial_fraction * total,
        )
        for n in (1, 2, 4, 8, 16)
    ]


def test_speedup_table_follows_amdahl_for_amdahl_shaped_timings() -> None:
    # expects: S(1) = 1 and S(N) never decreases; Amdahl with the measured and
    # with the fitted serial fraction reproduces every S(N) within 1e-9
    walls = {p.n_workers: p.wall_seconds for p in _synthetic_points(0.1)}
    speedups = tool.get_speedups(walls)
    assert speedups[1] == 1.0
    values = [speedups[n] for n in sorted(speedups)]
    assert values == sorted(values)
    summary = tool.summarise_scaling(_synthetic_points(0.1))
    assert summary["serial_fraction_measured"] == pytest.approx(0.1)
    assert summary["serial_fraction_fit"] == pytest.approx(0.1)
    for point in summary["points"]:
        assert point["speedup"] == pytest.approx(point["amdahl_measured"], abs=1e-9)
        assert point["speedup"] == pytest.approx(point["amdahl_fit"], abs=1e-9)


def test_bootstrap_is_reproducible_with_the_seed() -> None:
    # expects: the same seed gives the same interval; another seed another one
    by_paper = {f"p{i}": [0.1 * i, 0.1 * i + 0.05] for i in range(1, 12)}
    first = tool.bootstrap_median_interval(by_paper, resamples=500, seed=42)
    assert first == tool.bootstrap_median_interval(by_paper, resamples=500, seed=42)
    assert first != tool.bootstrap_median_interval(by_paper, resamples=500, seed=7)
    assert first[0] <= first[1]


def test_summary_has_a_row_per_cell_and_layer(tmp_path: Path) -> None:
    # expects: the summary of a run holds median, p95 and a bootstrap interval
    # for every (extractor, retriever, layer) and the subsets all, executed and cold,
    # plus S(N)
    setup = Setup(tmp_path)
    tool.main(setup.argv())
    tool.main(setup.argv(workers=2))
    paths = sorted(setup.out.glob("*.jsonl"))
    summary = tool.summarise_runs(paths)
    cells = summary["cells"]
    assert {c["retriever"] for c in cells} == {"title_bm25", "exact_title"}
    assert {c["subset"] for c in cells} == {"all", "executed", "cold"}
    row = next(c for c in cells if c["layer"] == "retrieve" and c["subset"] == "all")
    assert row["n_references"] == 3 and row["n_papers"] == 3
    assert row["median_ci_low"] <= row["median_seconds"] <= row["median_ci_high"]
    assert [p["n_workers"] for p in summary["scaling"]["points"]] == [1, 2]


def test_cold_probe_and_warmup_are_recorded_separately(tmp_path: Path) -> None:
    # expects: every retriever has one cold retrieve record that is not among
    # the warm measurements; with entries outside the measured set the probes
    # come from there, with too few of them from the first measured entries;
    # the page cache is recorded as not dropped
    setup = Setup(tmp_path)
    tool.main(setup.argv("--limit", "1", "--warmup", "0"))
    records = setup.records()
    cold = [r for r in records if r.get("status") == "cold"]
    assert sorted(str(r["retriever"]) for r in cold) == ["exact_title", "title_bm25"]
    assert {r["layer"] for r in cold} == {"retrieve"}
    assert {r["entry_id"] for r in cold} == {bib(2).entry_id}
    prologue = records[0]
    assert prologue["warmup_source"] == "outside_measured_set"
    assert prologue["page_cache"] == "not dropped"
    assert len(_measurements(records)) == 10
    (path,) = setup.out.glob("*.jsonl")
    path.unlink()
    tool.main(setup.argv("--limit", "1"))
    assert setup.records()[0]["warmup_source"] == "first_measured_entries"


def test_biblio_retriever_looks_up_by_the_reference_text_and_skips_the_rest(
    tmp_path: Path,
) -> None:
    # expects: the biblio retrieval of the tool finds the work of a reference whose text
    # holds volume and page, gives None for a text without them and for a failed
    # extraction, and its probes keep only the lookup-able entries
    work = Work(
        OpenAlexId("W1"),
        title="A title",
        authors=("Creutz, M.",),
        year=1996,
        volume="54",
        first_page="1862",
    )
    index = build_index([work], CORPUS_HASH, tmp_path / "index")
    config = replace(config_of(tmp_path), retrieval=RetrievalMode.BIBLIO)
    good = bib(1, "M. Creutz, Phys. Rev. A 54, 1862 (1996).")
    bare = bib(2, "M. Creutz, nothing to read.")
    found = Extraction(
        good.entry_id,
        ExtractStatus.NO_RESULT,
        authors=("Creutz",),
        venue="Phys. Rev. A",
        year=1996,
    )
    assert [c.work.work_id for c in tool._retrieve(index, good, found, config)] == [
        "W1"
    ]
    assert tool._retrieve(index, bare, found, config) is None
    assert tool._get_probes([(good, found), (bare, found)], config) == [(good, found)]
    assert tool._can_retrieve_with(config, found)
