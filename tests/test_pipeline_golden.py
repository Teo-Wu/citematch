"""Golden tests of the whole pipeline over the mini fixture.

The stage scripts run in process, in the order of the Snakefile, over the
committed fixture ``tests/fixtures/mini`` (see its README for the intent of every
entry): Prep, ResolveIds, Extract (from a cache built from ``answers.jsonl``),
Retrieve, Match and Export, with the Python index. For each variant the outcome of
every stage for every entry is compared with ``tests/fixtures/mini/expected``, and a
few decisions of the default run are also asserted by name, so that a golden
update cannot silently change them.

Update the golden files with ``CITEMATCH_UPDATE_GOLDEN=1`` and review the diff.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from citematch.core.contracts import (
    Candidate,
    Decision,
    DecisionStatus,
    RetrievalMode,
)
from citematch.storage.jsonl import read_bib_entries, read_decisions
from golden import (
    MINI,
    RUST_BINARY,
    ChainRun,
    Variant,
    Workspace,
    assert_golden,
    build_workspace,
    digest,
    run_chain,
)

EXPECTED = MINI / "expected"
IDS_KEYS = {
    "open_alex_id",
    "sem_open_alex_id",
    "pubmed_id",
    "pmc_id",
    "doi",
    "arxiv_id",
}

DEFAULT = Variant("title_bm25", "title_bm25")
NO_RESOLVE = Variant("no_resolve", "title_bm25", use_resolve_ids=False)
VARIANTS = [
    DEFAULT,
    Variant("exact_title", "exact_title"),
    NO_RESOLVE,
    Variant("biblio", "biblio"),
]
VARIANT_PARAMS = [pytest.param(v, id=v.name) for v in VARIANTS]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """The fixture's corpus, Python index and model cache; tests only read them."""
    return build_workspace(MINI, tmp_path_factory.mktemp("mini"))


class Chains:
    """The runs of the chain by variant, each made once per module."""

    def __init__(self, workspace: Workspace) -> None:
        self._workspace = workspace
        self._runs: dict[str, ChainRun] = {}

    def run(self, variant: Variant) -> ChainRun:
        """The files of the run of ``variant`` (made on first use)."""
        if variant.name not in self._runs:
            self._runs[variant.name] = run_chain(self._workspace, variant)
        return self._runs[variant.name]

    def records(self, variant: Variant) -> dict[str, Record]:
        """The digest records of ``variant`` by tag (E01 to E16)."""
        return by_tag(digest(self.run(variant)))


@pytest.fixture(scope="module")
def chains(workspace: Workspace) -> Chains:
    """Runs of the chain over the fixture; tests only read them."""
    return Chains(workspace)


# The fixture names every entry by a tag; its bibliography key is the SHA-1 of it.
TAG_OF_KEY = {
    hashlib.sha1(f"E{n:02d}".encode()).hexdigest(): f"E{n:02d}" for n in range(1, 17)
}


def tag_of(entry_id: str) -> str:
    """The tag (E01 to E16) of an entry id of the fixture."""
    return TAG_OF_KEY[entry_id.rpartition("#")[2]]


Record = dict[str, Any]


def by_tag(records: list[dict[str, object]]) -> dict[str, Record]:
    """Index digest records by the tag of their entry."""
    return {tag_of(str(r["entry_id"])): r for r in records}


@pytest.mark.parametrize("variant", VARIANT_PARAMS)
def test_chain_matches_golden(chains: Chains, variant: Variant) -> None:
    # expects: for every entry, the resolved work, extraction, top candidates with
    # scores, match and exported ids equal the golden record of the variant
    run = chains.run(variant)
    assert_golden(EXPECTED / f"{variant.name}.digest.jsonl", digest(run))


def test_default_mode_output_matches_golden_bytes(chains: Chains) -> None:
    # expects: the output chunk files of the default run are byte-identical to the
    # committed ones, in the layout <year>/<chunk>.jsonl
    run = chains.run(DEFAULT)
    for files in run.chunks:
        year, name = files.output.parent.name, files.output.name
        golden = EXPECTED / "out" / "title_bm25" / year / name
        assert_golden(golden, files.output.read_text(encoding="utf-8"))


def test_every_retrieval_has_a_variant() -> None:
    # expects: the variants cover every retrieval variant, so none can be left out of
    # the golden chain
    assert {v.retrieval for v in VARIANTS} == {str(m) for m in RetrievalMode}


def test_default_decisions_of_the_fixture(chains: Chains) -> None:
    # expects: the default run links clean, tied, half-matching and changed top titles
    # and declines a placeholder, a failed extraction and a title without hit
    records = chains.records(DEFAULT)
    decided = {
        tag: (record["match"]["status"], record["match"]["work"])
        for tag, record in records.items()
    }
    assert decided["E05"] == ("ok", "openalex:W6")
    assert decided["E06"] == ("ok", "openalex:W8")  # the journal beats the preprint
    assert decided["E07"] == ("ok", "openalex:W9")  # the top title is not checked
    assert decided["E08"] == ("ok", "openalex:W11")  # no author gate
    assert decided["E09"] == ("no_match", None)
    assert decided["E10"] == ("no_match", None)  # placeholder title
    assert decided["E11"] == ("error", None)  # malformed cached reply
    assert decided["E13"] == (
        "ok",
        "openalex:W13",
    )  # the fold turns the ligature into ae
    assert decided["E15"] == ("ok", "openalex:W14")  # formula placeholder in the title


def test_resolved_entries_skip_extraction_and_retrieval(chains: Chains) -> None:
    # expects: an entry resolved by identifier (E01 to E03) has no extraction, a skipped
    # retrieval and the resolved work as its match; with the shortcut off the same
    # entries are found by title
    on = chains.records(DEFAULT)
    off = chains.records(NO_RESOLVE)
    for tag, work in (("E01", "W1"), ("E02", "W2"), ("E03", "W3")):
        assert on[tag]["resolved"] == work
        assert on[tag]["extract"] is None
        assert on[tag]["retrieval"]["status"] == "skipped"
        assert off[tag]["resolved"] is None
        assert off[tag]["match"] == {"status": "ok", "work": f"openalex:{work}"}
    assert on["E04"]["resolved"] is None  # the DOI of two works is ambiguous


def read_input_chunks(run: ChainRun) -> list[dict[str, Any]]:
    """The papers of the input chunks, in chunk order."""
    return [
        json.loads(line)
        for files in run.chunks
        for line in files.chunk.read_text(encoding="utf-8").splitlines()
    ]


def read_output_chunks(run: ChainRun) -> list[dict[str, Any]]:
    """The papers of the output chunks, in chunk order."""
    return [
        json.loads(line)
        for files in run.chunks
        for line in files.output.read_text(encoding="utf-8").splitlines()
    ]


def without_ids(paper: Mapping[str, object]) -> dict[str, object]:
    """A paper with the ``ids`` of its bibliography entries removed."""
    entries = paper.get("bib_entries")
    stripped = dict(paper)
    if isinstance(entries, dict):
        stripped["bib_entries"] = {
            key: {k: v for k, v in entry.items() if k != "ids"}
            for key, entry in entries.items()
        }
    return stripped


@pytest.mark.parametrize("variant", VARIANT_PARAMS)
def test_output_differs_from_input_only_in_ids(
    chains: Chains, variant: Variant
) -> None:
    # expects: the drop-in contract: same papers in the same order and every field equal
    # except bib_entries[*].ids, which has exactly the six unarXive keys for every entry
    run = chains.run(variant)
    before, after = read_input_chunks(run), read_output_chunks(run)
    assert [without_ids(p) for p in after] == [without_ids(p) for p in before]
    for paper in after:
        for entry in (paper.get("bib_entries") or {}).values():
            assert set(entry["ids"]) == IDS_KEYS


@pytest.mark.parametrize("variant", VARIANT_PARAMS)
def test_every_entry_has_exactly_one_decision(chains: Chains, variant: Variant) -> None:
    # expects: the decisions of a run, also for resolved and failed entries, name every
    # entry of its entries files exactly once
    run = chains.run(variant)
    decided = [r.entry_id for f in run.chunks for r in read_decisions(f.decisions)]
    entries = [e.entry_id for f in run.chunks for e in read_bib_entries(f.entries)]
    assert sorted(decided) == sorted(entries)


def candidate_detail(workspace: Workspace, level: str) -> dict[str, Decision]:
    """Run the default setting at a log level; return its results by entry tag."""
    variant = Variant(f"log_{level}", "title_bm25", log_level=level)
    run = run_chain(workspace, variant)
    return {
        tag_of(result.entry_id): result
        for files in run.chunks
        for result in read_decisions(files.decisions)
    }


def test_log_level_warning_keeps_no_candidates(workspace: Workspace) -> None:
    # expects: at WARNING a result carries neither candidates nor a summary
    results = candidate_detail(workspace, "warning")
    for result in results.values():
        assert result.candidates == ()
        assert result.candidate_summary == ()


def test_log_level_info_keeps_a_summary_of_every_candidate(
    workspace: Workspace,
) -> None:
    # expects: at INFO the two matched results (E04, E07) carry id and score of every
    # retrieved candidate and no full candidates; resolved entries carry none
    results = candidate_detail(workspace, "info")
    for tag in ("E04", "E07"):
        assert results[tag].candidates == ()
        first = next(s.work_id for s in results[tag].candidate_summary)
        assert first in {"W4", "W9"}
        assert len(results[tag].candidate_summary) == 3
    assert results["E04"].status is DecisionStatus.OK
    assert results["E07"].status is DecisionStatus.OK
    assert results["E01"].candidate_summary == ()


def test_log_level_debug_keeps_the_retrieved_candidates(workspace: Workspace) -> None:
    # expects: at DEBUG the matched results keep the retrieved candidates in retrieval
    # order with their scores and no summary
    results = candidate_detail(workspace, "debug")
    for tag in ("E04", "E07"):
        kept: tuple[Candidate, ...] = results[tag].candidates
        assert len(kept) == 3
        assert results[tag].candidate_summary == ()
        scores = [c.score or 0.0 for c in kept]
        assert scores == sorted(scores, reverse=True)
    assert results["E04"].candidates[0].work.work_id == "W4"
    assert results["E01"].candidates == ()


@pytest.mark.rust
@pytest.mark.skipif(not RUST_BINARY.is_file(), reason="index-builder not built")
def test_rust_index_gives_the_same_digest(tmp_path: Path) -> None:
    # expects: the chain over an index built by the Rust BuildIndex stage gives the
    # golden records of the Python index (scores within tolerance)
    rust = build_workspace(MINI, tmp_path, rust_builder=RUST_BINARY)
    run = run_chain(rust, DEFAULT)
    assert_golden(EXPECTED / f"{DEFAULT.name}.digest.jsonl", digest(run))
