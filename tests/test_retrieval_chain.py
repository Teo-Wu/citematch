"""Tests of the retrieval chain: parity with single variants, chaining, record.

The stage scripts run in process over the mini fixture (see
``tests/fixtures/mini/README.md``), once per variant, like the golden tests.
"""

from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import pytest
import yaml
from citematch.core.contracts import (
    ConfigError,
    Decision,
    DecisionStatus,
    EntryId,
    RetrievalMode,
)
from citematch.storage.jsonl import load_config, read_decisions
from golden import MINI, ChainRun, Variant, Workspace, build_workspace, run_chain

UNDECIDED = (DecisionStatus.NO_MATCH,)
CHAIN_STEPS: tuple[dict[str, object], ...] = (
    {"retrieval": "exact_title"},
    {"retrieval": "title_bm25"},
    {"retrieval": "biblio"},
)
SINGLE_STEPS = [
    pytest.param({"retrieval": "title_bm25"}, id="title_bm25"),
    pytest.param({"retrieval": "biblio"}, id="biblio"),
    pytest.param({"retrieval": "exact_title"}, id="exact_title"),
]


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    """The fixture's corpus, Python index and model cache; tests only read them."""
    return build_workspace(MINI, tmp_path_factory.mktemp("chain"))


def decisions_of(run: ChainRun) -> dict[EntryId, Decision]:
    """The decisions of all chunks of a run by entry id."""
    return {
        item.entry_id: item
        for files in run.chunks
        for item in read_decisions(files.decisions)
    }


def step_rows(run: ChainRun, kind: str) -> list[dict[str, object]]:
    """The lines of the given kind of all ``steps.jsonl`` files of a run."""
    rows: list[dict[str, object]] = []
    for files in run.chunks:
        for line in files.steps.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["kind"] == kind:
                rows.append(row)
    return rows


def single_variant(name: str, step: dict[str, object]) -> Variant:
    """A run configured with the single-step keys of ``step``."""
    return Variant(name, str(step["retrieval"]))


@pytest.mark.parametrize("step", SINGLE_STEPS)
def test_chain_of_one_step_reproduces_the_single_variant(
    workspace: Workspace, step: dict[str, object]
) -> None:
    # expects: a steps list with one item gives byte-identical decisions and candidate
    # lists as the single-step keys
    label = "_".join(f"{k}{v}" for k, v in step.items())
    legacy = run_chain(workspace, single_variant(f"legacy_{label}", step))
    chained = run_chain(
        workspace,
        Variant(f"chain1_{label}", str(step["retrieval"]), steps=(step,)),
    )
    for old, new in zip(legacy.chunks, chained.chunks, strict=True):
        assert old.decisions.read_bytes() == new.decisions.read_bytes()
        assert old.retrievals.read_bytes() == new.retrievals.read_bytes()
        assert old.output.read_bytes() == new.output.read_bytes()


@pytest.fixture(scope="module")
def chain_run(workspace: Workspace) -> ChainRun:
    """The run of the chain exact_title, title_bm25, biblio."""
    return run_chain(workspace, Variant("chain3", "chain", steps=CHAIN_STEPS))


def test_later_steps_retry_only_the_undecided_entries(
    workspace: Workspace, chain_run: ChainRun
) -> None:
    # expects: the decision of an entry is that of the first step that decides it, else
    # that of the last step; entries_in of a step is the number the steps before left as
    # no_match
    alone = [
        decisions_of(run_chain(workspace, single_variant(f"alone_{n}", step)))
        for n, step in enumerate(CHAIN_STEPS)
    ]
    chained = decisions_of(chain_run)
    for entry_id, decision in chained.items():
        first_decided = next(
            (d[entry_id] for d in alone if d[entry_id].status not in UNDECIDED),
            alone[-1][entry_id],
        )
        assert decision == first_decided, entry_id
    assert any(d[e].status in UNDECIDED for d in alone[:-1] for e in chained)
    rows = step_rows(chain_run, "step")
    steps_per_chunk = len(CHAIN_STEPS)
    assert [row["step"] for row in rows[:steps_per_chunk]] == [
        "exact_title",
        "title_bm25",
        "biblio",
    ]
    for chunk_index in range(len(chain_run.chunks)):
        chunk_rows = rows[chunk_index * steps_per_chunk :][:steps_per_chunk]
        for before, after in pairwise(chunk_rows):
            undecided = int(str(before["no_match"]))
            assert after["entries_in"] == undecided


def test_step_record_names_the_deciding_step_and_the_time(
    chain_run: ChainRun,
) -> None:
    # expects: every step line has a time and counts that add up to entries_in; every
    # entry is decided by resolve_ids, a step, or nobody, matching its final status
    for row in step_rows(chain_run, "step"):
        seconds = row["seconds"]
        assert isinstance(seconds, float) and seconds >= 0
        counts = [row[key] for key in ("ok", "no_match", "error")]
        assert sum(counts) == row["entries_in"]  # type: ignore[arg-type]
    final = decisions_of(chain_run)
    assigned = {
        EntryId(str(row["entry_id"])): row["decided_by"]
        for row in step_rows(chain_run, "entry")
    }
    assert set(assigned) == set(final)
    assert set(assigned.values()) <= {
        "resolve_ids", "exact_title", "title_bm25", "biblio", None,
    }  # fmt: skip
    assert "resolve_ids" in assigned.values()
    for entry_id, decided_by in assigned.items():
        assert (decided_by is None) == (final[entry_id].status in UNDECIDED)


# ---------------------------------------------------------------------- config


def write_config(path: Path, **extra: object) -> Path:
    """Write a valid config file with the given extra keys."""
    data: dict[str, object] = {
        "extract": {
            "prompt_version": 1,
            "model": "m",
            "cache_dir": "c",
        },
        "top_k": 3,
        "use_resolve_ids": True,
        "max_error_ratio": 0.25,
        "log_level": "warning",
        **extra,
    }
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_steps_are_read_in_order_with_their_own_settings(tmp_path: Path) -> None:
    # expects: the list keeps its order
    config = load_config(
        write_config(
            tmp_path / "c.yaml",
            steps=[
                {"retrieval": "exact_title"},
                {"retrieval": "biblio"},
                {"retrieval": "title_bm25"},
            ],
        )
    )
    steps = config.get_steps()
    assert [s.retrieval for s in steps] == [
        RetrievalMode.EXACT_TITLE,
        RetrievalMode.BIBLIO,
        RetrievalMode.TITLE_BM25,
    ]


def test_single_step_keys_make_a_chain_of_one(tmp_path: Path) -> None:
    # expects: the single-step key gives one step
    config = load_config(
        write_config(tmp_path / "c.yaml", retrieval="biblio")
    )
    (step,) = config.get_steps()
    assert step.retrieval is RetrievalMode.BIBLIO


@pytest.mark.parametrize(
    "extra",
    [
        {"steps": []},
        {"steps": [{"retrieval": "biblio"}, {"retrieval": "biblio"}]},
        {"steps": [{"retrieval": "biblio"}], "retrieval": "biblio"},
        {"steps": [{"mode": "biblio"}]},
        {"steps": [{"retrieval": "biblio", "metadata_min_match_ratio": 0.5}]},
    ],
)
def test_invalid_chains_are_config_errors(
    tmp_path: Path, extra: dict[str, object]
) -> None:
    # expects: empty or repeated steps, steps mixed with single-step keys, unknown step
    # keys and bad step values are rejected
    with pytest.raises(ConfigError):
        load_config(write_config(tmp_path / "c.yaml", **extra))


def test_production_chain_example_loads() -> None:
    # expects: the shipped dev207 production chain config is valid
    path = (
        Path(__file__).parents[1]
        / "runs"
        / "2026-10-18-dev207-final"
        / "config"
        / "gemma-chain_exact_title+title_bm25+biblio.yaml"
    )
    config = load_config(path)
    assert [s.retrieval.value for s in config.get_steps()] == [
        "exact_title",
        "title_bm25",
        "biblio",
    ]
