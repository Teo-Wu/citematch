"""Tests of the synthetic target sampler: selection and safe resume.

The tool is loaded by path because nothing may import a tool by name.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from citematch.core.constants import (
    CORPUS_HASH_FILE,
    HASH_KEY,
    SYNTH_POOL_META_FILE,
    TYPE_SAMPLE_TARGETS,
)
from citematch.core.contracts import CheckError, OpenAlexId
from citematch.evaluation.closeness import ClosenessBin

ROOT = Path(__file__).parents[1]


def _load(name: str) -> ModuleType:
    path = ROOT / "tools" / "dataset" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tool = _load("SampleSyntheticTargets")


def _row(number: int, sample_class: str, closeness_bin: ClosenessBin) -> object:
    return tool.PoolRow(
        OpenAlexId(f"W{number}"),
        sample_class,
        0.1,
        closeness_bin,
        None,
        (OpenAlexId(f"W{number}"),),
        3,
        True,
    )


def _pool() -> list[object]:
    rows = []
    number = 0
    for sample_class in TYPE_SAMPLE_TARGETS:
        for closeness_bin in (ClosenessBin.B0, ClosenessBin.B1, ClosenessBin.B2):
            for _ in range(12):
                rows.append(_row(number, sample_class, closeness_bin))
                number += 1
    return rows


def _sample(count: int = 3) -> list[tuple[str, OpenAlexId]]:
    return [("journal", OpenAlexId(f"W{i}")) for i in range(count)]


def _index_dir(tmp_path: Path, corpus_hash: str) -> Path:
    directory = tmp_path / "index"
    directory.mkdir()
    (directory / CORPUS_HASH_FILE).write_text(json.dumps({HASH_KEY: corpus_hash}))
    return directory


def test_select_targets_is_deterministic() -> None:
    pool = _pool()
    titled = {row.work_id for row in pool}
    first, fill_first = tool.select_targets(pool, titled, 42)
    second, fill_second = tool.select_targets(pool, titled, 42)
    assert [(t.entry_id, t.row.work_id, t.is_present) for t in first] == [
        (t.entry_id, t.row.work_id, t.is_present) for t in second
    ]
    assert fill_first == fill_second
    assert first
    assert all(t.row.closeness_bin != ClosenessBin.B2 for t in first)
    assert len({t.row.work_id for t in first}) == len(first)


def test_resume_refuses_pool_of_another_index(tmp_path: Path) -> None:
    pool = tmp_path / "pool.jsonl"
    sample = _sample()
    index_a = _index_dir(tmp_path, "aaa")
    meta = tool.get_pool_meta(index_a, sample)
    pool.write_text(json.dumps(_row(0, "journal", ClosenessBin.B0).to_json()) + "\n")
    (tmp_path / SYNTH_POOL_META_FILE).write_text(json.dumps(meta))
    other = tmp_path / "other"
    other.mkdir()
    index_b = _index_dir(other, "bbb")
    with pytest.raises(CheckError, match="index_corpus_hash"):
        tool.build_pool(index_b, sample, pool, 1)


def test_resume_refuses_pool_of_another_sample(tmp_path: Path) -> None:
    pool = tmp_path / "pool.jsonl"
    index = _index_dir(tmp_path, "aaa")
    meta = tool.get_pool_meta(index, _sample(3))
    pool.write_text(json.dumps(_row(0, "journal", ClosenessBin.B0).to_json()) + "\n")
    (tmp_path / SYNTH_POOL_META_FILE).write_text(json.dumps(meta))
    with pytest.raises(CheckError, match="sample_sha256"):
        tool.build_pool(index, _sample(4), pool, 1)


def test_resume_refuses_pool_without_sidecar(tmp_path: Path) -> None:
    pool = tmp_path / "pool.jsonl"
    pool.write_text(json.dumps(_row(0, "journal", ClosenessBin.B0).to_json()) + "\n")
    with pytest.raises(CheckError, match=r"no pool\.meta\.json"):
        tool.build_pool(_index_dir(tmp_path, "aaa"), _sample(), pool, 1)


def test_complete_pool_without_sidecar_is_reused(tmp_path: Path) -> None:
    pool = tmp_path / "pool.jsonl"
    row = _row(0, "journal", ClosenessBin.B0)
    pool.write_text(json.dumps(row.to_json()) + "\n")
    assert tool.build_pool(None, _sample(1), pool, 1) == [row]


def test_cut_off_line_is_reported(tmp_path: Path) -> None:
    pool = tmp_path / "pool.jsonl"
    good = json.dumps(_row(0, "journal", ClosenessBin.B0).to_json())
    pool.write_text(good + '\n{"work_id": "W1", "cla')
    with pytest.raises(CheckError, match="line 2 is cut off"):
        tool.build_pool(None, _sample(), pool, 1)
