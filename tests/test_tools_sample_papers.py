"""Tests of the keyed sampling in ``sampling`` and of the tool ``SamplePapers``.

The tool is loaded by path because nothing may import a tool by name.
"""

import json
from pathlib import Path

import pytest
from citematch.core.contracts import CheckError, ConfigError, RecordFormatError
from citematch.core.keyed_hash import get_key, get_unit
from citematch.evaluation.sampling import (
    Candidate,
    Split,
    get_chunk_year,
    get_quotas,
    get_split,
    merge_candidates,
)
from golden import load_script

SEED = 42


def _write_chunk(path: Path, ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"paper_id": i, "bib_entries": {"b1": {"bib_entry_raw": i}}} for i in ids]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def inputs(tmp_path: Path) -> Path:
    root = tmp_path / "in"
    _write_chunk(root / "2023" / "c1.jsonl", [f"2305.{n:05d}" for n in range(60)])
    _write_chunk(root / "2024" / "c2.jsonl", [f"2401.{n:05d}" for n in range(60)])
    _write_chunk(root / "2024" / "c3.jsonl", [f"2406.{n:05d}" for n in range(60)])
    return root


def _tree(path: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(path)): p.read_bytes()
        for p in sorted(path.rglob("*"))
        if p.is_file()
    }


def test_golden_keys() -> None:
    # expects: the keyed hash gives the same values on every machine.
    assert get_key(42, "split", "2401.00001") == 14939621064919118829
    assert get_key(42, "sample", "2401.00001") == 11866880095478042640
    assert get_key(7, "sample", "hep-th/9901001") == 749862374235532642
    assert get_unit(42, "split", "2401.00001") == 14939621064919118829 / 2**64


def test_purposes_and_seeds_are_independent() -> None:
    # expects: another seed or purpose gives another key, and a purpose
    # with the separator character is refused.
    base = get_key(1, "sample", "p")
    assert base != get_key(2, "sample", "p")
    assert base != get_key(1, "split", "p")
    with pytest.raises(ValueError):
        get_key(1, "a\x1fb", "p")


def test_quotas_add_up() -> None:
    # expects: 30 percent go to dev and the rest to test, without loss.
    assert get_quotas(100) == {Split.DEV: 30, Split.TEST: 70}
    quotas = get_quotas(7)
    assert sum(quotas.values()) == 7
    with pytest.raises(ConfigError):
        get_quotas(-1)


def test_chunk_year() -> None:
    # expects: the year comes from the directory, else from the chunk name.
    assert get_chunk_year(Path("x/2023/c.jsonl")) == "2023"
    assert get_chunk_year(Path("x/arXiv_src_2401_001.jsonl")) == "2024"
    assert get_chunk_year(Path("x/arXiv_src_9901_001.jsonl")) == "1999"
    with pytest.raises(ConfigError):
        get_chunk_year(Path("x/other.jsonl"))


def test_merge_is_order_independent_and_rejects_repeats() -> None:
    # expects: the merge keeps the lowest keys whatever the scan order, and a
    # paper that occurs in two scans is an error.
    quotas = {Split.DEV: 2, Split.TEST: 2}
    a = {Split.DEV: (Candidate(5, "a"), Candidate(9, "b")), Split.TEST: ()}
    b = {Split.DEV: (Candidate(1, "c"), Candidate(7, "d")), Split.TEST: ()}
    assert merge_candidates([a, b], quotas) == merge_candidates([b, a], quotas)
    assert [c.paper_id for c in merge_candidates([a, b], quotas)[Split.DEV]] == [
        "c",
        "a",
    ]
    with pytest.raises(CheckError):
        merge_candidates([a, a], quotas)


def test_one_and_four_workers_give_identical_bytes(
    inputs: Path, tmp_path: Path
) -> None:
    # expects: one worker and four workers write byte-identical output, also
    # when the chunks are named in another order.
    tool = load_script("tools", "dataset/SamplePapers")
    one, four = tmp_path / "one", tmp_path / "four"
    chunks = sorted(inputs.rglob("*.jsonl"))
    tool.sample_papers([inputs], one, SEED, 50, [], 1)
    tool.sample_papers(list(reversed(chunks)), four, SEED, 50, [], 4)
    assert _tree(one) == _tree(four)
    assert len(_tree(one)) > 3


def test_split_is_disjoint_and_sized(inputs: Path, tmp_path: Path) -> None:
    # expects: dev and test hold no common paper, the sizes are 30 and 70 of
    # 100, every paper lies in the split its own hash names, and the output
    # keeps the input order.
    tool = load_script("tools", "dataset/SamplePapers")
    out = tmp_path / "out"
    tool.sample_papers([inputs], out, SEED, 100, [], 2)
    ids: dict[Split, list[str]] = {}
    for split in Split:
        files = sorted((out / split.value).rglob("*.jsonl"))
        rows = [json.loads(x) for f in files for x in f.read_text().splitlines()]
        ids[split] = [row["paper_id"] for row in rows]
        assert ids[split] == sorted(ids[split])
        assert all(get_split(SEED, i) is split for i in ids[split])
    assert len(ids[Split.DEV]) == 30
    assert len(ids[Split.TEST]) == 70
    assert not set(ids[Split.DEV]) & set(ids[Split.TEST])
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["seed"] == SEED
    assert [len(v) for v in manifest["selected"].values()] == [30, 70]
    assert len(manifest["commit"]) == 40


def test_excluded_papers_and_shortage(inputs: Path, tmp_path: Path) -> None:
    # expects: papers with a gold label are never sampled, and a sample that
    # the inputs cannot fill is an error.
    tool = load_script("tools", "dataset/SamplePapers")
    labels = tmp_path / "labels.jsonl"
    banned = [f"2401.{n:05d}" for n in range(60)]
    labels.write_text(
        "".join(
            json.dumps(
                {
                    "entry_id": f"{i}#k",
                    "work_id": {"scheme": "openalex", "value": "W1"},
                }
            )
            + "\n"
            for i in banned
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    manifest = tool.sample_papers([inputs], out, SEED, 100, [labels], 1)
    chosen = {i for ids in manifest["selected"].values() for i in ids}
    assert len(chosen) == 100 and not chosen & set(banned)
    assert manifest["excluded_papers"] == 60
    with pytest.raises(CheckError):
        tool.sample_papers([inputs], tmp_path / "big", SEED, 500, [], 1)


def test_bad_line_names_file_and_line(tmp_path: Path) -> None:
    # expects: a line without paper_id raises a format error with its line.
    tool = load_script("tools", "dataset/SamplePapers")
    chunk = tmp_path / "2023" / "c.jsonl"
    chunk.parent.mkdir()
    chunk.write_text('{"paper_id": "a"}\n{"x": 1}\n', encoding="utf-8")
    with pytest.raises(RecordFormatError, match="missing or empty paper_id"):
        tool.sample_papers([chunk], tmp_path / "o", SEED, 1, [], 1)


def test_papers_without_entries_are_never_sampled(tmp_path: Path) -> None:
    # expects: papers with missing or empty bib_entries are skipped and do not
    # use up sample slots, and the manifest counts them.
    tool = load_script("tools", "dataset/SamplePapers")
    chunk = tmp_path / "2023" / "c.jsonl"
    chunk.parent.mkdir()
    rows: list[dict[str, object]] = [
        {"paper_id": f"p{n}", "bib_entries": {"b": {}}} for n in range(10)
    ]
    rows += [{"paper_id": "empty", "bib_entries": {}}, {"paper_id": "none"}]
    chunk.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    manifest = tool.sample_papers([chunk], tmp_path / "o", SEED, 10, [], 1)
    chosen = {i for ids in manifest["selected"].values() for i in ids}
    assert chosen == {f"p{n}" for n in range(10)}
    assert manifest["inputs"][0]["no_entries"] == 2
    with pytest.raises(CheckError):
        tool.sample_papers([chunk], tmp_path / "o2", SEED, 11, [], 1)


def test_manifest_keys_exclusion_files_by_path_not_name(
    inputs: Path, tmp_path: Path
) -> None:
    # expects: two label files with the same base name are two manifest entries
    tool = load_script("tools", "dataset/SamplePapers")
    paths: list[Path] = []
    for part in ("dev", "test"):
        path = tmp_path / part / "labels.jsonl"
        path.parent.mkdir()
        path.write_text(
            json.dumps(
                {
                    "entry_id": f"2401.{len(paths):05d}#k",
                    "work_id": {"scheme": "openalex", "value": "W1"},
                }
            )
            + "\n",
            encoding="utf-8",
        )
        paths.append(path)
    manifest = tool.sample_papers([inputs], tmp_path / "out", SEED, 10, paths, 1)
    files = manifest["exclusion_files"]
    assert len(files) == 2
    assert all(key.endswith("labels.jsonl") and key != "labels.jsonl" for key in files)
