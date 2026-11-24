"""Tests of the tool ``GenerateSynthetic`` on a few hand-written targets.

The tool is loaded by path because nothing may import a tool by name. The
target works are given to ``run`` directly instead of an index, and the
targets, fabricated works and donor profiles are small files in a temporary
directory. No test touches the network.
"""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from citematch.core.contracts import CheckError, OpenAlexId, Work
from citematch.evaluation.fabricate import work_to_row
from citematch.evaluation.masking import find_mask_spans
from citematch.integration.prep import prepare_chunk
from citematch.storage.jsonl import read_labels
from golden import load_script

tool = load_script("tools", "dataset/GenerateSynthetic")

WORKS = {
    OpenAlexId("W1"): Work(
        work_id=OpenAlexId("W1"),
        title="Mobile and Immobile Effective-Mass-Particle Complexes",
        authors=("Murray A. Lampert",),
        venue="Physical Review Letters",
        year=1958,
        doi="10.1103/physrevlett.1.450",
        volume="1",
        first_page="450",
    ),
    OpenAlexId("W2"): Work(
        work_id=OpenAlexId("W2"),
        title="Rossby Wave Instability of Keplerian Accretion Disks",
        authors=("R. V. E. Lovelace", "Hui Li"),
        year=2021,
        doi="10.48550/arxiv.2101.01234",
    ),
    OpenAlexId("W3"): Work(
        work_id=OpenAlexId("W3"),
        title="Order and Fluctuations in Collective Dynamics",
        authors=("Daiki Nishiguchi",),
        venue="University of Tokyo",
        year=2017,
    ),
}
FABRICATED = Work(
    work_id=OpenAlexId("fabricated:synth-0000#b1"),
    title="Spiral Density Waves in Self-Gravitating Protoplanetary Disks",
    authors=("Ada Quinn", "Ben Roe"),
    venue="Astrophysical Journal",
    year=2020,
    doi="10.3847/1538-4357/ab0042",
    volume="881",
    first_page="17",
)
TARGETS = [
    ("synth-0000#b0", "W1", "journal", "B0", "present"),
    ("synth-0000#b1", "W2", "arxiv_preprint", "B2", "absent"),
    ("synth-0001#b0", "W3", "thesis", "B3", "present"),
]


def _profile(
    entry_id: str, donor_class: str, year: int, **changes: object
) -> dict[str, object]:
    row: dict[str, object] = {
        "entry_id": entry_id,
        "work_id": "W99",
        "form": "titled",
        "era": "<=2022" if year <= 2022 else ">=2023",
        "discipline": "Physics",
        "citing_year": year,
        "length": 80,
        "title": "verbatim",
        "title_typo_rate": 0.0,
        "title_word_edits": 0,
        "venue": "abbreviated",
        "author_format": "initials_surname",
        "authors_gold": 2,
        "authors_listed": 2,
        "et_al": False,
        "year": True,
        "volume": True,
        "pages": True,
        "latex_residue": 0,
        "formula_placeholders": 0,
        "cuts": 1,
        "cut_kinds": ["arxiv_prefix"],
        "artefacts": ["arxiv_word"],
        "class": donor_class,
    }
    row.update(changes)
    return row


def _write_lines(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _fabricated_row(entry_id: str, seed_work: str) -> dict[str, object]:
    return {
        "entry_id": entry_id,
        "seed_work": seed_work,
        "donor_work": "W8",
        "path": "first_prompt",
        "work": work_to_row(FABRICATED),
    }


@pytest.fixture()
def inputs(tmp_path: Path) -> tuple[Path, Path]:
    targets = tmp_path / "targets"
    _write_lines(
        targets / "targets.jsonl",
        [
            {"entry_id": e, "work_id": w, "class": c, "bin": b, "presence": p}
            for e, w, c, b, p in TARGETS
        ],
    )
    _write_lines(
        tmp_path / "fabricated" / "fabricated.jsonl",
        [_fabricated_row("synth-0000#b1", "W2")],
    )
    profiles = tmp_path / "profiles"
    _write_lines(
        profiles / "profiles.jsonl",
        [
            _profile("a#1", "journal", 2001, title="missing", cut_kinds=["doi"]),
            _profile("a#2", "journal", 2015, author_format="surname_initials"),
            _profile("b#1", "arxiv_preprint", 2023, author_format="full_name"),
            _profile("c#1", "thesis", 2019, venue="full", cut_kinds=[], artefacts=[]),
        ],
    )
    return targets, profiles


def _read(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _digest(out: Path) -> dict[str, str]:
    return {
        str(path.relative_to(out)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(out.rglob("*"))
        if path.is_file()
    }


def test_run_writes_the_set_byte_identically(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    # expects: two runs with the same seed give the same bytes in every file
    targets, profiles = inputs
    fab = tmp_path / "fabricated"
    tool.run(tmp_path / "one", targets, profiles, WORKS, 42, fab)
    tool.run(tmp_path / "two", targets, profiles, WORKS, 42, fab)
    assert _digest(tmp_path / "one") == _digest(tmp_path / "two")
    tool.run(tmp_path / "three", targets, profiles, WORKS, 7, fab)
    assert _digest(tmp_path / "one") != _digest(tmp_path / "three")


def test_run_outputs(inputs: tuple[Path, Path], tmp_path: Path) -> None:
    # expects: input in the silver layout, labels for present entries only,
    # expected answers, three-part strata, donor records, seeded manifest
    targets, profiles = inputs
    fab = tmp_path / "fabricated"
    out = tmp_path / "out"
    tool.run(out, targets, profiles, WORKS, 42, fab)

    chunks = sorted(out.glob("in/*/synth.jsonl"))
    entries = [entry for chunk in chunks for entry in prepare_chunk(chunk)]
    assert sorted(e.entry_id for e in entries) == [t[0] for t in TARGETS]
    for entry in entries:
        assert entry.raw and not find_mask_spans(entry.raw)
        assert "2101.01234" not in entry.raw and "10.1103" not in entry.raw
        assert "10.3847" not in entry.raw
    # The absent entry cites the fabricated work, not its seed W2.
    absent_raw = {str(e.entry_id): e.raw for e in entries}["synth-0000#b1"]
    assert "Spiral Density Waves" in absent_raw and "Quinn" in absent_raw
    assert "Rossby" not in absent_raw and "Lovelace" not in absent_raw
    # The paper synth-0000 lies in the latest citing year of its donors.
    assert {chunk.parent.name for chunk in chunks} >= {"2023"}

    labels = read_labels(out / "gold" / "labels.jsonl")
    assert {(str(lab.entry_id), lab.work_id.value) for lab in labels} == {
        ("synth-0000#b0", "W1"),
        ("synth-0001#b0", "W3"),
    }
    expected = {
        r["entry_id"]: r["expected"] for r in _read(out / "gold" / "expected.jsonl")
    }
    assert expected == {
        "synth-0000#b0": "W1",
        "synth-0000#b1": "unlinked",
        "synth-0001#b0": "W3",
    }

    strata = {r["entry_id"]: r for r in _read(out / "strata.jsonl")}
    absent = strata["synth-0000#b1"]
    assert absent["class"] == "arxiv_preprint|B2|absent"
    axes = absent["axes"]
    assert isinstance(axes, dict)
    assert (axes["type_class"], axes["bin"], axes["presence"]) == (
        "arxiv_preprint",
        "B2",
        "absent",
    )

    records = {r["entry_id"]: r for r in _read(out / "records.jsonl")}
    assert records["synth-0000#b1"]["donor"] == "b#1"
    assert records["synth-0001#b0"]["donor"] == "c#1"
    applied = records["synth-0001#b0"]["applied"]
    assert isinstance(applied, dict) and applied["venue"] == "full"
    assert records["synth-0000#b1"]["fabricated"] == {
        "work_id": "fabricated:synth-0000#b1",
        "seed_work": "W2",
        "donor_work": "W8",
        "path": "first_prompt",
        "title": FABRICATED.title,
    }
    assert "fabricated" not in records["synth-0000#b0"]
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["seed"] == 42
    assert set(manifest["inputs"]) == {
        "targets.jsonl",
        "fabricated.jsonl",
        "profiles.jsonl",
    }
    assert "strata.jsonl" in manifest["outputs"]
    counts = json.loads((out / "counts.json").read_text(encoding="utf-8"))
    assert counts["arxiv_preprint"]["B2"] == {"absent": 1}


def test_run_refuses_a_directory_with_a_manifest(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    # expects: a finished output directory is never overwritten
    targets, profiles = inputs
    fab = tmp_path / "fabricated"
    out = tmp_path / "out"
    tool.run(out, targets, profiles, WORKS, 42, fab)
    with pytest.raises(CheckError):
        tool.run(out, targets, profiles, WORKS, 42, fab)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [_fabricated_row("synth-0000#b1", "W7")],
        [
            _fabricated_row("synth-0000#b1", "W2"),
            _fabricated_row("synth-0000#b0", "W1"),
        ],
        [
            _fabricated_row("synth-0000#b1", "W2"),
            _fabricated_row("synth-0000#b1", "W2"),
        ],
        [{**_fabricated_row("synth-0000#b1", "W2"), "work": {"work_id": "W2"}}],
    ],
)
def test_fabricated_works_must_match_the_absent_targets(
    inputs: tuple[Path, Path], tmp_path: Path, rows: list[dict[str, object]]
) -> None:
    # expects: a missing, extra, repeated or foreign fabricated work, or a
    # seed that is not the target, stops the run
    targets, profiles = inputs
    fab = tmp_path / "fabricated"
    _write_lines(fab / "fabricated.jsonl", rows)
    with pytest.raises(CheckError):
        tool.run(tmp_path / "out", targets, profiles, WORKS, 42, fab)


def test_twins_render_silver_dev_works_with_other_donors(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    # expects: twins of the profile entries, never their own donor, present
    # only, sources listed, byte-identical rerun
    targets, profiles = inputs
    works = {
        OpenAlexId("W99"): replace(WORKS[OpenAlexId("W1")], work_id=OpenAlexId("W99"))
    }
    _write_lines(
        profiles / "profiles.jsonl",
        [
            _profile("a#1", "journal", 2001),
            _profile("a#2", "journal", 2015, title="missing"),
            _profile("a#3", "journal", 2016, venue="full"),
            _profile("b#1", "arxiv_preprint", 2023),
            _profile("b#2", "arxiv_preprint", 2024, cut_kinds=[]),
            _profile("c#1", "thesis", 2019, cut_kinds=[], artefacts=[]),
            _profile("c#2", "thesis", 2020, cut_kinds=[], artefacts=[]),
        ],
    )
    tool.run_twins(tmp_path / "one", targets, profiles, works, 42, count=3)
    tool.run_twins(tmp_path / "two", targets, profiles, works, 42, count=3)
    out = tmp_path / "one"
    assert _digest(out) == _digest(tmp_path / "two")
    records = _read(out / "records.jsonl")
    assert len(records) == 3
    for record in records:
        assert record["presence"] == "present" and record["bin"] == "unbinned"
        assert record["donor"] != record["source"]
    sources = _read(out / "sources.jsonl")
    assert [r["source"] for r in sources] == (
        (out / "silver_entries.txt").read_text(encoding="utf-8").split()
    )
    assert len(read_labels(out / "gold" / "labels.jsonl")) == 3
    with pytest.raises(CheckError):
        tool.run_twins(tmp_path / "three", targets, profiles, works, 42, count=30)
