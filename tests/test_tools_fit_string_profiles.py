"""Tests of the tool ``FitStringProfiles`` on small hand-written donors.

The tool is loaded by path because nothing may import a tool by name. The
fixtures are a few strings with their gold works, written into a temporary
silver directory of the same layout as the real one. No test touches the
network.
"""

import gzip
import json
from pathlib import Path

import pytest
from citematch.core.constants import PROFILE_MIN_CELL_DONORS
from citematch.core.contracts import ConfigError, OpenAlexId, Work
from golden import load_script

tool = load_script("tools", "dataset/FitStringProfiles")

PRL = Work(
    work_id=OpenAlexId("W1"),
    title="Mobile and Immobile Effective-Mass-Particle Complexes in Nonmetallic Solids",
    authors=("Murray A. Lampert",),
    venue="Physical Review Letters",
    year=1958,
    volume="1",
    first_page="450",
)
APJ = Work(
    work_id=OpenAlexId("W2"),
    title="Rossby Wave Instability of Keplerian Accretion Disks",
    authors=("R. V. E. Lovelace", "Hui Li", "Stirling A. Colgate", "A. F. Nelson"),
    venue="The Astrophysical Journal",
    year=1999,
    volume="513",
    first_page="805",
)


def _donor(masked: str, work: Work, original: str | None = None) -> object:
    return tool.Donor(
        entry_id="p#1",
        masked=masked,
        original=original,
        work=work,
        entry_class="journal",
        form="titled",
        era="<=2022",
        discipline="Physics",
        citing_year=2010,
    )


def _title(raw: str, title: str) -> str:
    match = tool.measure_title(raw, tool.get_tokens(raw), title)
    return str(match.status.value)


def test_title_statuses() -> None:
    # expects: each kind of title rendering gets its own status
    gold = "Observables in a Lattice Universe: the Cosmological Fitting Problem"
    assert _title(f"A. B, {gold}, CQG 30", gold) == "verbatim"
    assert _title(f"A. B, {gold.lower()}, CQG 30", gold) == "case_changed"
    assert _title("A. B, Observables in a lattice Universe, CQG", gold) == (
        "subtitle_dropped"
    )
    assert _title("A. B, Observables in a lattice Universe: the cosmo", gold) == (
        "truncated"
    )
    assert _title("A. B, Observables in a curved Universe: the fitting", gold) == (
        "word_edits"
    )
    assert _title("A. B, Phys. Rev. D 30, 1 (2013)", gold) == "missing"
    formula = "Global {{formula:ab12-cd}} polarization in nuclear collisions, PRC"
    blanked = tool.PROFILE_FORMULA_PATTERN.sub(lambda m: " " * len(m[0]), formula)
    match = tool.measure_title(
        formula,
        tool.get_tokens(blanked),
        "Global Λ polarization in nuclear collisions",
    )
    assert match.status.value == "formula"


def test_title_typo_rate_counts_character_edits() -> None:
    # expects: one wrong letter in the title gives one edit over its letters
    gold = "Finite size scaling of eigenstate thermalization"
    raw = "W. B, Finite size scaling of eigenstate thermalizatoin, PRE 89"
    match = tool.measure_title(raw, tool.get_tokens(raw), gold)
    letters = sum(len(word) for word in gold.split())
    assert match.typo_rate == pytest.approx(2 / letters)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("M. A. Lampert, Phys. Rev. Lett. 1, 450 (1958).", "initials_surname"),
        ("Lampert, M. A. 1958, Phys. Rev. Lett. 1, 450", "surname_initials"),
        ("Murray A. Lampert, Phys. Rev. Lett. 1, 450 (1958).", "full_name"),
        ("Lampert, Murray. 1958, Phys. Rev. Lett. 1, 450", "surname_given"),
        ("Lampert et al. 1958, Phys. Rev. Lett. 1, 450", "surname_only"),
        ("Phys. Rev. Lett. 1, 450 (1958).", "none"),
    ],
)
def test_author_formats(raw: str, expected: str) -> None:
    # expects: the format of the first found author is read from its context
    profile = tool.build_profile(_donor(raw, PRL))
    assert profile.author_format == expected


def test_author_list_and_et_al() -> None:
    # expects: the listed surnames are counted and "et al." is flagged
    profile = tool.build_profile(_donor("Lovelace, R. V. E., Li, H., et al. 1999", APJ))
    assert (profile.authors_gold, profile.authors_listed, profile.et_al) == (
        4,
        2,
        True,
    )


@pytest.mark.parametrize(
    ("raw", "work", "expected"),
    [
        ("M. A. Lampert, Physical Review Letters 1, 450 (1958).", PRL, "full"),
        ("M. A. Lampert, Phys. Rev. Lett. 1, 450 (1958).", PRL, "abbreviated"),
        ("Lovelace, R. V. E. 1999, ApJ, 513, 805", APJ, "abbreviated"),
        ("Lovelace, R. V. E., & Nelson, A. F. 1999, , 513, 805", APJ, "macro_lost"),
        ("Lovelace, R. V. E.: 1999, 513, 805.", APJ, "macro_lost"),
        ("Lovelace, R. V. E. Rossby wave instability, 1999", APJ, "dropped"),
    ],
)
def test_venue_statuses(raw: str, work: Work, expected: str) -> None:
    # expects: full, abbreviated, acronym, empty-slot and dropped venues differ
    assert tool.build_profile(_donor(raw, work)).venue == expected


def test_presence_of_year_volume_and_pages() -> None:
    # expects: year with a letter suffix counts; a missing gold value is None
    raw = "Lovelace, R. V. E. 1999a, ApJ, 513"
    profile = tool.build_profile(_donor(raw, APJ))
    assert (profile.year, profile.volume, profile.pages) == (True, True, False)
    no_venue = Work(work_id=OpenAlexId("W3"), title="A title of words", year=None)
    empty = tool.build_profile(_donor("X. Y, A title of words", no_venue))
    assert (empty.year, empty.volume, empty.pages, empty.venue) == (
        None,
        None,
        None,
        "no_gold",
    )


def test_masking_cuts_and_artefacts() -> None:
    # expects: the cuts are counted on the original, artefacts on the masked text
    original = "A. B, Some title, arXiv preprint arXiv:1810.04805, 2018."
    masked = "A. B, Some title, arXiv preprint, 2018."
    match = tool.measure_masking(original, masked)
    assert match.cuts == 1
    assert "arxiv_prefix" in match.kinds
    assert set(match.artefacts) == {"arxiv_word", "preprint_word"}
    assert tool.measure_masking(None, "X, , 513, 805").cuts is None
    assert tool.measure_masking(None, "X, , 513, 805").artefacts == ("empty_slot",)


def test_latex_residue_and_formula_placeholders() -> None:
    # expects: LaTeX commands and formula placeholders are counted apart
    raw = "A. B, The \\mathrm {C} model at {{formula:0a-1b}} GeV, PRL 1, 450"
    profile = tool.build_profile(_donor(raw, PRL))
    assert profile.latex_residue == 1
    assert profile.formula_placeholders == 1


def _profile(entry_class: str, discipline: str, n: int) -> list[object]:
    base = tool.build_profile(_donor("M. A. Lampert, PRL 1, 450 (1958).", PRL))
    return [
        tool.DonorProfile(
            **{
                **base.__dict__,
                "entry_id": f"{entry_class}{discipline}{i}",
                "entry_class": entry_class,
                "discipline": discipline,
            }
        )
        for i in range(n)
    ]


def test_summary_falls_back_for_small_cells() -> None:
    # expects: a small cell takes class and era, then class, and says which
    big = PROFILE_MIN_CELL_DONORS
    profiles = [
        *_profile("journal", "Physics", big),
        *_profile("journal", "Mathematics", 2),
        *_profile("thesis", "Physics", 3),
    ]
    summary = tool.build_summary(profiles, {"id_only": 4})
    cells = summary["cells"]
    assert cells["journal|<=2022|Physics"]["level"] == "class_era_discipline"
    assert cells["journal|<=2022|Mathematics"]["level"] == "class_era"
    assert cells["journal|<=2022|Mathematics"]["donors_used"] == big + 2
    assert cells["thesis|<=2022|Physics"]["level"] == "class"
    assert cells["thesis|<=2022|Physics"]["donors_used"] == 3
    assert summary["skipped_forms"] == {"id_only": 4}


def _write_silver(root: Path, split: str) -> tuple[Path, Path, Path]:
    silver = root / "silver"
    paper = {
        "paper_id": "1001.0001",
        "bib_entries": {
            "a": {"bib_entry_raw": "M. A. Lampert, Phys. Rev. Lett. 1, 450 (1958)."},
            "b": {"bib_entry_raw": "Lampert"},
        },
    }
    rows = {
        "a": ("titleless_journal", "W1"),
        "b": ("id_only", "W1"),
    }
    (silver / "dev" / "in" / "2010").mkdir(parents=True)
    (silver / "dev" / "gold").mkdir(parents=True)
    (silver / "dev" / "in" / "2010" / "dev.jsonl").write_text(json.dumps(paper) + "\n")
    labels, meta, strata, resolved = [], [], [], []
    for key, (form, work) in rows.items():
        entry_id = f"1001.0001#{key}"
        labels.append({"entry_id": entry_id, "work_id": {"value": work}})
        meta.append({"entry_id": entry_id, "split": split, "year": 2010})
        axes = {"form": form, "era": "<=2022", "discipline": "Physics"}
        strata.append({"entry_id": entry_id, "class": "journal", "axes": axes})
        work_record = {**PRL.__dict__, "authors": list(PRL.authors or ())}
        resolved.append({"entry_id": entry_id, "work": work_record})
    for name, records in (
        ("dev/gold/labels.jsonl", labels),
        ("silver_meta.jsonl", meta),
        ("strata.jsonl", strata),
    ):
        (silver / name).write_text("".join(json.dumps(r) + "\n" for r in records))
    resolved_dir = root / "resolve_ids" / "dev"
    (resolved_dir / "2010" / "hpc").mkdir(parents=True)
    (resolved_dir / "2010" / "hpc" / "resolved.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in resolved)
    )
    sample = root / "sample.jsonl.gz"
    original = {
        "paper_id": "1001.0001",
        "bib_entries": {
            "a": {
                "bib_entry_raw": "M. A. Lampert, Phys. Rev. Lett. 1, 450 (1958). "
                "doi:10.1103/PhysRevLett.1.450"
            }
        },
    }
    with gzip.open(sample, "wt", encoding="utf-8") as stream:
        stream.write(json.dumps(original) + "\n")
    return silver, resolved_dir, sample


def test_main_writes_profiles_without_strings(tmp_path: Path) -> None:
    # expects: one profile per donor form, no raw text, skipped forms counted
    silver, resolved, sample = _write_silver(tmp_path, "dev")
    out = tmp_path / "out"
    args = ["--silver", str(silver), "--resolved", str(resolved)]
    tool.main([*args, "--sample", str(sample), "--out", str(out)])
    rows = [json.loads(line) for line in (out / "profiles.jsonl").open()]
    assert len(rows) == 1
    assert rows[0]["class"] == "journal" and rows[0]["cuts"] == 1
    assert "Lampert" not in (out / "profiles.jsonl").read_text()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["skipped_forms"] == {"id_only": 1}
    assert summary["cells"]["journal|<=2022|Physics"]["level"] == "class"
    manifest = json.loads((out / "manifest.json").read_text())
    assert set(manifest["outputs"]) == {"profiles.jsonl", "summary.json"}


def test_main_refuses_entries_of_another_split(tmp_path: Path) -> None:
    # expects: a labelled entry whose silver record is not dev stops the tool
    silver, resolved, _ = _write_silver(tmp_path, "test")
    out = tmp_path / "out"
    with pytest.raises(ConfigError, match="dev split"):
        tool.main(
            ["--silver", str(silver), "--resolved", str(resolved), "--out", str(out)]
        )
