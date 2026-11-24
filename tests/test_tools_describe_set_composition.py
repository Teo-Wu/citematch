"""Contract tests of the by-hand tool ``tools/dataset/DescribeSetComposition.py``.

The tool is loaded by path because nothing may import a tool by name. The
fixtures are tiny files; no test reads a real record or the network.
"""

import json
from pathlib import Path

import pytest
from golden import load_script

tool = load_script("tools", "dataset/DescribeSetComposition")


def test_era_bin_groups_five_years() -> None:
    assert tool.era_bin(2000) == "2000-2004"
    assert tool.era_bin(2009) == "2005-2009"
    assert tool.era_bin(2024) == "2020-2024"
    assert tool.era_bin(1998) == "up to 1999"


def test_get_role_collapses_roles() -> None:
    assert tool.get_role(["M"]) == "M"
    assert tool.get_role(["pool"]) == "pool"
    assert tool.get_role(["pool", "M"]) == "both"
    with pytest.raises(ValueError, match="unexpected roles"):
        tool.get_role(["other"])


def test_count_cells_orders_by_size_and_fills_zero() -> None:
    table = tool.count_cells(
        [("a", "dev", "M"), ("b", "test", "pool"), ("b", "dev", "M")]
    )
    assert list(table) == ["b", "a"]
    assert table["b"]["dev/M"] == 1
    assert table["b"]["test/pool"] == 1
    assert table["b"]["all"] == 2
    assert table["a"]["test/all"] == 0


def _silver_rows() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    meta, strata = [], []
    for i, (part, roles, year) in enumerate(
        [("dev", ["M"], 2003), ("dev", ["pool"], 2016), ("test", ["M", "pool"], 2021)]
    ):
        entry = f"p{i}#k{i}"
        meta.append({"entry_id": entry, "split": part, "roles": roles, "year": year})
        axes = {"form": "titled", "identifier": "doi", "discipline": "Physics"}
        strata.append({"entry_id": entry, "class": "journal", "axes": axes})
    return meta, strata


def test_silver_composition_asserts_the_build_totals(monkeypatch) -> None:
    meta, strata = _silver_rows()
    counts = {
        "dev": 2,
        "dev/M": 1,
        "dev/pool": 1,
        "test": 1,
        "test/M": 1,
        "test/pool": 1,
    }
    with pytest.raises(AssertionError):
        tool.silver_composition(meta, strata, counts)
    monkeypatch.setattr(tool, "EXPECTED_SILVER_REFERENCES", {"dev": 2, "test": 1})
    monkeypatch.setattr(tool, "EXPECTED_SILVER_PAPERS", 3)
    report = tool.silver_composition(meta, strata, counts)
    assert report["references"]["by_part_role"]["test"]["both"] == 1
    assert report["papers"]["split_by_role"]["test"]["both"] == 1
    assert report["by_type"]["journal article"]["all"] == 3
    assert list(report["by_era_bin"]) == ["2000-2004", "2015-2019", "2020-2024"]


def _work(**fields: object) -> dict[str, object]:
    base = {
        "year": 2000,
        "venue": "V",
        "volume": "1",
        "first_page": "2",
        "doi": "d",
        "arxiv_id": None,
    }
    return base | fields


def test_synthetic_composition_counts_paths_and_missing_titles() -> None:
    targets = [
        {
            "entry_id": "s0",
            "class": "journal",
            "bin": "B0",
            "presence": "absent",
            "work_id": "W1",
            "closeness": 0.2,
        },
        {
            "entry_id": "s1",
            "class": "journal",
            "bin": "B1",
            "presence": "present",
            "work_id": "W2",
            "closeness": 0.6,
        },
    ]
    fabricated = [
        {
            "entry_id": "s0",
            "class": "journal",
            "bin": "B0",
            "path": "fallback",
            "seed_work": "W1",
            "donor_work": "W9",
            "work": _work(),
        },
    ]
    applied = {
        "title": "missing",
        "venue": "dropped",
        "year": True,
        "volume": False,
        "pages": True,
        "authors_listed": 1,
        "authors_total": 2,
        "et_al": True,
        "identifiers": ["doi"],
    }
    records = [
        {
            "entry_id": "s0",
            "class": "journal",
            "presence": "absent",
            "donor": "d0",
            "donor_era": "<=2022",
            "donor_discipline": "Physics",
            "style": "aps",
            "applied": applied,
        },
        {
            "entry_id": "s1",
            "class": "journal",
            "presence": "present",
            "donor": "d0",
            "donor_era": "<=2022",
            "donor_discipline": "Physics",
            "style": "aps",
            "applied": applied | {"title": "verbatim"},
        },
    ]
    pool = [
        {"work_id": "W9", "class": "journal", "bin": "B0", "has_title_words": True},
        {"work_id": "W5", "class": "journal", "bin": "B2", "has_title_words": True},
        {"work_id": "W6", "class": "journal", "bin": "B0", "has_title_words": False},
    ]
    report = tool.synthetic_composition(
        targets,
        fabricated,
        records,
        pool,
        profiles=[
            {"entry_id": "d0", "form": "titled"},
            {"entry_id": "d1", "form": "titled"},
        ],
        twin_records=[{"entry_id": "t0", "class": "journal", "donor": "d1"}],
        twin_sources=[{"entry_id": "t0", "source": "d0"}],
        silver_dev_ids=frozenset({"d0"}),
        scored_twin_sources=frozenset({"d0"}),
    )
    assert report["absent_titles"]["word_substitution"] == 1
    assert report["absent_titles"]["language_model"] == 0
    assert report["absent_other_fields"]["donor_in_pool_same_class_not_a_target"] == 1
    assert report["without_title"]["count"] == 1
    assert report["without_title"]["share"] == 0.5
    assert report["noise"]["distinct_donors"] == 1
    assert report["noise"]["pages_missing"] == 0
    assert report["noise"]["authors_cut_short"] == 2
    assert report["twins"]["scored_with_a_real_label"] == 1
    excluded = report["excluded_targets"]
    assert excluded["excluded_closeness_at_least_0_8"] == 1
    assert excluded["without_title_words"] == 1


def test_synthetic_composition_stops_on_a_donor_without_profile() -> None:
    targets = [
        {
            "entry_id": "s0",
            "class": "journal",
            "bin": "B0",
            "presence": "present",
            "work_id": "W1",
            "closeness": 0.1,
        }
    ]
    records = [
        {
            "entry_id": "s0",
            "class": "journal",
            "presence": "present",
            "donor": "x",
            "donor_era": "a",
            "donor_discipline": "b",
            "style": "c",
            "applied": {},
        }
    ]
    with pytest.raises(AssertionError, match="no profile"):
        tool.synthetic_composition(
            targets, [], records, [], [], [], [], frozenset(), frozenset()
        )


def test_real_composition_counts_untitled_references() -> None:
    gold = [
        {
            "paper_id": "p",
            "bib_key": "a",
            "year": 2012,
            "bib_entry_raw": "A. Archer, Quantum error correction with surface codes, "
            "Phys. Rev. A 86, 032324 (2012).",
        },
        {
            "paper_id": "p",
            "bib_key": "b",
            "year": 2012,
            "bib_entry_raw": "Phys. Rev. Lett. 75, 3969 (1995).",
        },
    ]
    extractions = {
        "llama": [
            {"entry_id": "p#a", "title": "Quantum error correction"},
            {"entry_id": "p#b", "title": None},
        ]
    }
    report = tool.real_composition(gold, extractions, frozenset({"p#b"}))
    assert report["no_usable_title"]["llama"] == {"count": 1, "share": 0.5}
    assert report["no_usable_title"]["record_list"]["count"] == 1
    assert report["year"] == {"2012": 2}


def test_write_outputs_writes_three_files(tmp_path: Path) -> None:
    tool.write_outputs(tmp_path, "x", {"a": {"r": {"c": 1}}, "n": 3})
    assert json.loads((tmp_path / "x.json").read_text())["n"] == 3
    assert "| r | 1 |" in (tmp_path / "x.md").read_text()
    assert (tmp_path / "x.txt").read_text().strip()
