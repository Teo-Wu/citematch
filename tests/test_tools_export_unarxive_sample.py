"""Tests for tools/dataset/ExportUnarxiveSample.py on a tiny synthetic dump.

The fixture holds a release manifest ``papers.tsv``, flat staging files for
the months 2000-01, 2015-01 and 2022-01, and a release corpus for those months
and for 2023-01, which is absent from the staging files.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import pytest
from golden import load_script

TOOL = Path(__file__).resolve().parent.parent / "tools/dataset/ExportUnarxiveSample.py"
HEADER = (
    "paper_id\tmonth\tparse\tsource_file\tmath\tdiscipline\tn_paragraphs"
    "\tn_bib_entries\tn_cite_spans\tn_links_unarxive2022\tn_links_falcon"
    "\tn_refs_with_identifier\tn_refs_to_corpus"
)
# Papers per month in the frame; 2023-01 lies below the floor of 4.
MONTHS = {1: 40, 1501: 60, 2201: 100, 2301: 3}
STAGING_MONTHS = (1, 1501, 2201)
EXCLUDED = ("astro-ph/0001001", "1501.00001")
OUTPUT = "unarxive_sample.jsonl.gz"


tool = load_script("tools", "dataset/ExportUnarxiveSample")


def get_ids(month: int) -> list[str]:
    """Return the paper ids of one month, old scheme before 2007."""
    count = MONTHS[month]
    if month < 700:
        return [f"astro-ph/{month:04d}{n:03d}" for n in range(1, count + 1)]
    return [f"{month:04d}.{n:05d}" for n in range(1, count + 1)]


def make_paper(paper_id: str, corpus: bool) -> dict[str, object]:
    """Build a fake paper; the corpus layout adds body text and matcher ids."""
    paper: dict[str, object] = {
        "paper_id": paper_id,
        "abstract": {"text": "dropped"},
        "metadata": {
            "id": paper_id,
            "title": "T " + paper_id,
            "abstract": "dropped",
            "categories": "cs.CL",
            "discipline": "Computer Science",
        },
        "bib_entries": {
            "k1": {
                "bib_entry_raw": "A. B. Title. doi:10.1234/abc.5",
                "contained_arXiv_ids": [],
                "contained_links": [],
                "ids": {"doi": "", "open_alex_id": ""},
            },
            "k2": {
                "bib_entry_raw": "C. D. Other. arXiv:2001.01234",
                "contained_arXiv_ids": ["2001.01234"],
                "contained_links": [],
                "ids": {"doi": "", "open_alex_id": ""},
            },
        },
    }
    if corpus:
        paper["body_text"] = [{"text": "dropped"}]
        paper["_provenance"] = {"parser": "x"}
        entries = paper["bib_entries"]
        assert isinstance(entries, dict)
        entries["k1"]["ids"] = {"doi": "10.1234/abc.5", "open_alex_id": "W1"}
    return paper


def get_source(month: int) -> str:
    """Return the source_file of a month, relative to the dataset directory."""
    year = tool.get_two_digit_year(month // 100)
    return f"corpus/{year}/{month:04d}.jsonl"


def write_jsonl(path: Path, papers: list[dict[str, object]]) -> None:
    """Write papers as JSON lines, creating the directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(p) + "\n" for p in papers))


@dataclass
class Dump:
    """The paths of the synthetic dump."""

    staging: Path
    frame: Path
    corpus: Path
    exclude: Path


@pytest.fixture
def dump(tmp_path: Path) -> Dump:
    """A synthetic manifest, staging tree and release corpus."""
    dataset = tmp_path / "dataset"
    staging = dataset / "flat"
    staging.mkdir(parents=True)
    rows = [HEADER]
    for month in MONTHS:
        ids = get_ids(month)
        parse = "unarxive2022" if month < 2300 else "reparse"
        rows += [
            f"{pid}\t{month}\t{parse}\t{get_source(month)}" + "\t0" * 9
            for pid in ids
        ]
        write_jsonl(dataset / get_source(month), [make_paper(p, True) for p in ids])
        if month in STAGING_MONTHS:
            papers = [make_paper(p, False) for p in ids]
            name = f"arXiv_src_{month:04d}_001.jsonl"
            if month == 1501:
                with gzip.open(staging / (name + ".gz"), "wt") as handle:
                    handle.write("".join(json.dumps(p) + "\n" for p in papers))
            else:
                write_jsonl(staging / name, papers)
    frame = tmp_path / "papers.tsv"
    frame.write_text("\n".join(rows) + "\n")
    exclude = tmp_path / "excluded.txt"
    exclude.write_text("# test\n" + "\n".join(EXCLUDED) + "\n")
    return Dump(staging, frame, dataset / "corpus", exclude)


def run_tool(dump: Dump, out: Path, *extra: str, corpus: bool = True) -> int:
    """Run the tool with small sizes and return the exit code."""
    argv = [
        str(dump.staging),
        "--papers-tsv", str(dump.frame),
        "--out-dir", str(out),
        "--exclude-file", str(dump.exclude),
        "--m-size", "30", "--floor", "4", "--pool-per-year", "10",
        "--pool-first-year", "2022", "--pool-last-year", "2023",
        *extra,
    ]  # fmt: skip
    if corpus:
        argv += ["--corpus-root", str(dump.corpus)]
    return int(tool.main(argv))


def run(
    dump: Dump, out: Path, *extra: str, corpus: bool = True
) -> list[dict]:  # type: ignore[type-arg]
    """Run the tool, expect success and return the written records."""
    assert run_tool(dump, out, *extra, corpus=corpus) == 0
    with gzip.open(out / OUTPUT, "rt") as handle:
        return [json.loads(line) for line in handle]


def read_manifest(out: Path) -> dict:  # type: ignore[type-arg]
    """Read the manifest of an output directory."""
    return dict(json.loads((out / (OUTPUT + ".manifest.json")).read_text()))


def get_stratum(manifest: dict, role: str, year: int) -> dict:  # type: ignore[type-arg]
    """Return the manifest row of one role and year."""
    for stratum in manifest["strata"]:
        if stratum["role"] == role and stratum["year"] == year:
            return dict(stratum)
    raise KeyError((role, year))


def test_month_year_uses_the_two_digit_rule() -> None:
    assert tool.get_month_year("1") == (1, 2000)
    assert tool.get_month_year("9108") == (9108, 1991)
    assert tool.get_month_year("2412") == (2412, 2024)
    assert tool.get_month_year("1513") is None
    assert tool.get_month_year("x") is None


def test_allocation_floor_and_rescale() -> None:
    sizes = tool.allocate({2000: 39, 2015: 59, 2022: 100, 2023: 3}, 30, 4)
    assert sizes == {2000: 5, 2015: 8, 2022: 13, 2023: 4}
    big = tool.allocate({y: 1000 * (y - 1990) for y in range(1991, 2025)}, 1500, 20)
    assert sum(big.values()) == 1500
    assert min(big.values()) == 20
    with pytest.raises(ValueError):
        tool.allocate({1: 5, 2: 5}, 7, 4)


def test_strata_weights_and_shortfall(dump: Dump, tmp_path: Path) -> None:
    records = run(dump, tmp_path / "o")
    manifest = read_manifest(tmp_path / "o")
    for year, target in {2000: 5, 2015: 8, 2022: 13, 2023: 4}.items():
        stratum = get_stratum(manifest, "M", year)
        assert stratum["target"] == target
        assert stratum["written"] == min(target, stratum["eligible"])
        assert stratum["weight"] == stratum["present"] / stratum["written"]
    short = get_stratum(manifest, "M", 2023)
    assert short["eligible"] == 3 and short["shortfall_frame"] == 1
    assert get_stratum(manifest, "M", 2000)["excluded"] == 1
    assert get_stratum(manifest, "pool", 2022)["written"] == 10
    assert get_stratum(manifest, "pool", 2023)["shortfall_frame"] == 7
    m = [r for r in records if "M" in r["roles"]]
    pool = [r for r in records if "pool" in r["roles"]]
    assert len(m) == 29 and len(pool) == 13
    for record in records:
        for role in record["roles"]:
            stratum = get_stratum(manifest, role, record["year"])
            assert record["weights"][role] == stratum["weight"]


def test_corpus_fills_absent_months_after_identity_test(
    dump: Dump, tmp_path: Path
) -> None:
    records = run(dump, tmp_path / "o")
    manifest = read_manifest(tmp_path / "o")
    sources = {r["paper_id"]: r["source"] for r in records}
    assert {s for p, s in sources.items() if p.startswith("2301.")} == {"corpus"}
    assert {s for p, s in sources.items() if not p.startswith("2301.")} == {
        "staging"
    }
    test = manifest["identity_test"]
    assert test["run"] and test["passed"]
    assert test["months"]["1501"]["compared"] == 50
    assert test["months"]["0001"]["identical"] == 40
    assert manifest["staging"]["frame_years_absent"] == [2023]
    assert manifest["corpus"]["used"]
    assert manifest["per_source"]["corpus"]["ids_stripped_entries"] == 3
    assert manifest["per_source"]["staging"].get("ids_stripped_entries", 0) == 0


def test_identity_failure_leaves_gap(dump: Dump, tmp_path: Path) -> None:
    path = dump.corpus / "2015/1501.jsonl"
    path.write_text(path.read_text().replace("A. B. Title", "A. B. Tidied"))
    records = run(dump, tmp_path / "o", "--accept-gaps")
    manifest = read_manifest(tmp_path / "o")
    assert not manifest["identity_test"]["passed"]
    month = manifest["identity_test"]["months"]["1501"]
    assert month["mismatch_examples"]
    diff = month["mismatch_diffs"][month["mismatch_examples"][0]]
    assert diff["keys_only_in_staging"] == [] == diff["keys_only_in_corpus"]
    assert diff["entries_differing_per_field"] == {"bib_entry_raw": 1}
    assert month["entries_differing_per_field"]["bib_entry_raw"] == 50
    assert {r["source"] for r in records} == {"staging"}
    assert get_stratum(manifest, "pool", 2023)["present"] == 0
    assert manifest["coverage"]["months_without_records"] == [2301]
    assert not manifest["corpus"]["used"]


def test_identity_failure_without_accept_stops(
    dump: Dump, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = dump.corpus / "2015/1501.jsonl"
    path.write_text(path.read_text().replace("A. B. Title", "A. B. Tidied"))
    assert run_tool(dump, tmp_path / "o") == 3
    assert "2301" in capsys.readouterr().err
    manifest = read_manifest(tmp_path / "o")
    assert manifest["status"] == "failed"
    assert not manifest["identity_test"]["passed"]
    assert manifest["identity_test"]["months"]["1501"]["mismatch_examples"]
    # The resolution is counted although the identity test failed.
    resolution = manifest["corpus"]["resolution_of_frame_papers_not_in_staging"]
    assert resolution["month"] == 3 and resolution["unresolved"] == 0
    assert not (tmp_path / "o" / OUTPUT).exists()


def test_truncated_staging_is_intersected_with_the_frame(
    dump: Dump, tmp_path: Path
) -> None:
    # Staging of 2022-01 stops after 60 of its 100 papers, as 2018 did.
    name = dump.staging / "arXiv_src_2201_001.jsonl"
    ids = get_ids(2201)[:60]
    write_jsonl(name, [make_paper(p, False) for p in ids])
    records = run(dump, tmp_path / "o", "--accept-gaps", corpus=False)
    manifest = read_manifest(tmp_path / "o")
    for role, target in (("M", 11), ("pool", 10)):
        stratum = get_stratum(manifest, role, 2022)
        assert stratum["eligible"] == 100 and stratum["present"] == 60
        assert stratum["written"] == stratum["selected"] == target
        assert stratum["shortfall_records"] == 0
        assert stratum["weight"] == 60 / target
    assert manifest["coverage"]["per_month"]["2201"] == {"frame": 100, "present": 60}
    assert set(manifest["coverage"]["months_without_records"]) == {2301}
    assert {r["paper_id"] for r in records if r["year"] == 2022} <= set(ids)


def test_months_outside_the_frame_years_are_not_gaps(
    dump: Dump, tmp_path: Path
) -> None:
    # The default frame starts in 2000, so a missing 1990s month is no gap.
    rows = dump.frame.read_text().splitlines()
    extra = "9901_001\t9901\treparse\tnone" + "\t0" * 9
    dump.frame.write_text("\n".join([*rows, extra]) + "\n")
    run(dump, tmp_path / "o", "--accept-gaps", corpus=False)
    manifest = read_manifest(tmp_path / "o")
    assert manifest["frame"]["years"] == [2000, 2024]
    assert manifest["frame"]["rows_outside_years"] == 1
    assert 9901 not in manifest["coverage"]["months_without_records"]
    # A wider range brings the month into the frame, and it is a gap.
    assert run_tool(dump, tmp_path / "w", "--frame-first-year", "1990") == 3
    wide = read_manifest(tmp_path / "w")
    assert wide["status"] == "failed"
    assert 9901 in wide["coverage"]["months_without_records"]


def test_missing_month_is_a_gap_and_fails_loudly(
    dump: Dump, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (dump.staging / "arXiv_src_2201_001.jsonl").unlink()
    assert run_tool(dump, tmp_path / "o", corpus=False) == 3
    err = capsys.readouterr().err
    assert "COVERAGE GAP" in err and "2201" in err and "2301" in err
    failed = read_manifest(tmp_path / "o")
    assert failed["status"] == "failed"
    assert failed["coverage"]["months_without_records"] == [2201, 2301]
    assert not failed["coverage"]["gaps_accepted"]
    assert not (tmp_path / "o" / OUTPUT).exists()
    run(dump, tmp_path / "ok", "--accept-gaps", corpus=False)
    manifest = read_manifest(tmp_path / "ok")
    assert manifest["coverage"]["months_without_records"] == [2201, 2301]
    assert manifest["coverage"]["gaps_accepted"]


def test_corpus_is_resolved_by_month_not_source_file(
    dump: Dump, tmp_path: Path
) -> None:
    lines = dump.frame.read_text().replace("corpus/", "stale/")
    dump.frame.write_text(lines)
    run(dump, tmp_path / "o")
    manifest = read_manifest(tmp_path / "o")
    assert manifest["corpus"]["used"]
    assert manifest["corpus"]["resolution"]["month"] == 3
    assert manifest["corpus"]["resolution"]["unresolved"] == 0


def test_without_corpus_root_staging_only(dump: Dump, tmp_path: Path) -> None:
    records = run(dump, tmp_path / "o", "--accept-gaps", corpus=False)
    manifest = read_manifest(tmp_path / "o")
    assert manifest["identity_test"]["run"] is False
    assert not any(r["paper_id"].startswith("2301.") for r in records)


def test_unresolvable_corpus_root_stops(
    dump: Dump, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    elsewhere = tmp_path / "x" / "y"
    code = run_tool(dump, tmp_path / "o", "--corpus-root", str(elsewhere), corpus=False)
    assert code == 2
    err = capsys.readouterr().err
    assert "not a directory" in err and str(elsewhere) in err
    assert not (tmp_path / "o").exists()


def test_no_excluded_id_in_frame_stops(dump: Dump, tmp_path: Path) -> None:
    dump.exclude.write_text("9999.99999\n")
    assert run_tool(dump, tmp_path / "o") == 2
    assert not (tmp_path / "o").exists()


def test_excluded_papers_are_never_drawn(dump: Dump, tmp_path: Path) -> None:
    ids = {r["paper_id"] for r in run(dump, tmp_path / "o")}
    assert not ids & set(EXCLUDED)


def test_records_are_stripped(dump: Dump, tmp_path: Path) -> None:
    for record in run(dump, tmp_path / "o"):
        assert set(record) == {
            "paper_id", "year", "month", "parse", "source", "roles", "weights",
            "categories", "discipline", "metadata", "bib_entries",
        }  # fmt: skip
        assert "abstract" not in record["metadata"]
        for entry in record["bib_entries"].values():
            assert set(entry) == {
                "bib_entry_raw", "contained_arXiv_ids", "contained_links",
            }  # fmt: skip


def test_manifest_records_frame_and_hashes(dump: Dump, tmp_path: Path) -> None:
    run(dump, tmp_path / "o")
    manifest = read_manifest(tmp_path / "o")
    frame = manifest["frame"]
    assert frame["rows"] == sum(MONTHS.values())
    assert frame["excluded_ids_in_frame"] == 2
    assert frame["sha256"] == hashlib.sha256(dump.frame.read_bytes()).hexdigest()
    assert frame["parse_per_year"]["2023"] == {"reparse": 3}
    assert frame["parse_per_year"]["2022"] == {"unarxive2022": 100}
    assert manifest["sizes"]["floor"] == 4
    assert manifest["seed"] == 42 and manifest["script_version"] == "6"
    assert manifest["status"] == "ok"
    data = (tmp_path / "o" / OUTPUT).read_bytes()
    assert manifest["output_sha256"] == hashlib.sha256(data).hexdigest()
    plain = gzip.decompress(data)
    assert manifest["payload_sha256"] == hashlib.sha256(plain).hexdigest()
    assert manifest["staging"]["ids_nonempty_entries"] == 0
    assert manifest["staging"]["schema_keys_seen"]["bib_entries"] == 200
    assert len(manifest["staging"]["files"]) == 3
    assert manifest["year_mismatch_id_vs_month"] == 0


def test_output_identical_for_any_worker_count(dump: Dump, tmp_path: Path) -> None:
    run(dump, tmp_path / "a", "--workers", "1")
    run(dump, tmp_path / "b", "--workers", "4")
    run(dump, tmp_path / "c", "--workers", "0")
    first = (tmp_path / "a" / OUTPUT).read_bytes()
    assert (tmp_path / "b" / OUTPUT).read_bytes() == first
    assert (tmp_path / "c" / OUTPUT).read_bytes() == first


def test_layout_guard_fails_fast_on_wrong_schema(
    dump: Dump, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paper = make_paper("2201.00001", True)
    (dump.staging / "arXiv_src_0001_000.jsonl").write_text(json.dumps(paper) + "\n")
    assert run_tool(dump, tmp_path / "o") == 2
    assert "does not look like the flat staging files" in capsys.readouterr().err


def test_frame_without_required_column_stops(dump: Dump, tmp_path: Path) -> None:
    text = dump.frame.read_text().replace("source_file", "source", 1)
    dump.frame.write_text(text)
    assert run_tool(dump, tmp_path / "o") == 2


def test_default_exclusion_file_is_current() -> None:
    root = TOOL.parent.parent.parent
    ids = tool.load_excluded(
        [
            root / "data/dev207/gold/labels.jsonl",
            root / "data/test89/gold/labels.jsonl",
        ],
        [],
    )
    silver = set()
    for path in (root / "runs/2026-11-03-silver-poc/sample").glob("*/*/*.jsonl"):
        for line in path.read_text().splitlines():
            if line.strip():
                silver.add(json.loads(line)["paper_id"])
    assert len(silver) == 346
    assert tool.load_id_file(tool.DEFAULT_EXCLUDE_FILE) == ids | silver
