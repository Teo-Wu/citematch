"""Contract tests of the by-hand tool ``tools/dataset/ClassifyEntries.py``.

The tool is loaded by path because nothing may import a tool by name. The
language model is a fake client; no test uses the network.
"""

import csv
import json
from collections.abc import Mapping
from pathlib import Path

import pytest
from citematch.core.contracts import ExtractionAnswer, PermanentItemError
from golden import load_script

tool = load_script("tools", "dataset/ClassifyEntries")

RAWS = [
    "A. Archer, Quantum error correction with surface codes, Phys. Rev. A 86, "
    "032324 (2012).",
    "Phys. Rev. Lett. 75, 3969 (1995).",
    "arXiv:1706.03762",
    "S. Weinberg, The quantum theory of fields, Cambridge University Press, 1995.",
    "",
]


def _write_chunk(path: Path) -> None:
    papers = []
    for number, discipline in enumerate(["Physics", "Mathematics"]):
        bib = {
            f"b{i}": {"bib_entry_raw": raw} for i, raw in enumerate(RAWS[: 5 - number])
        }
        papers.append(
            {
                "paper_id": f"p{number}",
                "metadata": {"discipline": discipline},
                "bib_entries": bib,
            }
        )
    path.write_text("".join(json.dumps(p) + "\n" for p in papers), encoding="utf-8")


class _Fake:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        self.calls += 1
        return ExtractionAnswer('{"type": "journal"}', "fake", "fp")


def test_read_papers_skips_blank_entries_and_weights_by_refs(tmp_path: Path) -> None:
    # expects: blank entries are dropped and a limited paper weighs n_refs / used
    chunk = tmp_path / "c.jsonl"
    _write_chunk(chunk)
    entries = tool.read_papers([chunk], None, seed=1)
    assert len(entries) == 4 + 4
    assert {e.discipline for e in entries} == {"Physics", "Mathematics"}
    limited = tool.read_papers([chunk], 2, seed=1)
    assert len(limited) == 4
    assert {e.weight for e in limited if e.paper_id == "p0"} == {2.5}


def test_label_subsample_and_outputs_keep_the_sheet_blind(tmp_path: Path) -> None:
    # expects: the sheet shows raw strings only; the key maps items to entries
    chunk = tmp_path / "c.jsonl"
    _write_chunk(chunk)
    entries = tool.read_papers([chunk], None, seed=1)
    labels = {e.entry_id: tool.classify_entry(e.raw) for e in entries}
    client = _Fake()
    llm, drawn = tool.label_subsample(entries, labels, 1, 1, client, "m", 2)
    assert client.calls == len(drawn) == len(llm)
    report = tool.build_report(entries, labels, llm, None, 50, 1)
    assert report["n_entries"] == 8 and "llm_target" in report
    tool.write_outputs(tmp_path / "out", entries, labels, llm, drawn, report, 1)
    with (tmp_path / "out" / "handcheck_sheet.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["item", "raw", "true_type"]
    assert all(row[2] == "" for row in rows[1:]) and len(rows) == len(drawn) + 1
    key = json.loads((tmp_path / "out" / "handcheck_key.json").read_text())
    assert sorted(key) == sorted(str(i) for i in range(1, len(drawn) + 1))


def test_report_adds_calibrated_shares_for_a_hand_table(tmp_path: Path) -> None:
    # expects: a hand table with a row per predicted class gives calibrated shares
    chunk = tmp_path / "c.jsonl"
    _write_chunk(chunk)
    entries = tool.read_papers([chunk], None, seed=1)
    labels = {e.entry_id: tool.classify_entry(e.raw) for e in entries}
    table = {t.value: {t.value: 5} for t in tool.TargetType}
    report = tool.build_report(entries, labels, {}, table, 50, 1)
    assert "calibrated_target" in report and "llm_target" not in report


def test_cache_only_client_refuses_a_miss(tmp_path: Path) -> None:
    # expects: without an endpoint a missing answer is an error, not a fallback
    args = tool.build_parser().parse_args(
        ["--chunks", "x", "--out-dir", "y", "--model", "m",
         "--cache-dir", str(tmp_path), "--llm-per-stratum", "1"]
    )  # fmt: skip
    client = tool.make_client(args)
    with pytest.raises(PermanentItemError):
        client.complete({"model": "m", "messages": []})


def test_blank_entries_are_counted_and_reported(tmp_path: Path) -> None:
    # expects: the skipped blank entries are counted, so that the gap to a plain count
    # of bib_entries is explained
    chunk = tmp_path / "c.jsonl"
    _write_chunk(chunk)
    papers = [json.loads(line) for line in chunk.read_text("utf-8").splitlines()]
    total = sum(len(p["bib_entries"]) for p in papers)
    used = len(tool.read_papers([chunk], None, seed=1))
    assert tool.count_blank_entries([chunk]) == total - used == 1
    out = tmp_path / "out"
    assert tool.main(["--chunks", str(chunk), "--out-dir", str(out)]) == 0
    report = json.loads((out / "report.json").read_text("utf-8"))
    assert report["n_blank_entries_skipped"] == 1


def test_sheet_only_writes_the_blind_sheet_without_a_model(tmp_path: Path) -> None:
    # expects: --sheet-only needs no client, draws the same entries as the model run,
    # and leaves llm_target empty in the key
    chunk = tmp_path / "c.jsonl"
    _write_chunk(chunk)
    out = tmp_path / "out"
    args = ["--chunks", str(chunk), "--out-dir", str(out), "--llm-per-stratum", "1"]
    assert tool.main([*args, "--sheet-only"]) == 0
    with (out / "handcheck_sheet.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))
    assert len(rows) > 1 and all(row[2] == "" for row in rows[1:])
    key = json.loads((out / "handcheck_key.json").read_text("utf-8"))
    assert all(item["llm_target"] is None for item in key.values())
    report = json.loads((out / "report.json").read_text("utf-8"))
    assert "llm_target" not in report
    entries = tool.read_papers([chunk], None, seed=1)
    labels = {e.entry_id: tool.classify_entry(e.raw) for e in entries}
    _, drawn = tool.label_subsample(entries, labels, 1, 1, _Fake(), "m", 2)
    assert sorted(v["entry_id"] for v in key.values()) == sorted(drawn)
    with pytest.raises(tool.ConfigError):
        tool.main(
            ["--chunks", str(chunk), "--out-dir", str(tmp_path / "x"), "--sheet-only"]
        )


def _write_hpc_chunks(root: Path) -> list[Path]:
    # Three papers: an M paper of 2010, an M paper of 2023 and a pool paper of
    # 2023, plus an M paper of the excluded year 1998.
    specs = [
        ("a", 2010, ["M"], {"M": 10.0}),
        ("b", 2023, ["M"], {"M": 2.0}),
        ("c", 2023, ["pool"], {"pool": 5.0}),
        ("d", 1998, ["M"], {"M": 99.0}),
    ]
    chunks = []
    for paper_id, year, roles, weights in specs:
        chunk = root / str(year) / f"{paper_id}.jsonl"
        chunk.parent.mkdir(parents=True, exist_ok=True)
        paper = {
            "paper_id": paper_id,
            "year": year,
            "roles": roles,
            "weights": weights,
            "parse": "unarxive2022",
            "source": "staging",
            "metadata": {"discipline": "Physics"},
            "bib_entries": {f"b{i}": {"bib_entry_raw": RAWS[i]} for i in range(4)},
        }
        chunk.write_text(json.dumps(paper) + "\n", encoding="utf-8")
        chunks.append(chunk)
    return chunks


def test_design_role_weights_entries_and_drops_other_roles(tmp_path: Path) -> None:
    # expects: only papers of the role outside the excluded years remain, each entry
    # weighs HT weight times the paper's design weight
    chunks = _write_hpc_chunks(tmp_path)
    entries = tool.read_papers(chunks, None, seed=1)
    info = tool.read_paper_info(chunks)
    assert info["a"].era == "<=2022" and info["b"].era == ">=2023"
    kept = tool.apply_design_weights(entries, info, "M", frozenset({1998}))
    assert {e.paper_id for e in kept} == {"a", "b"}
    assert {e.paper_id: e.weight for e in kept} == {"a": 10.0, "b": 2.0}


def test_design_role_report_has_era_axis_and_entry_fields(tmp_path: Path) -> None:
    # expects: the report gives weighted era shares and per-era axes; entry rows carry
    # year, era, roles, parse and source
    chunks = _write_hpc_chunks(tmp_path)
    out = tmp_path / "out"
    args = ["--chunks", *map(str, chunks), "--out-dir", str(out), "--bootstrap", "20"]
    assert tool.main([*args, "--design-role", "M", "--exclude-years", "1998"]) == 0
    report = json.loads((out / "report.json").read_text("utf-8"))
    assert report["design_role"] == "M" and report["excluded_years"] == [1998]
    assert report["n_papers"] == 2
    era = report["era"]["shares"]
    assert era["<=2022"]["share"] == pytest.approx(10 / 12)
    assert set(report["by_era"]) == {"<=2022", ">=2023"}
    rows = [json.loads(x) for x in (out / "entries.jsonl").read_text().splitlines()]
    assert {(r["paper_id"], r["year"], r["era"]) for r in rows} == {
        ("a", 2010, "<=2022"),
        ("b", 2023, ">=2023"),
    }
    assert all(r["parse"] == "unarxive2022" and r["source"] == "staging" for r in rows)
    with pytest.raises(tool.ConfigError):
        tool.main([*args, "--exclude-years", "1998"])
