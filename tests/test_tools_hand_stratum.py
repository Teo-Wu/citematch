"""Tests of the by-hand tool ``tools/dataset/HandStratum.py``.

The tool is loaded by path because nothing may import a tool by name. No test
uses the network.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from citematch.core.contracts import (
    EntryId,
    KeyScheme,
    RecordFormatError,
    ResolvedWork,
    WorkKey,
)
from citematch.integration.prep import prepare_chunk
from citematch.storage.jsonl import write_resolved
from golden import load_script
from linking_helpers import titled_work

tool = load_script("tools", "dataset/HandStratum")
strata_tool = load_script("tools", "evaluation/EvaluateStrata")

OLD = "Phys. Rev. Lett. 75, 3969 (1995)."
THESIS = "J. Doe, PhD thesis, University of Nowhere (1999)."
UNPUBLISHED = "A. Smith, in preparation (2004)."
PLAIN = "A. Archer, Quantum error correction with surface codes, PRA 86, 1 (2012)."
WITH_ID = "J. Roe, Some title about things, arXiv:1706.03762"
RAWS = [OLD, THESIS, UNPUBLISHED, PLAIN, WITH_ID]


def _write_chunk(path: Path, n_papers: int = 8) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    papers = [
        {
            "paper_id": f"p{n}",
            "bib_entries": {f"b{i}": {"bib_entry_raw": r} for i, r in enumerate(RAWS)},
        }
        for n in range(n_papers)
    ]
    path.write_text("".join(json.dumps(p) + "\n" for p in papers), encoding="utf-8")


def _select(tmp_path: Path, seed: int = 1) -> Path:
    _write_chunk(tmp_path / "in" / "2005" / "c.jsonl")
    out = tmp_path / f"sheet{seed}"
    assert tool.main(["select", str(tmp_path / "in"), "--out", str(out),
                      "--seed", str(seed)]) == 0  # fmt: skip
    return out


def _rows(path: Path) -> list[dict[str, Any]]:  # parsed test JSON
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_selection_is_deterministic_and_filters_by_flag(tmp_path: Path) -> None:
    # expects: same seed gives byte-identical files; an entry with an arXiv id
    # or without a flag never gets selected; paper cap is respected
    one = _select(tmp_path, 1)
    again = tmp_path / "again"
    tool.main(["select", str(tmp_path / "in"), "--out", str(again), "--seed", "1"])
    for name in (tool.SHEET_NAME, tool.KEY_NAME):
        assert (one / name).read_bytes() == (again / name).read_bytes()
    key = _rows(one / tool.KEY_NAME)
    assert {r["raw"] for r in key} <= {OLD, THESIS, UNPUBLISHED}
    flags = {r["raw"]: r["flag"] for r in key}
    assert flags[THESIS] == "thesis" and flags[UNPUBLISHED] == "negative_cue"
    per_paper = {p: sum(r["paper_id"] == p for r in key) for p in {"p0", "p1"}}
    assert max(per_paper.values()) <= 3


def test_quota_and_paper_cap_limit_the_selection() -> None:
    # expects: quota 2 for a flag gives 2 entries, from different papers when
    # the cap is 1; the choice does not depend on the input order
    entries = [
        tool.HandEntry(f"p{i}#b", f"p{i}", "b", "2005", "x", (), (),
                       tool.EntryForm.TITLED, tool.TargetType.THESIS, "thesis")
        for i in range(6)
    ]  # fmt: skip
    quotas = (("thesis", 2),)
    chosen = tool.select_entries(entries, 7, quotas, 1)
    assert len(chosen) == 2
    assert tool.select_entries(entries[::-1], 7, quotas, 1) == chosen


def test_sheet_is_blind(tmp_path: Path) -> None:
    # expects: the sheet has item id and raw only; no flag, entry id, paper or
    # rule label in the file; the key and manifest are separate files
    out = _select(tmp_path)
    sheet = _rows(out / tool.SHEET_NAME)
    assert sheet and all(set(r) == {"item_id", "raw"} for r in sheet)
    text = (out / tool.SHEET_NAME).read_text(encoding="utf-8")
    for word in ("negative_cue", "thesis\"", "old_style", "p0#", "paper_id", "target"):
        assert word not in text
    assert "candidate" not in text and "decision" not in text
    assert (out / tool.README_NAME).exists() and (out / tool.MANIFEST_NAME).exists()
    with pytest.raises(Exception, match="already holds"):
        tool.main(["select", str(tmp_path / "in"), "--out", str(out), "--seed", "1"])


def _work(value: str) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, value)


def _judge(path: Path, items: list[str], verdicts: list[str]) -> Path:
    path.write_text(
        "".join(
            json.dumps({"item_id": i, "verdict": v}) + "\n"
            for i, v in zip(items, verdicts, strict=True)
        ),
        encoding="utf-8",
    )
    return path


def _merge(
    tmp_path: Path, sheet: Path, verdicts: list[list[str]]
) -> tuple[Path, list[str]]:
    key = _rows(sheet / tool.KEY_NAME)
    items = [str(r["item_id"]) for r in key]
    files = [
        _judge(tmp_path / f"j{n}.jsonl", items, v) for n, v in enumerate(verdicts)
    ]
    out = tmp_path / "merged"
    tool.main(["merge", *map(str, files), "--key", str(sheet / tool.KEY_NAME),
               "--out", str(out)])  # fmt: skip
    return out, items


def test_merge_keeps_unanimous_and_excludes_disagreement(tmp_path: Path) -> None:
    # expects: item 1 unanimous work -> positive; item 2 unanimous ABSENT ->
    # N2; item 3 two ids differ -> disagreement; item 4 one UNSURE ->
    # disagreement; the rest unanimous UNSURE -> in neither output
    sheet = _select(tmp_path)
    n = len(_rows(sheet / tool.SHEET_NAME))
    assert n >= 5
    rest = ["UNSURE"] * (n - 4)
    a = ["W1", "ABSENT", "W3", "W4", *rest]
    b = ["w1", "absent", "W9", "UNSURE", *rest]
    c = ["https://openalex.org/W1", "ABSENT", "W3", "W4", *rest]
    out, items = _merge(tmp_path, sheet, [a, b, c])
    labels = _rows(out / "gold" / "labels.jsonl")
    assert [r["work_id"]["value"] for r in labels] == ["W1"]
    strata = _rows(out / "strata.jsonl")
    assert sorted(r["class"] for r in strata) == sorted(
        [str(next(k["target"] for k in _rows(sheet / tool.KEY_NAME)
                  if k["item_id"] == items[0])), "N2"]
    )  # fmt: skip
    bad = _rows(out / "disagreements.jsonl")
    assert [r["item_id"] for r in bad] == items[2:4]
    stats = json.loads((out / "agreement.json").read_text(encoding="utf-8"))
    assert stats["kept_positive"] == 1 and stats["kept_negative"] == 1
    assert stats["disagreements"] == 2 and stats["unanimous_unsure"] == n - 4
    assert stats["pairwise_agreement"]["j0|j1"] == pytest.approx((n - 2) / n)
    assert 0.0 < stats["fleiss_kappa"] < 1.0
    papers = [r for f in (out / "in").rglob("hand.jsonl") for r in _rows(f)]
    assert sum(len(p["bib_entries"]) for p in papers) == 2


def test_merge_rejects_a_missing_or_invalid_verdict(tmp_path: Path) -> None:
    # expects: a judge file that skips an item or gives an unknown word is an error
    sheet = _select(tmp_path)
    items = [str(r["item_id"]) for r in _rows(sheet / tool.KEY_NAME)]
    short = _judge(tmp_path / "s.jsonl", items[1:], ["W1"] * (len(items) - 1))
    with pytest.raises(RecordFormatError):
        tool.read_judge_file(short, frozenset(items))
    wrong = _judge(tmp_path / "w.jsonl", items, ["maybe"] * len(items))
    with pytest.raises(RecordFormatError):
        tool.read_judge_file(wrong, frozenset(items))


def test_output_is_accepted_by_evaluate_strata(tmp_path: Path) -> None:
    # expects: toy merged output (positives and one negative) runs through
    # EvaluateStrata with a decision file; the negative counts as linked
    from citematch.core.contracts import (
        BibEntry,
        Decision,
        DecisionStatus,
        EntryId,
    )  # fmt: skip
    from citematch.storage.jsonl import (
        write_bib_entries,
        write_decisions,
        write_identity_buckets,
        write_version_classes,
    )  # fmt: skip

    sheet = _select(tmp_path)
    n = len(_rows(sheet / tool.SHEET_NAME))
    verdicts = ["ABSENT"] + [f"W{i}" for i in range(1, n)]
    out, _ = _merge(tmp_path, sheet, [verdicts] * 3)
    strata = _rows(out / "strata.jsonl")
    ids = [EntryId(str(r["entry_id"])) for r in strata]
    write_bib_entries(tmp_path / "e.jsonl", [BibEntry(i, "r", (), ()) for i in ids])
    write_version_classes(tmp_path / "c.jsonl", [])
    write_identity_buckets(tmp_path / "b.jsonl", [])
    labels = {r["entry_id"]: r["work_id"]["value"] for r in
              _rows(out / "gold" / "labels.jsonl")}  # fmt: skip
    write_decisions(
        tmp_path / "d.jsonl",
        [Decision(i, DecisionStatus.OK, _work(labels.get(i, "W0")))
         for i in ids],
    )  # fmt: skip
    (tmp_path / "dist.json").write_text(
        json.dumps({"rule_target": {"shares": {}}}), encoding="utf-8"
    )
    report = tmp_path / "report.json"
    argv = ["--entries", str(tmp_path / "e.jsonl"), "--decisions",
            str(tmp_path / "d.jsonl"), "--labels", str(out / "gold" / "labels.jsonl"),
            "--classes", str(tmp_path / "c.jsonl"), "--buckets",
            str(tmp_path / "b.jsonl"), "--strata", str(out / "strata.jsonl"),
            "--distribution", str(tmp_path / "dist.json"), "--resamples", "20",
            "--out", str(report)]  # fmt: skip
    assert strata_tool.main(argv) == 0
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["negative"]["falselink"]["value"] == pytest.approx(1.0)


def _write_silver_chunk(path: Path) -> None:
    bib = {
        "linked": {
            "bib_entry_raw": OLD,
            "contained_links": ["https://doi.org/10.1234/x"],
        },
        "arx": {"bib_entry_raw": THESIS, "contained_arXiv_ids": ["1706.03762"]},
        "resolved": {"bib_entry_raw": UNPUBLISHED},
        "free": {"bib_entry_raw": PLAIN},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"paper_id": "p0", "bib_entries": bib}) + "\n", encoding="utf-8"
    )


def test_entries_that_carry_a_resolvable_id_are_not_eligible(tmp_path: Path) -> None:
    # expects: an entry with a DOI link, an arXiv id field, or a place in a resolved
    # file is left out, a free entry stays
    chunk = tmp_path / "2005" / "c.jsonl"
    _write_silver_chunk(chunk)
    assert {e.bib_key for e in tool.read_entries([chunk])} == {"resolved", "free"}
    resolved = tmp_path / "resolved.jsonl"
    work = titled_work(1, "Some title about things")
    write_resolved(resolved, [ResolvedWork(EntryId("p0#resolved"), work)])
    ids = tool.read_resolved_ids([resolved])
    assert ids == {"p0#resolved"}
    assert {e.bib_key for e in tool.read_entries([chunk], ids)} == {"free"}
    out = tmp_path / "sheet"
    args = ["select", str(chunk), "--out", str(out), "--seed", "1"]
    assert tool.main([*args, "--resolved", str(resolved)]) == 0
    assert _rows(out / "sheet.jsonl") == []


def test_papers_of_the_dev_split_are_left_off_the_sheet(tmp_path: Path) -> None:
    from citematch.evaluation.sampling import Split, get_split

    # expects: no sheet item stems from a dev-split paper unless asked to keep them
    _write_chunk(tmp_path / "in" / "2005" / "c.jsonl", n_papers=30)
    papers = {f"p{n}" for n in range(30)}
    dev = {p for p in papers if get_split(1, p) is Split.DEV}
    assert dev and dev != papers
    kept: dict[str, set[str]] = {}
    for name, extra in (("drop", []), ("keep", ["--keep-dev-papers"])):
        out = tmp_path / name
        assert tool.main(["select", str(tmp_path / "in"), "--out", str(out),
                          "--seed", "1", *extra]) == 0  # fmt: skip
        key = _rows(out / tool.KEY_NAME)
        kept[name] = {str(r["entry_id"]).split("#")[0] for r in key}
    assert kept["drop"] and not kept["drop"] & dev
    assert kept["keep"] & dev


def test_merge_counts_version_twins_as_equal() -> None:
    # expects: W1 and W2 in one version class agree; W3 does not; the kept
    # verdict is the first judge's id; categories kappa is defined
    key = {"a": {"flag": "f"}, "b": {"flag": "f"}}
    judges = {
        "j0": {"a": "W2", "b": "W3"},
        "j1": {"a": "W1", "b": "W3"},
        "j2": {"a": "W1", "b": "ABSENT"},
    }
    classes = {"W1": "W1", "W2": "W1", "W3": "W3"}
    kept, bad, stats = tool.merge_verdicts(key, judges, classes)
    assert kept == {"a": "W2"} and list(bad) == ["b"]
    assert stats["version_aware"] is True
    plain, _, _ = tool.merge_verdicts(key, judges)
    assert plain == {}


def test_era_quotas_split_each_flag_quota_across_the_year_bins() -> None:
    # expects: a quota of 5 over the three bins is 2, 2, 1; each bin draws from its own
    # years; a short bin yields all it has and nothing moves to another bin; years
    # outside the bins are never taken
    assert tool.split_quota(5, 3) == [2, 2, 1]
    assert tool.get_era_bin("2005") == "2000-2009"
    assert tool.get_era_bin("2022") == "2010-2022"
    assert tool.get_era_bin("2024") == "2023-2024"
    assert tool.get_era_bin("1998") is None
    years = ["2001"] * 4 + ["2015"] * 4 + ["2023"] + ["1998"] * 4
    entries = [
        tool.HandEntry(f"p{i}#b", f"p{i}", "b", year, "x", (), (),
                       tool.EntryForm.TITLED, tool.TargetType.THESIS, "thesis")
        for i, year in enumerate(years)
    ]  # fmt: skip
    chosen = tool.select_entries(
        entries, 7, (("thesis", 5),), 3, tool.HAND_ERA_BINS
    )
    by_bin = Counter(tool.get_era_bin(e.year) for e in chosen)
    assert by_bin == {"2000-2009": 2, "2010-2022": 2, "2023-2024": 1}
    short = tool.select_entries(entries, 7, (("thesis", 9),), 3, tool.HAND_ERA_BINS)
    assert Counter(tool.get_era_bin(e.year) for e in short) == {
        "2000-2009": 3,
        "2010-2022": 3,
        "2023-2024": 1,
    }


def test_era_quota_manifest_records_cells_and_shortfalls(tmp_path: Path) -> None:
    # expects: with bins the manifest gives quota, count and shortfall per flag and bin;
    # the key names the year bin, roles, parse and source
    entries = [
        tool.HandEntry(f"p{i}#b", f"p{i}", "b", "2023", "x", (), (),
                       tool.EntryForm.TITLED, tool.TargetType.THESIS, "thesis",
                       ("M",), "unarxive2024_reparse", "staging")
        for i in range(2)
    ]  # fmt: skip
    quotas = (("thesis", 3),)
    chosen = tool.select_entries(entries, 7, quotas, 3, tool.HAND_ERA_BINS)
    out = tmp_path / "hand"
    tool.write_sheet(out, tool.order_sheet(chosen, 7), 7, quotas, tool.HAND_ERA_BINS)
    manifest = json.loads((out / tool.MANIFEST_NAME).read_text("utf-8"))
    cells = manifest["era_bins"]
    assert cells["quotas"] == {
        "thesis|2000-2009": 1,
        "thesis|2010-2022": 1,
        "thesis|2023-2024": 1,
    }
    assert cells["counts"]["thesis|2023-2024"] == 1
    assert cells["shortfalls"] == {"thesis|2000-2009": 1, "thesis|2010-2022": 1}
    key = _rows(out / tool.KEY_NAME)
    fields = {(r["era_bin"], tuple(r["roles"]), r["parse"], r["source"]) for r in key}
    assert fields == {("2023-2024", ("M",), "unarxive2024_reparse", "staging")}


def test_merged_chunks_keep_links_in_the_unarxive_object_format(
    tmp_path: Path,
) -> None:
    # expects: an item with a plain web link in contained_links is written by merge as a
    # list of objects, so the prep step reads the merged chunk and keeps the link
    chunk = tmp_path / "in" / "2005" / "c.jsonl"
    chunk.parent.mkdir(parents=True)
    link = "https://example.org/thesis.pdf"
    bib = {"b0": {"bib_entry_raw": THESIS, "contained_links": [{"url": link}]}}
    chunk.write_text(json.dumps({"paper_id": "p0", "bib_entries": bib}) + "\n")
    sheet = tmp_path / "sheet"
    assert tool.main(["select", str(tmp_path / "in"), "--out", str(sheet),
                      "--seed", "1", "--keep-dev-papers"]) == 0  # fmt: skip
    assert len(_rows(sheet / tool.SHEET_NAME)) == 1
    out, _ = _merge(tmp_path, sheet, [["ABSENT"]] * 3)
    entries = [e for f in (out / "in").rglob("*.jsonl") for e in prepare_chunk(f)]
    assert [e.contained_links for e in entries] == [(link,)]
