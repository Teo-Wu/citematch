"""Tests of the released-links comparison tools.

``ReleaseRequest.py``, ``ExportReleasedLinks.py`` (standalone, for the cluster),
``MakeReleasedDecisions.py`` and ``ScoreReleased.py`` are loaded by path.
"""

import gzip
import json
from pathlib import Path

import pytest
from citematch.core.contracts import (
    BucketId,
    Decision,
    DecisionStatus,
    GoldLabel,
    IdentityBucket,
    KeyScheme,
    VersionClass,
    WorkKey,
    make_entry_id,
)
from citematch.storage.jsonl import (
    read_decisions,
    write_decisions,
    write_identity_buckets,
    write_labels,
    write_version_classes,
)
from golden import load_script

request_tool = load_script("tools", "evaluation/ReleaseRequest")
export_tool = load_script("tools", "dataset/ExportReleasedLinks")
decisions_tool = load_script("tools", "evaluation/MakeReleasedDecisions")
score_tool = load_script("tools", "evaluation/ScoreReleased")

RAW = "A. Author, Some  Title, J. Phys. 1 (2000)"
IDS_OA = {"open_alex_id": "https://openalex.org/W1", "doi": "", "arxiv_id": ""}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def oa(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


@pytest.mark.parametrize("raw", [RAW, "", "äö  \n x", "a\tb"])
def test_both_sides_hash_a_string_alike(raw: str) -> None:
    # expects: the request tool and the standalone export script agree on both hashes
    assert request_tool.get_text_hashes(raw) == export_tool.get_text_hashes(raw)


def test_whitespace_changes_only_the_collapsed_hash_equal() -> None:
    # expects: exact hashes differ, collapsed hashes agree
    a = request_tool.get_text_hashes("a  b")
    b = request_tool.get_text_hashes("a b ")
    assert a[0] != b[0]
    assert a[1] == b[1]


def make_sample(path: Path) -> None:
    papers = [
        {
            "paper_id": "hep-ex/0012006",
            "parse": "unarxive2022",
            "bib_entries": {"k1": {"bib_entry_raw": RAW}, "k2": {"bib_entry_raw": "x"}},
        },
        {
            "paper_id": "2301.00001",
            "parse": "unarxive2024_reparse",
            "bib_entries": {"k1": {"bib_entry_raw": "y"}},
        },
    ]
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for paper in papers:
            handle.write(json.dumps(paper) + "\n")


def test_request_rows_follow_the_entry_years_and_carry_the_parse(
    tmp_path: Path,
) -> None:
    # expects: one row per entry, in order, with both hashes and the parse
    sample = tmp_path / "sample.jsonl.gz"
    make_sample(sample)
    years = tmp_path / "years.jsonl"
    write_jsonl(
        years,
        [
            {"entry_id": "2301.00001#k1", "year": 2023},
            {"entry_id": "hep-ex/0012006#k1", "year": 2000},
        ],
    )
    out = tmp_path / "request.jsonl.gz"
    assert (
        request_tool.main(
            ["--entries", str(years), "--sample", str(sample), "--out", str(out)]
        )
        == 0
    )
    with gzip.open(out, "rt", encoding="utf-8") as handle:
        rows = [json.loads(x) for x in handle]
    assert [r["paper_id"] for r in rows] == ["2301.00001", "hep-ex/0012006"]
    assert rows[1]["text_sha256"] == request_tool.get_text_hashes(RAW)[0]
    assert rows[0]["parse"] == "unarxive2024_reparse"


def test_request_hashes_the_unmasked_text_of_the_raw_source(tmp_path: Path) -> None:
    # expects: the hashes are those of the raw source, not of the masked sample
    sample = tmp_path / "sample.jsonl.gz"
    make_sample(sample)
    source = tmp_path / "gold.jsonl"
    unmasked = RAW + " doi:10.1000/x"
    write_jsonl(
        source,
        [{"paper_id": "hep-ex/0012006", "bib_key": "k1", "bib_entry_raw": unmasked}],
    )
    years = tmp_path / "years.jsonl"
    write_jsonl(years, [{"entry_id": "hep-ex/0012006#k1", "year": 2000}])
    out = tmp_path / "request.jsonl.gz"
    args = ["--entries", str(years), "--sample", str(sample), "--out", str(out)]
    assert request_tool.main([*args, "--raw-source", str(source)]) == 0
    with gzip.open(out, "rt", encoding="utf-8") as handle:
        rows = [json.loads(x) for x in handle]
    assert rows[0]["text_sha256"] == request_tool.get_text_hashes(unmasked)[0]
    assert rows[0]["text_sha256"] != request_tool.get_text_hashes(RAW)[0]
    other = tmp_path / "other.jsonl"
    write_jsonl(other, [{"paper_id": "x", "bib_key": "k", "bib_entry_raw": unmasked}])
    with pytest.raises(SystemExit):
        request_tool.main([*args, "--raw-source", str(other)])


def test_request_stops_on_an_entry_missing_from_the_sample(tmp_path: Path) -> None:
    # expects: SystemExit naming the missing entry
    sample = tmp_path / "sample.jsonl.gz"
    make_sample(sample)
    years = tmp_path / "years.jsonl"
    write_jsonl(years, [{"entry_id": "hep-ex/0012006#nokey", "year": 2000}])
    with pytest.raises(SystemExit):
        request_tool.main(
            [
                "--entries",
                str(years),
                "--sample",
                str(sample),
                "--out",
                str(tmp_path / "r.gz"),
            ]
        )


def test_export_gives_every_status(tmp_path: Path) -> None:
    # expects: found, whitespace-only, differs, key and paper missing; a paper in
    # the wrong month file is found by the fallback scan
    root = tmp_path / "corpus"
    (root / "2000").mkdir(parents=True)
    (root / "2015").mkdir()
    release = {
        "paper_id": "hep-ex/0012006",
        "bib_entries": {
            "ok": {"bib_entry_raw": RAW, "ids": IDS_OA},
            "ws": {"bib_entry_raw": RAW.replace("  ", " "), "ids": {}},
            "diff": {"bib_entry_raw": "other", "ids": IDS_OA},
        },
    }
    misplaced = {
        "paper_id": "1501.00009",
        "bib_entries": {"ok": {"bib_entry_raw": RAW, "ids": {}}},
    }
    write_jsonl(root / "2000" / "0012.jsonl", [release])
    write_jsonl(root / "2015" / "1502.jsonl", [misplaced])
    hashes = request_tool.get_text_hashes(RAW)
    request = [
        {
            "paper_id": p,
            "bib_key": k,
            "text_sha256": hashes[0],
            "text_ws_sha256": hashes[1],
        }
        for p, k in [
            ("hep-ex/0012006", "ok"),
            ("hep-ex/0012006", "ws"),
            ("hep-ex/0012006", "diff"),
            ("hep-ex/0012006", "gone"),
            ("1501.00002", "ok"),
            ("1501.00009", "ok"),
        ]
    ]
    request_path = tmp_path / "request.jsonl"
    write_jsonl(request_path, request)
    out = tmp_path / "export" / "setA.jsonl"
    assert (
        export_tool.main(
            [
                "--release",
                "2024",
                "--request",
                f"setA={request_path}",
                "--corpus-root",
                str(root),
                "--out-dir",
                str(tmp_path / "export"),
                "--workers",
                "1",
            ]
        )
        == 0
    )
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == [
        "found",
        "text_differs_whitespace_only",
        "text_differs",
        "key_missing",
        "paper_missing",
        "found",
    ]
    assert rows[0]["ids"]["open_alex_id"] == IDS_OA["open_alex_id"]
    assert {r["release"] for r in rows} == {"2024"}


def make_join_inputs(tmp_path: Path) -> tuple[Path, Path]:
    hashes = request_tool.get_text_hashes(RAW)
    keys = ["a", "b", "c", "d"]
    request = [
        {
            "paper_id": "p1",
            "bib_key": k,
            "text_sha256": hashes[0],
            "text_ws_sha256": hashes[1],
            "parse": "unarxive2022",
        }
        for k in keys
    ]
    export = [
        {"paper_id": "p1", "bib_key": "a", "status": "found", "ids": IDS_OA},
        {
            "paper_id": "p1",
            "bib_key": "b",
            "status": "text_differs_whitespace_only",
            "ids": {"open_alex_id": "", "doi": "10.1/x", "arxiv_id": ""},
        },
        {"paper_id": "p1", "bib_key": "c", "status": "text_differs", "ids": IDS_OA},
        {"paper_id": "p1", "bib_key": "d", "status": "paper_missing", "ids": {}},
    ]
    request_path, export_path = tmp_path / "req.jsonl", tmp_path / "exp.jsonl"
    write_jsonl(request_path, request)
    write_jsonl(export_path, export)
    return request_path, export_path


def run_decisions(tmp_path: Path, request: Path, export: Path) -> int:
    return decisions_tool.main(
        [
            "--request",
            str(request),
            "--export",
            str(export),
            "--out",
            str(tmp_path / "dec.jsonl"),
            "--join-out",
            str(tmp_path / "join.jsonl"),
            "--report-out",
            str(tmp_path / "report.json"),
        ]
    )


def test_decisions_join_losses_are_reported_not_decided(tmp_path: Path) -> None:
    # expects: a and b joined (ok / no_match), c and d lost, counts in the report
    request, export = make_join_inputs(tmp_path)
    assert run_decisions(tmp_path, request, export) == 0
    decisions = read_decisions(tmp_path / "dec.jsonl")
    assert [(str(d.entry_id), d.status) for d in decisions] == [
        ("p1#a", DecisionStatus.OK),
        ("p1#b", DecisionStatus.NO_MATCH),
    ]
    assert decisions[0].work_id == oa(1)
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["n_requested"] == 4
    assert report["n_joined"] == 2
    assert report["join_status"]["text_differs"] == 1
    assert report["join_status"]["paper_missing"] == 1
    assert report["n_not_linked_with_doi_or_arxiv_id"] == 1


def make_layer_inputs(tmp_path: Path) -> tuple[Path, Path]:
    request, export = make_join_inputs(tmp_path)
    w = "https://openalex.org/W"
    links = {
        "a": {
            "identifiers": [
                {"open_alex_id": "", "doi": "10.1/i"},
                {"open_alex_id": w + "5"},
            ],
            "unarxive2022": [{"open_alex_id": w + "2"}],
            "unarxive2024_falcon": [],
        },
        "b": {
            "identifiers": [],
            "unarxive2022": [{"open_alex_id": "", "doi": "10.1/y"}],
            "unarxive2024_falcon": [{"open_alex_id": w + "3"}],
        },
    }
    rows = [json.loads(x) for x in export.read_text(encoding="utf-8").splitlines()]
    for r in rows:
        if r["bib_key"] in links:
            r["links"] = links[r["bib_key"]]
    write_jsonl(export, rows)
    return request, export


def run_layer(tmp_path: Path, request: Path, export: Path, layer: str) -> list:
    argv = ["--request", str(request), "--export", str(export)]
    for flag, name in (("out", "dec"), ("join-out", "join"), ("report-out", "rep")):
        argv += [f"--{flag}", str(tmp_path / f"{name}-{layer}")]
    assert decisions_tool.main([*argv, "--layer", layer]) == 0
    return read_decisions(tmp_path / f"dec-{layer}")


@pytest.mark.parametrize(
    ("layer", "expected"),
    [
        ("identifiers", [oa(5), None]),
        ("unarxive2022", [oa(2), None]),
        ("unarxive2024_falcon", [None, oa(3)]),
        ("combined", [oa(1), None]),
    ],
)
def test_layer_choice_takes_the_first_row_with_an_open_alex_id(
    tmp_path: Path, layer: str, expected: list
) -> None:
    # expects: first row with an id wins; an empty layer or a row without id
    # gives no_match; combined follows the flat ids
    request, export = make_layer_inputs(tmp_path)
    decisions = run_layer(tmp_path, request, export, layer)
    assert [d.work_id for d in decisions] == expected
    report = json.loads((tmp_path / f"rep-{layer}").read_text(encoding="utf-8"))
    assert report["layer"] == layer


def test_layer_counts_a_doi_of_a_row_without_open_alex_id(tmp_path: Path) -> None:
    # expects: the 2022 row of b has only a DOI, counted as other ids only
    request, export = make_layer_inputs(tmp_path)
    run_layer(tmp_path, request, export, "unarxive2022")
    report = json.loads((tmp_path / "rep-unarxive2022").read_text(encoding="utf-8"))
    assert report["n_not_linked_with_doi_or_arxiv_id"] == 1


def test_layer_needs_links_in_the_export(tmp_path: Path) -> None:
    # expects: a named layer on an old export stops; combined works
    request, export = make_join_inputs(tmp_path)
    with pytest.raises(SystemExit):
        run_layer(tmp_path, request, export, "unarxive2022")
    assert len(run_layer(tmp_path, request, export, "combined")) == 2


def test_decisions_stop_on_an_incomplete_export(tmp_path: Path) -> None:
    # expects: SystemExit when a requested entry has no export line
    request, export = make_join_inputs(tmp_path)
    lines = export.read_text(encoding="utf-8").splitlines()
    export.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        run_decisions(tmp_path, request, export)


def test_scoring_pairs_both_systems_on_the_joined_entries(tmp_path: Path) -> None:
    # expects: only joined entries are scored; the release is right on a, citematch
    # on a and b; the groups follow the strata axes and the era bins
    request, export = make_join_inputs(tmp_path)
    run_decisions(tmp_path, request, export)
    ids = [make_entry_id("p1", k) for k in "abcd"]
    write_labels(tmp_path / "labels.jsonl", [GoldLabel(i, oa(1)) for i in ids])
    write_version_classes(tmp_path / "classes.jsonl", [VersionClass(oa(1), ())])
    write_identity_buckets(
        tmp_path / "buckets.jsonl", [IdentityBucket(BucketId("b1"), (oa(1),))]
    )
    write_decisions(
        tmp_path / "cm.jsonl",
        [Decision(i, DecisionStatus.OK, oa(1)) for i in ids[:2]]
        + [Decision(ids[2], DecisionStatus.OK, oa(9))],
    )
    write_jsonl(
        tmp_path / "strata.jsonl",
        [{"entry_id": str(i), "axes": {"identifier": "arxiv"}} for i in ids[:3]]
        + [{"entry_id": str(ids[3]), "axes": {"verification": "unverified"}}],
    )
    write_jsonl(
        tmp_path / "years.jsonl", [{"entry_id": str(i), "year": 2001} for i in ids]
    )
    out = tmp_path / "score.json"
    assert (
        score_tool.main(
            [
                "--request",
                str(request),
                "--join",
                str(tmp_path / "join.jsonl"),
                "--released",
                str(tmp_path / "dec.jsonl"),
                "--decisions",
                str(tmp_path / "cm.jsonl"),
                "--labels",
                str(tmp_path / "labels.jsonl"),
                "--classes",
                str(tmp_path / "classes.jsonl"),
                "--buckets",
                str(tmp_path / "buckets.jsonl"),
                "--strata",
                str(tmp_path / "strata.jsonl"),
                "--entry-years",
                str(tmp_path / "years.jsonl"),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_text(encoding="utf-8"))
    everything = result["scores"]["all"]
    assert everything["n"] == 2
    assert everything["released"]["correct"] == 1
    assert everything["released"]["unlinked"] == 1
    assert everything["citematch"]["correct"] == 2
    assert everything["paired"]["only_citematch"] == 1
    assert result["scores"]["identifier=arxiv"]["n"] == 2
    assert result["scores"]["era=2000-2014"]["n"] == 2
    assert result["coverage"]["all"]["requested"] == 4
    assert result["coverage"]["all"]["joined"] == 2
    # Without strata and entry years only the all-group and the parse groups stay.
    plain = tmp_path / "plain.json"
    argv = [
        "--request", str(request),
        "--join", str(tmp_path / "join.jsonl"),
        "--released", str(tmp_path / "dec.jsonl"),
        "--decisions", str(tmp_path / "cm.jsonl"),
        "--labels", str(tmp_path / "labels.jsonl"),
        "--classes", str(tmp_path / "classes.jsonl"),
        "--buckets", str(tmp_path / "buckets.jsonl"),
        "--label", "set 2024", "--out", str(plain),
    ]  # fmt: skip
    assert score_tool.main(argv) == 0
    result = json.loads(plain.read_text(encoding="utf-8"))
    assert result["label"] == "set 2024"
    assert sorted(result["scores"]) == ["all", "parse=unarxive2022"]


def test_falcon_focus_groups_the_linked_entries(tmp_path: Path) -> None:
    # expects: only entries with a falcon link; year, text and role groups
    focus = load_script("tools", "evaluation/FalconFocus")
    ids = [make_entry_id("p1", k) for k in "abc"]
    write_labels(tmp_path / "labels.jsonl", [GoldLabel(i, oa(1)) for i in ids])
    write_version_classes(tmp_path / "classes.jsonl", [VersionClass(oa(1), ())])
    write_identity_buckets(
        tmp_path / "buckets.jsonl", [IdentityBucket(BucketId("b1"), (oa(1),))]
    )
    write_decisions(
        tmp_path / "falcon.jsonl",
        [
            Decision(ids[0], DecisionStatus.OK, oa(1)),
            Decision(ids[1], DecisionStatus.OK, oa(9)),
            Decision(ids[2], DecisionStatus.NO_MATCH),
        ],
    )
    write_decisions(
        tmp_path / "cm.jsonl", [Decision(i, DecisionStatus.OK, oa(1)) for i in ids]
    )
    write_jsonl(
        tmp_path / "strata.jsonl",
        [
            {"entry_id": str(ids[0]), "axes": {"identifier": "arxiv"}},
            {"entry_id": str(ids[1]), "axes": {"identifier": "none"}},
        ],
    )
    years = [2023, 2010, 2024]
    write_jsonl(
        tmp_path / "years.jsonl",
        [{"entry_id": str(i), "year": y} for i, y in zip(ids, years, strict=True)],
    )
    write_jsonl(
        tmp_path / "meta.jsonl",
        [{"entry_id": str(i), "roles": ["M"]} for i in ids],
    )
    (tmp_path / "alias.tsv").write_text("", encoding="utf-8")
    out = tmp_path / "focus.json"
    argv = [
        "--released", str(tmp_path / "falcon.jsonl"),
        "--decisions", str(tmp_path / "cm.jsonl"),
        "--labels", str(tmp_path / "labels.jsonl"),
        "--classes", str(tmp_path / "classes.jsonl"),
        "--buckets", str(tmp_path / "buckets.jsonl"),
        "--version-groups", str(tmp_path / "vg.jsonl"),
        "--alias-map", str(tmp_path / "alias.tsv"),
        "--strata", str(tmp_path / "strata.jsonl"),
        "--entry-years", str(tmp_path / "years.jsonl"),
        "--meta", str(tmp_path / "meta.jsonl"),
        "--out", str(out),
    ]  # fmt: skip
    (tmp_path / "vg.jsonl").write_text("", encoding="utf-8")
    assert focus.main(argv) == 0
    groups = json.loads(out.read_text(encoding="utf-8"))
    assert groups["all"]["n"] == 2
    assert groups["all"]["falcon"] == {"correct": 1, "wrong": 1}
    assert groups["year=2023"]["n"] == 1
    assert groups["year=earlier"]["paired"]["only_citematch"] == 1
    assert groups["text=none"]["n"] == 1
    assert groups["role=M"]["n"] == 2
