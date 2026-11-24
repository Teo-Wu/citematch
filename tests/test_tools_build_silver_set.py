"""Tests of the tool ``BuildSilverSet``: masking, leakage, quotas and output layout.

The tool is loaded by path because nothing may import a tool by name. The
labels of the fixture come from the real ``resolve_entry`` over a real, tiny
index, so the leakage check is tested against the pipeline's own function.
"""

import dataclasses
import json
from pathlib import Path

import pytest
from citematch.core.contracts import (
    BibEntry,
    CheckError,
    ConfigError,
    Decision,
    DecisionStatus,
    EntryId,
    KeyScheme,
    OpenAlexId,
    ResolvedWork,
    TantivyIndex,
    Work,
    WorkKey,
)
from citematch.evaluation.sampling import Split
from citematch.integration.prep import prepare_chunk
from citematch.linking.resolve_ids import resolve_entry
from citematch.storage.jsonl import (
    read_labels,
    read_version_classes,
    write_bib_entries,
    write_decisions,
    write_identity_buckets,
    write_labels,
    write_resolved,
    write_version_classes,
)
from golden import load_script
from linking_helpers import make_index, titled_work

tool = load_script("tools", "dataset/BuildSilverSet")
evaluate = load_script("tools", "evaluation/Evaluate")
evaluate_strata = load_script("tools", "evaluation/EvaluateStrata")

ATTENTION = (
    "A. Vaswani, N. Shazeer, N. Parmar. Attention is all you need. Advances in "
    "Neural Information Processing Systems 30, 2017. arXiv:1706.03762 [cs.CL]"
)
LIGO = (
    "B. P. Abbott et al. Observation of gravitational waves from a binary black "
    "hole merger. Phys. Rev. Lett. 116, 061102 (2016). "
    "doi:10.1103/PhysRevLett.116.061102"
)
LIGO_DOI = "10.1103/PhysRevLett.116.061102"
ADS = (
    "J. Maldacena. The large N limit of superconformal field theories and "
    "supergravity. arXiv e-print hep-th/9711200"
)


def _bib(
    raw: str, arxiv: str | None = None, link: str | None = None
) -> dict[str, object]:
    """One bib entry as unarXive stores it, with the original matching result."""
    return {
        "bib_entry_raw": raw,
        "contained_arXiv_ids": (
            [{"id": arxiv, "text": arxiv, "start": 0, "end": 1}] if arxiv else []
        ),
        "contained_links": (
            [{"url": link, "text": link, "start": 0, "end": 1}] if link else []
        ),
        "ids": {"doi": "10.0/original", "arxiv_id": "9999.99999"},
    }


def _filler(n: int) -> dict[str, object]:
    """A journal entry of the same stratum as its siblings, with arXiv id ``n``."""
    return _bib(
        f"A. Author{n}. Some title number {n} about physics. J. Phys. A {n}, 12 "
        f"(2010). arXiv:2001.{n:05d}",
        f"2001.{n:05d}",
    )


def _write_sample(root: Path) -> None:
    papers = {
        Split.DEV: [
            (
                "2301.00001",
                "Physics",
                {
                    "b1": _bib(ATTENTION, "1706.03762"),
                    "b2": _bib(LIGO, link="https://doi.org/" + LIGO_DOI),
                    "b3": _bib(ADS, "hep-th/9711200"),
                    "b4": _bib("J. Smith, in preparation."),
                    "b5": _bib("X. Foo. Bar. J. Fake 1, 2 (2000). doi:10.9999/nothere"),
                },
            ),
        ],
        Split.TEST: [
            (
                "2402.00002",
                "Computer Science",
                {
                    "b1": _bib(
                        "K. Doe, PhD thesis, University of Nowhere (2010). "
                        "https://example.org/thesis.pdf"
                    ),
                    **{f"f{n}": _filler(n) for n in range(6)},
                },
            ),
        ],
    }
    for split, rows in papers.items():
        year = "2023" if split is Split.DEV else "2024"
        path = root / split.value / year / "chunk.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text(
            "".join(
                json.dumps(
                    {
                        "paper_id": paper_id,
                        "metadata": {"discipline": discipline},
                        "bib_entries": bib,
                        **(
                            {
                                "roles": ["M", "pool"],
                                "weights": {"M": 3.5, "pool": 1.5},
                                "parse": "unarxive2024_reparse",
                                "source": "staging",
                            }
                            if split is Split.DEV
                            else {}
                        ),
                    }
                )
                + "\n"
                for paper_id, discipline, bib in rows
            ),
            encoding="utf-8",
        )


def _index(tmp_path: Path) -> TantivyIndex:
    works = [
        titled_work(1, "Attention is all you need", arxiv_id="1706.03762"),
        titled_work(2, "Observation of gravitational waves", doi=LIGO_DOI.lower()),
        titled_work(3, "The large N limit", arxiv_id="hep-th/9711200"),
        *(
            titled_work(10 + n, f"Some title number {n}", arxiv_id=f"2001.{n:05d}")
            for n in range(6)
        ),
    ]
    return make_index(tmp_path, works)


class Fixture:
    """A sample, the resolved labels of the real function, and the index."""

    def __init__(self, tmp_path: Path) -> None:
        self.sample = tmp_path / "sample"
        _write_sample(self.sample)
        self.index = _index(tmp_path)
        entries = [
            e for _, c in tool.find_sample_chunks(self.sample) for e in prepare_chunk(c)
        ]
        self.resolved = [
            r for e in entries if (r := resolve_entry(e, self.index)) is not None
        ]
        self.resolved_path = tmp_path / "resolved.jsonl"
        write_resolved(self.resolved_path, self.resolved)
        self.tmp_path = tmp_path

    def build(
        self,
        name: str,
        per_stratum: int = 25,
        index: bool = True,
        verified: Path | None = None,
    ) -> Path:
        out = self.tmp_path / name
        manifest = tool.build_silver_set(
            self.sample,
            [self.resolved_path],
            out,
            seed=42,
            per_stratum=per_stratum,
            by_target=False,
            index=self.index if index else None,
            verified_negatives=verified,
        )
        (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return out


@pytest.fixture
def fx(tmp_path: Path) -> Fixture:
    return Fixture(tmp_path)


def _all_entries(out: Path) -> list[BibEntry]:
    return [e for c in sorted(out.glob("*/in/*/*.jsonl")) for e in prepare_chunk(c)]


def test_the_fixture_labels_come_from_the_real_resolve_function(fx: Fixture) -> None:
    # expects: the three id-bearing entries of the dev paper and the six fillers are
    # resolved, the rest is not
    assert len(fx.resolved) == 3 + 6


def test_masking_removes_ids_from_the_raw_string_and_the_structured_fields(
    fx: Fixture,
) -> None:
    # expects: the written input has no identifier text, empty contained fields and
    # blank ids, while the unmasked sample resolves
    out = fx.build("out")
    lines = [
        json.loads(line)
        for chunk in sorted(out.glob("*/in/*/*.jsonl"))
        for line in chunk.read_text("utf-8").splitlines()
    ]
    assert lines
    for paper in lines:
        for entry in paper["bib_entries"].values():
            assert entry["contained_arXiv_ids"] == []
            assert entry["contained_links"] == []
            assert set(entry["ids"].values()) == {""}
            for needle in ("arXiv:", "doi:", "e-print", "[cs.CL]", "1706", "10.1103"):
                assert needle not in entry["bib_entry_raw"]
    assert all(resolve_entry(e, fx.index) is None for e in _all_entries(out))
    unmasked = [
        e for _, c in tool.find_sample_chunks(fx.sample) for e in prepare_chunk(c)
    ]
    assert sum(resolve_entry(e, fx.index) is not None for e in unmasked) == 9


def test_the_leakage_assertion_uses_the_real_resolve_function(fx: Fixture) -> None:
    # expects: masked entries pass with the index; the unmasked sample fails, both by
    # the patterns and by resolve_entry
    out = fx.build("out")
    tool.check_leakage(_all_entries(out), fx.index)
    unmasked = [
        e for _, c in tool.find_sample_chunks(fx.sample) for e in prepare_chunk(c)
    ]
    with pytest.raises(CheckError, match="leak"):
        tool.check_leakage(unmasked, fx.index)
    hidden = BibEntry(EntryId("p#k"), "no pattern here", ("1706.03762",), ())
    assert resolve_entry(hidden, fx.index) is not None
    with pytest.raises(CheckError):
        tool.check_leakage([hidden], fx.index)


def test_residue_check_finds_what_the_mask_leaves_and_the_scrub_removes_it() -> None:
    # expects: e-print, doi:, arXiv:, category tags and mask-made dangling brackets are
    # residue before the scrub and gone after it
    for original in (
        "Foo. Bar. arXiv e-print 1706.03762",
        "Foo. Bar. doi: 10.1/x",
        "Foo. Bar. arXiv: Hep-Th/9711200",
        "Foo. Bar. (arXiv:1706.03762 [hep-th]",
    ):
        scrubbed = tool.mask_entry(original)
        assert tool.find_residue(original, scrubbed) == ()
    assert "eprint" in tool.find_residue("x", "Foo e-print")
    assert tool.find_residue("(a)", "(a") == ("dangling_bracket",)
    assert tool.find_residue("1) a", "1) a") == ()
    assert "arxiv_colon" in tool.find_residue("x", "arXiv: abc")


def test_label_check_drops_ambiguous_and_unsupported_labels(fx: Fixture) -> None:
    # expects: an entry named twice is dropped as ambiguous; a work that none of the
    # entry's identifiers names is dropped
    twice = fx.resolved[0]
    wrong = ResolvedWork(
        fx.resolved[1].entry_id, Work(OpenAlexId("W999"), doi="10.1/x")
    )
    path = fx.tmp_path / "bad.jsonl"
    write_resolved(path, [twice, twice, wrong, *fx.resolved[2:]])
    works, ambiguous = tool.read_label_works([path])
    assert ambiguous == frozenset({twice.entry_id})
    sources = tool.read_sample(tool.find_sample_chunks(fx.sample))
    result = tool.classify_sources(sources, works, ambiguous, by_target=False)
    assert result.rejected == {"ambiguous_label": 1, "label_not_in_string": 1}
    assert len(result.silver) == 7


def test_label_source_names_the_kind_of_identifier(fx: Fixture) -> None:
    # expects: the arXiv id of the string gives the contained or raw source, the DOI of
    # a link gives contained_doi
    out = fx.build("out")
    rows = {
        r["entry_id"]: r
        for r in map(
            json.loads, (out / "silver_meta.jsonl").read_text("utf-8").splitlines()
        )
    }
    assert rows["2301.00001#b1"]["label_source"] == "contained_arxiv"
    assert rows["2301.00001#b2"]["label_source"] == "contained_doi"
    assert rows["2301.00001#b1"]["found_arxiv_ids"] == ["1706.03762"]
    assert rows["2301.00001#b2"]["found_dois"] == ["10.1103/physrevlett.116.061102"]


def test_quotas_are_deterministic_and_independent_of_input_order(fx: Fixture) -> None:
    # expects: two runs and a run with reversed resolved rows keep the same entries, at
    # most the quota per stratum
    first = fx.build("a", per_stratum=2)
    second = fx.build("b", per_stratum=2)
    assert (first / "test/gold/labels.jsonl").read_bytes() == (
        second / "test/gold/labels.jsonl"
    ).read_bytes()
    sources = tool.read_sample(tool.find_sample_chunks(fx.sample))
    works, ambiguous = tool.read_label_works([fx.resolved_path])
    silver = tool.classify_sources(sources, works, ambiguous, False).silver
    kept = [s.source.entry.entry_id for s in tool.select_quota(silver, 2, 42)]
    reverse = [s.source.entry.entry_id for s in tool.select_quota(silver[::-1], 2, 42)]
    assert sorted(kept) == sorted(reverse)
    fillers = [e for e in kept if "#f" in e]
    assert len(fillers) == 2
    with pytest.raises(ConfigError, match="at least 1"):
        tool.select_quota(silver, 0, 42)


def test_output_layout_is_the_benchmark_layout_and_evaluate_accepts_it(
    fx: Fixture,
) -> None:
    # expects: each split has in/<year>/<split>.jsonl and gold/labels.jsonl, and
    # Evaluate scores perfect decisions with accuracy 1
    out = fx.build("out", per_stratum=3)
    assert (out / "dev/in/2023/dev.jsonl").is_file()
    assert (out / "test/in/2024/test.jsonl").is_file()
    assert (out / "strata.jsonl").is_file()
    labels = read_labels(out / "dev/gold/labels.jsonl")
    assert {line.entry_id for line in labels} == {
        "2301.00001#b1",
        "2301.00001#b2",
        "2301.00001#b3",
    }
    entries = prepare_chunk(out / "dev/in/2023/dev.jsonl")
    assert [e.entry_id for e in entries] == [line.entry_id for line in labels]
    write_bib_entries(fx.tmp_path / "e.jsonl", entries)
    write_decisions(
        fx.tmp_path / "d.jsonl",
        [Decision(line.entry_id, DecisionStatus.OK, line.work_id) for line in labels],
    )
    write_version_classes(fx.tmp_path / "classes.jsonl", [])
    write_identity_buckets(fx.tmp_path / "buckets.jsonl", [])
    code = evaluate.main(
        [
            "--entries", str(fx.tmp_path / "e.jsonl"),
            "--decisions", str(fx.tmp_path / "d.jsonl"),
            "--labels", str(out / "dev/gold/labels.jsonl"),
            "--classes", str(fx.tmp_path / "classes.jsonl"),
            "--buckets", str(fx.tmp_path / "buckets.jsonl"),
            "--out", str(fx.tmp_path / "metrics.json"),
        ]
    )  # fmt: skip
    assert code == 0
    metrics = json.loads((fx.tmp_path / "metrics.json").read_text("utf-8"))
    assert metrics["accuracy_version_aware"]["value"] == 1.0
    assert WorkKey(KeyScheme.OPENALEX, "W1") in {line.work_id for line in labels}


def test_negatives_are_unlabelled_cue_entries_without_ids_and_not_masked(
    fx: Fixture,
) -> None:
    # expects: only the in-preparation entry is listed (a URL or a thesis is no cue),
    # written as it is, and neither the unresolved DOI entry nor a labelled entry is
    out = fx.build("out")
    cues = {
        r["entry_id"]: r
        for r in map(
            json.loads, (out / "negatives/cues.jsonl").read_text("utf-8").splitlines()
        )
    }
    assert set(cues) == {"2301.00001#b4"}
    assert cues["2301.00001#b4"]["cues"] == ["in_preparation"]
    assert not (out / "negatives/gold").exists()
    negative_text = "".join(
        p.read_text("utf-8") for p in (out / "negatives/in").rglob("*.jsonl")
    )
    assert "J. Smith, in preparation." in negative_text
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["negatives"]["absence_from_openalex_verified"] is False


def test_the_tool_refuses_a_finished_directory_and_stray_resolved_entries(
    fx: Fixture,
) -> None:
    # expects: a second run into a directory with a manifest fails, and a resolved entry
    # outside the sample stops the build
    out = fx.build("out")
    with pytest.raises(CheckError, match="finished"):
        fx.build("out")
    stray = fx.tmp_path / "stray.jsonl"
    write_resolved(stray, [ResolvedWork(EntryId("9999.99999#zz"), titled_work(1, "x"))])
    with pytest.raises(CheckError, match="not in the sample"):
        tool.build_silver_set(
            fx.sample, [stray], fx.tmp_path / "other", 42, 2, False, None
        )
    assert out.is_dir()


def test_strata_file_has_the_evaluate_strata_format(fx: Fixture) -> None:
    # expects: silver rows carry the target type as class and the rule axes, negatives
    # are class N2 marked unverified, and every row has no gold label for N2
    out = fx.build("out", per_stratum=3)
    rows = [
        json.loads(line)
        for line in (out / "strata.jsonl").read_text("utf-8").splitlines()
    ]
    assert all(set(r) == {"entry_id", "class", "axes"} for r in rows)
    negatives = {r["entry_id"] for r in rows if r["class"] == "N2"}
    assert negatives == {"2301.00001#b4"}
    assert all(
        r["axes"] == {"verification": "unverified"} for r in rows if r["class"] == "N2"
    )
    silver = next(r for r in rows if r["entry_id"] == "2301.00001#b1")
    assert silver["axes"]["form"] == "titled"
    assert silver["class"] == silver["axes"]["rule_target"]
    labelled = {
        line.entry_id
        for s in ("dev", "test")
        for line in read_labels(out / s / "gold/labels.jsonl")
    }
    assert not negatives & labelled


def test_evaluate_strata_reads_the_strata_file_of_the_tool(fx: Fixture) -> None:
    # expects: EvaluateStrata accepts the output with perfect decisions for the labelled
    # entries and no link for the N2 entries, and reports no false links
    out = fx.build("out", per_stratum=3)
    labels = [
        line
        for s in ("dev", "test")
        for line in read_labels(out / s / "gold/labels.jsonl")
    ]
    write_labels(fx.tmp_path / "all_labels.jsonl", labels)
    rows = [
        json.loads(line)
        for line in (out / "strata.jsonl").read_text("utf-8").splitlines()
    ]
    classes = {r["class"] for r in rows if r["class"] != "N2"}
    share = 1 / len(classes)
    report = {
        "rule_target": {
            "shares": {c: {"share": share, "low": 0, "high": 1} for c in classes}
        }
    }
    (fx.tmp_path / "report.json").write_text(json.dumps(report), "utf-8")
    entries = _all_entries(out) + [
        e for c in sorted(out.glob("negatives/in/*/*.jsonl")) for e in prepare_chunk(c)
    ]
    write_bib_entries(fx.tmp_path / "e.jsonl", entries)
    write_decisions(
        fx.tmp_path / "d.jsonl",
        [Decision(line.entry_id, DecisionStatus.OK, line.work_id) for line in labels]
        + [
            Decision(EntryId(r["entry_id"]), DecisionStatus.NO_MATCH, None)
            for r in rows
            if r["class"] == "N2"
        ],
    )
    write_version_classes(fx.tmp_path / "classes.jsonl", [])
    write_identity_buckets(fx.tmp_path / "buckets.jsonl", [])
    code = evaluate_strata.main(
        [
            "--entries", str(fx.tmp_path / "e.jsonl"),
            "--decisions", str(fx.tmp_path / "d.jsonl"),
            "--labels", str(fx.tmp_path / "all_labels.jsonl"),
            "--classes", str(fx.tmp_path / "classes.jsonl"),
            "--buckets", str(fx.tmp_path / "buckets.jsonl"),
            "--strata", str(out / "strata.jsonl"),
            "--distribution", str(fx.tmp_path / "report.json"),
            "--resamples", "20",
            "--out", str(fx.tmp_path / "strata_metrics.json"),
        ]
    )  # fmt: skip
    assert code == 0
    assert (fx.tmp_path / "strata_metrics.json").is_file()


def test_scrub_removes_doi_url_words_broken_dois_and_retraction_notes() -> None:
    # expects: the three residue shapes of run R1 are flagged when present and are gone
    # after mask_entry
    cases = {
        "doi_url_words": "A. B, Phys. Rep. 627, 1 (2016). DOI. URL. A review",
        "broken_doi": "A. B, Proc. R. Soc. A 476 (2020) 10.1098/ rspa.2020.0115.",
        "retraction_note": (
            "A. B. Inhibition of x retraction in/. 2021.12505. Oncol. Lett., 2017."
        ),
    }
    for name, original in cases.items():
        assert name in tool.find_residue(original, original)
        scrubbed = tool.mask_entry(original)
        assert tool.find_residue(original, scrubbed) == ()
    assert "DOI" not in tool.mask_entry(cases["doi_url_words"])
    # The same words at the end of the string, without the final dot.
    no_dot = "A. B, Phys. Rep. 627, 1 (2016). DOI. URL"
    assert "doi_url_words" in tool.find_residue(no_dot, no_dot)
    assert "DOI" not in tool.mask_entry(no_dot)
    assert "rspa" not in tool.mask_entry(cases["broken_doi"])
    assert "12505" not in tool.mask_entry(cases["retraction_note"])
    assert "Oncol. Lett." in tool.mask_entry(cases["retraction_note"])


def test_leakage_check_counts_every_written_entry_once(fx: Fixture) -> None:
    # expects: the entries read back are the silver entries plus the negatives, with the
    # negatives not counted twice
    out = fx.build("out")
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    checked = manifest["leakage_check"]["entries_checked"]
    silver = sum(manifest["selected"].values())
    assert checked == silver + manifest["negatives"]["entries"]
    assert len(tool.read_output_entries(out)) == checked


def _write_hand_merge(root: Path) -> Path:
    """A HandStratum merge output with one ABSENT item and one positive."""
    (root / "in/2024").mkdir(parents=True)
    (root / "in/2024/hand.jsonl").write_text(
        json.dumps(
            {
                "paper_id": "2402.00002",
                "bib_entries": {
                    "b1": {"bib_entry_raw": "K. Doe, PhD thesis, Nowhere (2010)."},
                    "b2": {"bib_entry_raw": "A. Real. A real paper. J. X 1 (2000)."},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rows = [
        {"entry_id": "2402.00002#b1", "class": "N2", "axes": {}},
        {"entry_id": "2402.00002#b2", "class": "journal_article", "axes": {}},
    ]
    (root / "strata.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return root


def test_judge_verified_negatives_are_merged_and_replace_cue_negatives(
    fx: Fixture,
) -> None:
    # expects: the judged ABSENT item is written as verified input and as N2 row marked
    # judged, the judged positive is not, and the manifest counts it
    hand = _write_hand_merge(fx.tmp_path / "hand")
    out = fx.build("out", verified=hand)
    text = (out / "negatives/in/2024/verified.jsonl").read_text("utf-8")
    assert "PhD thesis, Nowhere" in text and "A real paper" not in text
    rows = [
        json.loads(line)
        for line in (out / "strata.jsonl").read_text("utf-8").splitlines()
    ]
    axes = {r["entry_id"]: r["axes"] for r in rows if r["class"] == "N2"}
    assert axes == {
        "2301.00001#b4": {"verification": "unverified"},
        "2402.00002#b1": {"verification": "judged"},
    }
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["negatives"]["verified_by_judges"] == 1
    assert manifest["negatives"]["entries"] == 1


def test_the_cue_list_is_limited_to_unpublished_style_cues() -> None:
    # expects: a URL, software, a thesis and "In WWW." are no cue, while in preparation,
    # submitted and private communication are
    for raw in (
        "A. B. Title. In WWW. 2010.",
        "http://example.org/x",
        "C. D. Toolbox for X. software, github",
        "E. F. PhD thesis, Univ. (2000)",
    ):
        assert tool.get_cues(raw) == ()
    assert tool.get_cues("G. H. Paper, submitted to Nature") == ("in_preparation",)
    assert tool.get_cues("I. J., private communication") == ("private_communication",)


def test_version_classes_link_a_gold_work_to_its_twin_records_in_the_index(
    fx: Fixture,
) -> None:
    # expects: a second record with the DOI of the gold work and a preprint record with
    # the arXiv id of an arXiv DOI become members, other classes stay alone, and without
    # an index every class is the gold alone
    works = [
        titled_work(1, "Attention is all you need", arxiv_id="1706.03762"),
        titled_work(2, "Observation of gravitational waves", doi=LIGO_DOI.lower()),
        titled_work(50, "Gravitational waves, journal record", doi=LIGO_DOI.lower()),
        titled_work(3, "The large N limit", arxiv_id="hep-th/9711200"),
        titled_work(51, "Large N preprint copy", arxiv_id="hep-th/9711200"),
        *(
            titled_work(10 + n, f"Some title number {n}", arxiv_id=f"2001.{n:05d}")
            for n in range(6)
        ),
    ]
    fx.index = make_index(fx.tmp_path / "twins", works)
    out = fx.build("out")
    classes = {
        c.gold.value: {m.value for m in c.members}
        for c in read_version_classes(out / "version_classes.jsonl")
    }
    assert classes["W2"] == {"W50"}
    assert classes["W3"] == {"W51"}
    assert classes["W1"] == set()
    assert set(classes) >= {"W1", "W2", "W3"}
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["version_classes"]["with_versions"] == 2
    plain = fx.build("plain", index=False)
    assert all(
        not c.members for c in read_version_classes(plain / "version_classes.jsonl")
    )


def test_era_is_an_axis_and_the_paper_fields_reach_the_meta_rows(fx: Fixture) -> None:
    # expects: strata rows carry the era axis; meta rows carry year, era, roles, design
    # weights, parse and source of the citing paper (empty where the sample has none);
    # the manifest counts class x era
    out = fx.build("out", per_stratum=3)
    rows = [json.loads(x) for x in (out / "strata.jsonl").read_text().splitlines()]
    assert {r["axes"]["era"] for r in rows if r["class"] != "N2"} == {">=2023"}
    meta = {
        m["entry_id"]: m
        for m in map(json.loads, (out / "silver_meta.jsonl").read_text().splitlines())
    }
    dev = meta["2301.00001#b1"]
    assert (dev["year"], dev["era"], dev["roles"]) == (2023, ">=2023", ["M", "pool"])
    assert dev["design_weights"] == {"M": 3.5, "pool": 1.5}
    assert (dev["parse"], dev["source"]) == ("unarxive2024_reparse", "staging")
    test = next(m for k, m in meta.items() if k.startswith("2402.00002#"))
    assert (test["roles"], test["design_weights"], test["parse"]) == ([], {}, None)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["by_era"] is False
    assert sum(manifest["selected_by_class_era"]["test"].values()) == 3
    assert all(k.endswith("|>=2023") for k in manifest["selected_by_class_era"]["dev"])


def test_by_era_applies_the_quota_per_era() -> None:
    # expects: get_era splits at the boundary year, and with by_era the era ends the
    # stratum name
    assert (tool.get_era(2022), tool.get_era(2023)) == ("<=2022", ">=2023")
    label = tool.classify_entry(ATTENTION)
    assert tool.get_stratum(label, "Physics", False, "<=2022").endswith("|<=2022")
    assert "<=2022" not in tool.get_stratum(label, "Physics", False)


def test_by_era_keeps_the_quota_in_each_era(fx: Fixture) -> None:
    # expects: with three fillers moved to 2010, a quota of 2 keeps 2 fillers per era
    # with by_era and 2 in all without it
    sources = [
        dataclasses.replace(s, year=2010) if s.bib_key in {"f0", "f1", "f2"} else s
        for s in tool.read_sample(tool.find_sample_chunks(fx.sample))
    ]
    works, ambiguous = tool.read_label_works([fx.resolved_path])
    for by_era, expected in ((True, 4), (False, 2)):
        silver = tool.classify_sources(sources, works, ambiguous, False, by_era).silver
        kept = tool.select_quota(silver, 2, 42)
        assert sum(1 for s in kept if s.source.bib_key.startswith("f")) == expected


def _multi_id_source(raw: str, arxiv: tuple[str, ...]) -> object:
    """A dev entry with the given raw string and contained arXiv ids."""
    entry = BibEntry(EntryId("2301.00009#m1"), raw, arxiv, ())
    return tool.SourceEntry(entry, Split.DEV, 2023, "m1", "Physics")


def _multi_id_index(tmp_path: Path) -> TantivyIndex:
    """Gold W2 (a DOI), its preprint twin W60, an unrelated W3 and W1."""
    return make_index(
        tmp_path / "multi",
        [
            titled_work(1, "Attention is all you need", arxiv_id="1706.03762"),
            titled_work(2, "Observation of gravitational waves", doi=LIGO_DOI.lower()),
            titled_work(
                60,
                "Gravitational waves preprint",
                doi=LIGO_DOI.lower(),
                arxiv_id="1602.03837",
            ),
            titled_work(3, "The large N limit", arxiv_id="hep-th/9711200"),
        ],
    )


def _classify_one(
    source: object, work: Work, index: TantivyIndex | None
) -> tuple[int, dict[str, int]]:
    entry_id = EntryId("2301.00009#m1")
    result = tool.classify_sources(
        [source], {entry_id: work}, frozenset(), False, index=index
    )
    return len(result.silver), dict(result.rejected)


def test_an_entry_whose_ids_name_one_version_class_is_kept(tmp_path: Path) -> None:
    # expects: the gold DOI plus an arXiv id that only names a record of the gold work's
    # class keeps the entry
    index = _multi_id_index(tmp_path)
    gold = titled_work(2, "Observation of gravitational waves", doi=LIGO_DOI.lower())
    source = _multi_id_source(
        "B. P. Abbott et al. Observation of gravitational waves. Phys. Rev. Lett. "
        f"116 (2016). doi:{LIGO_DOI} arXiv:1602.03837",
        ("1602.03837",),
    )
    assert _classify_one(source, gold, index) == (1, {})


def test_an_entry_whose_ids_name_different_works_is_rejected_and_counted(
    tmp_path: Path,
) -> None:
    # expects: a second arXiv id of an unrelated record rejects the entry as
    # ids_different_works, wherever it stands in the string
    index = _multi_id_index(tmp_path)
    gold = titled_work(1, "Attention is all you need", arxiv_id="1706.03762")
    for arxiv in (("1706.03762", "hep-th/9711200"), ("hep-th/9711200", "1706.03762")):
        source = _multi_id_source(
            "A. Vaswani et al. Attention. arXiv:1706.03762; see also hep-th/9711200",
            arxiv,
        )
        assert _classify_one(source, gold, index) == (0, {"ids_different_works": 1})


def test_an_unresolved_or_unchecked_further_id_is_rejected_and_counted(
    tmp_path: Path,
) -> None:
    # expects: an arXiv id that the index does not hold, or any further id without an
    # index, rejects as ids_unresolved; a lone own id is kept without an index
    index = _multi_id_index(tmp_path)
    gold = titled_work(1, "Attention is all you need", arxiv_id="1706.03762")
    raw = "A. Vaswani et al. Attention. arXiv:1706.03762 and arXiv:2999.00001"
    source = _multi_id_source(raw, ("1706.03762", "2999.00001"))
    assert _classify_one(source, gold, index) == (0, {"ids_unresolved": 1})
    other = _multi_id_source(raw, ("1706.03762", "hep-th/9711200"))
    assert _classify_one(other, gold, None) == (0, {"ids_unresolved": 1})
    alone = _multi_id_source("A. Vaswani. Attention. arXiv:1706.03762", ("1706.03762",))
    assert _classify_one(alone, gold, None) == (1, {})


def test_version_classes_are_built_from_the_gold_record_ids_only(
    tmp_path: Path,
) -> None:
    # expects: an id of another record found in the citing string does not join that
    # record to the gold work's class
    index = _multi_id_index(tmp_path)
    gold = titled_work(1, "Attention is all you need", arxiv_id="1706.03762")
    source = _multi_id_source(
        "A. Vaswani et al. Attention. arXiv:1706.03762", ("1706.03762",)
    )
    (silver,) = tool.classify_sources(
        [source], {EntryId("2301.00009#m1"): gold}, frozenset(), False, index=index
    ).silver
    widened = dataclasses.replace(
        silver, found=tool.FoundIds((("raw_arxiv", "hep-th/9711200"),))
    )
    (version_class,) = tool.get_version_classes([widened], index)
    assert version_class.members == ()


def test_judged_negatives_with_residue_are_counted_as_rejected(fx: Fixture) -> None:
    # expects: a judged ABSENT item that still shows residue is left out and counted as
    # judged_negative_residue
    hand = _write_hand_merge(fx.tmp_path / "hand")
    rows = [
        {"entry_id": "2402.00002#b1", "class": "N2", "axes": {}},
        {"entry_id": "2402.00002#b3", "class": "N2", "axes": {}},
    ]
    (hand / "strata.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    paper = json.loads((hand / "in/2024/hand.jsonl").read_text("utf-8"))
    paper["bib_entries"]["b3"] = {"bib_entry_raw": "C. D. Notes. arXiv: in prep."}
    (hand / "in/2024/hand.jsonl").write_text(json.dumps(paper) + "\n", "utf-8")
    papers, dropped = tool.read_verified_negatives(hand)
    assert dropped == 1 and len(papers) == 1
    out = fx.build("out", verified=hand)
    manifest = json.loads((out / "manifest.json").read_text("utf-8"))
    assert manifest["rejected"]["judged_negative_residue"] == 1
    assert manifest["negatives"]["verified_by_judges"] == 1
