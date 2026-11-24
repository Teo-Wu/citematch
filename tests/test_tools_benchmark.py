"""Tests of the by-hand benchmark tools.

Covers ``BuildBenchmarkInput`` and ``BuildIdentityBuckets``.

The tools are loaded by path because nothing may import a tool by name.
"""

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import pytest
from builders import work
from citematch.core.contracts import (
    IdentityBucket,
    KeyScheme,
    RecordFormatError,
    Work,
    WorkKey,
    make_entry_id,
)
from citematch.integration.prep import prepare_chunk
from citematch.storage.jsonl import read_identity_buckets, read_labels
from citematch.storage.records import work_to_dict
from golden import load_script

KEY_A = "a" * 40
KEY_B = "b" * 40
KEY_C = "c" * 40


def _write(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _gold_row(paper: str, year: int, key: str, work_id: str) -> dict[str, object]:
    return {
        "paper_id": paper,
        "year": year,
        "bib_key": key,
        "bib_entry_raw": "unmasked text with doi 10.1/x",
        "gold_openalex_id": work_id,
        "gold_target_status": "found",
    }


def _masked_row(paper: str, key: str, text: str) -> dict[str, object]:
    return {"entry_id": f"{paper}#{key}", "bib_entry": text, "masked": True}


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    gold = _write(
        tmp_path / "gold.jsonl",
        [
            _gold_row("1809.00001", 2018, KEY_A, "W1"),
            _gold_row("1809.00001", 2018, KEY_B, "W2"),
            _gold_row("2201.00002", 2022, KEY_C, "W3"),
        ],
    )
    masked = _write(
        tmp_path / "masked.jsonl",
        [
            _masked_row("1809.00001", KEY_A, "Masked one."),
            _masked_row("1809.00001", KEY_B, "Masked two."),
            _masked_row("2201.00002", KEY_C, "Masked three."),
            _masked_row("9999.99999", KEY_A, "Not in gold."),
        ],
    )
    return gold, masked


def test_input_and_labels_are_built(tmp_path: Path) -> None:
    # expects: one chunk per year with masked text, and one openalex label per entry
    tool = load_script("tools", "openalex-subset/BuildBenchmarkInput")
    gold, masked = _fixture(tmp_path)
    out = tmp_path / "out"
    code = tool.main(["--gold", str(gold), "--masked", str(masked), "--out", str(out)])
    assert code == 0
    entries_2018 = prepare_chunk(out / "in" / "2018" / "dev207.jsonl")
    assert [(e.entry_id, e.raw) for e in entries_2018] == [
        (make_entry_id("1809.00001", KEY_A), "Masked one."),
        (make_entry_id("1809.00001", KEY_B), "Masked two."),
    ]
    assert all(
        e.contained_arxiv_ids == () and e.contained_links == () for e in entries_2018
    )
    assert len(prepare_chunk(out / "in" / "2022" / "dev207.jsonl")) == 1
    labels = read_labels(out / "gold" / "labels.jsonl")
    assert [(str(label.entry_id), label.work_id) for label in labels] == [
        (f"1809.00001#{KEY_A}", WorkKey(KeyScheme.OPENALEX, "W1")),
        (f"1809.00001#{KEY_B}", WorkKey(KeyScheme.OPENALEX, "W2")),
        (f"2201.00002#{KEY_C}", WorkKey(KeyScheme.OPENALEX, "W3")),
    ]


def test_missing_masked_text_fails_before_writing(tmp_path: Path) -> None:
    # expects: an entry without masked text raises and leaves no output
    tool = load_script("tools", "openalex-subset/BuildBenchmarkInput")
    gold, _ = _fixture(tmp_path)
    masked = _write(tmp_path / "m.jsonl", [_masked_row("1809.00001", KEY_A, "x")])
    out = tmp_path / "out"
    with pytest.raises(RecordFormatError):
        tool.main(["--gold", str(gold), "--masked", str(masked), "--out", str(out)])
    assert not out.exists()


def test_correction_applies_only_with_matching_old_id(tmp_path: Path) -> None:
    # expects: a correction changes the label; one with a wrong old id raises
    tool = load_script("tools", "openalex-subset/BuildBenchmarkInput")
    gold, masked = _fixture(tmp_path)

    def correction(old: str) -> Path:
        return _write(
            tmp_path / f"c-{old}.jsonl",
            [
                {
                    "paper_id": "2201.00002",
                    "bib_key": KEY_C,
                    "was_gold_openalex_id": old,
                    "gold_openalex_id": "W9",
                }
            ],
        )

    base = ["--gold", str(gold), "--masked", str(masked)]
    out = tmp_path / "out"
    tool.main([*base, "--corrections", str(correction("W3")), "--out", str(out)])
    assert read_labels(out / "gold" / "labels.jsonl")[2].work_id.value == "W9"
    with pytest.raises(RecordFormatError):
        tool.main(
            [
                *base,
                "--corrections",
                str(correction("W8")),
                "--out",
                str(tmp_path / "o2"),
            ]
        )


def _ids(bucket: IdentityBucket) -> list[str]:
    return [m.value for m in bucket.members]


def _run_buckets(
    tmp_path: Path,
    works: list[Work],
    gold_source: Sequence[tuple[str, str]] = (),
    verdict: str | None = None,
    groups: list[list[list[str]]] | None = None,
) -> list[list[str]]:
    """Run the tool; with a verdict, W1 and W3 are told apart.

    With ``groups`` the version groups are also written and appended to it.
    """
    tool = load_script("tools", "openalex-subset/BuildIdentityBuckets")
    corpus = _write(tmp_path / "corpus.jsonl", [work_to_dict(w) for w in works])
    out = tmp_path / "buckets.jsonl"
    version_out = tmp_path / "version-groups.jsonl"
    argv = ["--corpus", str(corpus), "--out", str(out)]
    argv += ["--out-version-groups", str(version_out)]
    if gold_source:
        source = _write(
            tmp_path / "gold_source.jsonl",
            [{"gold_openalex_id": w, "gold_doi": d} for w, d in gold_source],
        )
        argv += ["--gold-source", str(source)]
    if verdict:
        row: dict[str, object] = {
            "gold": "openalex:W1",
            "verdicts": [{"candidate": "openalex:W3", "verdict": verdict}],
        }
        argv += ["--verdicts", str(_write(tmp_path / "verdicts.jsonl", [row]))]
    assert tool.main(argv) == 0
    if groups is not None:
        groups.append([_ids(b) for b in read_identity_buckets(version_out)])
    return [_ids(b) for b in read_identity_buckets(out)]


def _doi(n: int, doi: str) -> Work:
    return replace(work(n), doi=doi)


def _arxiv(n: int, arxiv_id: str) -> Work:
    return replace(work(n), arxiv_id=arxiv_id)


BUCKET_CASES = {
    "doi_case_and_resolver_prefix": (
        [_doi(5, "10.1/ABC"), _doi(2, "https://doi.org/10.1/abc"), work(3)],
        [], None, [["W2", "W5"], ["W3"]],
    ),
    "arxiv_version_and_prefix": (
        [_arxiv(1, "1809.00001v2"), _arxiv(4, "arXiv:1809.00001"),
         _arxiv(9, "1809.00002")],
        [], None, [["W1", "W4"], ["W9"]],
    ),
    "journal_doi_keeps_a_shared_arxiv_id_apart": (
        [_doi(1, "10.1/x"),
         replace(work(2), doi="10.1/x", arxiv_id="1809.00001"),
         _arxiv(3, "1809.00001v3")],
        [], None, [["W1", "W2"], ["W3"]],
    ),
    "arxiv_doi_does_not_keep_records_apart": (
        [replace(work(1), doi="10.48550/arXiv.1809.00001", arxiv_id="1809.00001"),
         _arxiv(2, "1809.00001")],
        [], None, [["W1", "W2"]],
    ),
    "equal_title_and_year_do_not_merge": (
        [work(1), work(2)], [], None, [["W1"], ["W2"]],
    ),
    "numeric_order_of_work_ids": (
        [work(10), _doi(9, "10.1/x"), _doi(100, "10.1/x")],
        [], None, [["W9", "W100"], ["W10"]],
    ),
    "gold_arxiv_doi_joins_the_preprint_record": (
        [_arxiv(3, "quant-ph/0409127v2"), work(4)],
        [("W9", "10.48550/arXiv.quant-ph/0409127")], None, [["W3", "W9"], ["W4"]],
    ),
    "gold_ordinary_doi_joins_by_doi": (
        [_doi(3, "10.1/abc")], [("W9", "https://doi.org/10.1/ABC")], None,
        [["W3", "W9"]],
    ),
    "different_work_verdict_blocks_a_shared_doi": (
        [_doi(1, "10.1/x"), _doi(3, "10.1/x")], [], "different_work",
        [["W1"], ["W3"]],
    ),
    "block_holds_across_transitive_groups": (
        [_doi(1, "10.1/x"), replace(work(2), doi="10.1/x", arxiv_id="1809.00001"),
         replace(work(3), doi="10.1/x", arxiv_id="1809.00001")],
        [], "different_work", [["W1", "W2"], ["W3"]],
    ),
    "other_verdicts_do_not_block": (
        [_doi(1, "10.1/x"), _doi(3, "10.1/x")], [], "unsure", [["W1", "W3"]],
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", BUCKET_CASES)
def test_bucket_rules(tmp_path: Path, case: str) -> None:
    # expects: the buckets of each rule, independent of the order of the corpus
    works, gold_source, verdict, expected = BUCKET_CASES[case]
    assert _run_buckets(tmp_path, works, gold_source, verdict) == expected
    assert _run_buckets(tmp_path, works[::-1], gold_source, verdict) == expected


VERSION_CASES = {
    "preprint_and_journal_share_an_arxiv_id": (
        [_arxiv(1, "1809.00001v1"),
         replace(work(2), doi="10.1/j", arxiv_id="1809.00001")],
        [], None, [["W1"], ["W2"]], [["W1", "W2"]],
    ),
    "two_preprint_records_share_a_bucket": (
        [_arxiv(1, "1809.00001v1"), _arxiv(2, "arXiv:1809.00001")],
        [], None, [["W1", "W2"]], [],
    ),
    "gold_preprint_joins_the_journal_record_only_by_version": (
        [replace(work(4), doi="10.1/j", arxiv_id="quant-ph/0409127")],
        [("W9", "10.48550/arXiv.quant-ph/0409127")], None,
        [["W4"], ["W9"]], [["W4", "W9"]],
    ),
    "groups_join_whole_buckets": (
        [_doi(1, "10.1/j"), replace(work(2), doi="10.1/j", arxiv_id="1809.00001"),
         _arxiv(3, "1809.00001"), _arxiv(5, "1809.00001v2"), work(7)],
        [], None, [["W1", "W2"], ["W3", "W5"], ["W7"]],
        [["W1", "W2", "W3", "W5"]],
    ),
    "different_work_blocks_the_version_group": (
        [_arxiv(1, "1809.00001"),
         replace(work(3), doi="10.1/j", arxiv_id="1809.00001")],
        [], "different_work", [["W1"], ["W3"]], [],
    ),
}  # fmt: skip


@pytest.mark.parametrize("case", VERSION_CASES)
def test_version_group_rules(tmp_path: Path, case: str) -> None:
    # expects: strict buckets keep a preprint and its journal record apart, the version
    # groups join them by a shared arXiv id, two records of one preprint share both, and
    # a different-work verdict blocks both layers; independent of the corpus order
    works, gold_source, verdict, buckets, groups = VERSION_CASES[case]
    for ordered in (works, works[::-1]):
        written: list[list[list[str]]] = []
        assert _run_buckets(tmp_path, ordered, gold_source, verdict, written) == buckets
        assert written == [groups]


def test_buckets_cover_labels_and_classes_and_report_a_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: ids only in labels or classes stay singletons; non-openalex keys are
    # skipped
    tool = load_script("tools", "openalex-subset/BuildIdentityBuckets")
    corpus = _write(
        tmp_path / "corpus.jsonl",
        [
            work_to_dict(replace(work(1), doi="10.1/x")),
            work_to_dict(replace(work(2), doi="10.1/x")),
        ],
    )
    labels = _write(
        tmp_path / "labels.jsonl",
        [
            {
                "entry_id": f"1809.00001#{KEY_A}",
                "work_id": {"scheme": "openalex", "value": "W8"},
            },
            {
                "entry_id": f"1809.00001#{KEY_B}",
                "work_id": {"scheme": "doi", "value": "10.1/x"},
            },
        ],
    )
    classes = _write(
        tmp_path / "classes.jsonl",
        [
            {
                "gold": {"scheme": "openalex", "value": "W8"},
                "members": [{"scheme": "openalex", "value": "W7"}],
            }
        ],
    )
    out = tmp_path / "buckets.jsonl"
    argv = ["--corpus", str(corpus), "--labels", str(labels)]
    argv += ["--classes", str(classes), "--out", str(out)]
    argv += ["--out-version-groups", str(tmp_path / "version-groups.jsonl")]
    assert tool.main(argv) == 0
    buckets = read_identity_buckets(out)
    assert [_ids(b) for b in buckets] == [["W1", "W2"], ["W7"], ["W8"]]
    meta = json.loads(
        (tmp_path / "buckets.jsonl.meta.json").read_text(encoding="utf-8")
    )
    assert meta["format"] == "same-version-v1"
    assert set(meta) == {"format", "buckets_sha256", "version_groups_sha256"}
    printed = capsys.readouterr().out
    assert "buckets: 3" in printed
    assert "merged groups: 1" in printed
    assert "largest group: 2" in printed
    assert "merges via DOI: 1" in printed
    assert "merges via arXiv: 0" in printed
