"""Tests of the acceptance rules for BM25 links and of their tool."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from builders import entry_id
from citematch.core.contracts import (
    Candidate,
    Decision,
    DecisionStatus,
    EntryId,
    Extraction,
    GoldLabel,
    InvariantError,
    KeyScheme,
    OpenAlexId,
    Outcome,
    RetrievalResult,
    RetrievalStatus,
    StepAssignment,
    Work,
    WorkKey,
)
from citematch.evaluation.acceptance import (
    Bm25Link,
    RuleName,
    build_rules,
    evaluate_rule,
    get_title_similarity,
    is_author_match,
    is_year_match,
)
from citematch.storage.jsonl import (
    write_decisions,
    write_extractions,
    write_identity_buckets,
    write_labels,
    write_retrievals,
    write_step_record,
    write_version_classes,
)
from golden import load_script

tool = load_script("tools", "evaluation/AcceptanceTradeoff")


def link(
    outcome: Outcome = Outcome.CORRECT,
    score: float = 50.0,
    title: str = "Deep learning for graphs",
    authors: tuple[str, ...] | None = ("Müller, A.",),
    year: int | None = 2020,
    found_title: str = "Deep learning for graphs",
    found_authors: tuple[str, ...] | None = ("Anna Mueller",),
    found_year: int | None = 2020,
    fallback: Outcome = Outcome.UNLINKED,
) -> Bm25Link:
    return Bm25Link(
        entry_id(1),
        score,
        Extraction(entry_id(1), title=title, authors=authors, year=year),
        Work(OpenAlexId("W1"), found_title, found_authors, year=found_year),
        outcome,
        fallback,
    )


def test_title_similarity_is_jaccard_of_content_words() -> None:
    assert get_title_similarity(link()) == 1.0
    half = link(found_title="Deep learning of trees")
    assert 0.0 < get_title_similarity(half) < 1.0


def test_author_rule_folds_umlauts_and_accepts_missing_data() -> None:
    assert is_author_match(link())
    assert not is_author_match(link(found_authors=("Anna Schmidt",)))
    assert is_author_match(link(authors=None))
    assert is_author_match(link(found_authors=None))
    assert is_author_match(link(found_authors=("B. Lee", "Anna Mueller")))


def test_year_rule_allows_one_year_and_accepts_missing_data() -> None:
    assert is_year_match(link(found_year=2021))
    assert not is_year_match(link(found_year=2022))
    assert is_year_match(link(year=None, found_year=1990))
    assert is_year_match(link(found_year=None))


def test_evaluate_rule_counts_kept_lost_and_fallback() -> None:
    links = [
        link(Outcome.CORRECT, score=70),
        link(Outcome.CORRECT, score=20, fallback=Outcome.CORRECT),
        link(Outcome.WRONG, score=70),
        link(Outcome.WRONG, score=20),
    ]
    rule = next(r for r in build_rules([40], []) if r.name is RuleName.SCORE)
    effect = evaluate_rule(links, rule)
    assert (effect.correct_kept, effect.correct_lost) == (1, 1)
    assert (effect.wrong_kept, effect.wrong_removed) == (1, 1)
    assert effect.rejected == {"correct>correct": 1, "wrong>unlinked": 1}
    assert effect.n_links == 4


def test_threshold_zero_rejects_nothing_and_combinations() -> None:
    rules = {(r.name, r.parameter): r for r in build_rules([0.0], [0.0])}
    bad_year = link(found_year=2030)
    bad_author = link(found_authors=("Anna Schmidt",))
    assert rules[(RuleName.SCORE, 0.0)].accepts(bad_year)
    assert rules[(RuleName.TITLE, 0.0)].accepts(bad_year)
    either = rules[(RuleName.AUTHOR_OR_YEAR, None)]
    both = rules[(RuleName.AUTHOR_AND_YEAR, None)]
    assert either.accepts(bad_year) and either.accepts(bad_author)
    assert not both.accepts(bad_year) and not both.accepts(bad_author)
    assert not either.accepts(
        replace(bad_year, work=Work(OpenAlexId("W1"), "x", ("Z. Q",), year=2030))
    )


def test_non_link_outcome_is_an_error() -> None:
    rule = build_rules([], [])[0]
    with pytest.raises(InvariantError):
        evaluate_rule([link(Outcome.UNLINKED)], rule)


def _write_chain(pipeline: Path, prefix: str) -> list[EntryId]:
    """Two BM25 links (one correct, one wrong) and one exact-title link."""
    ids = [entry_id(n) for n in (1, 2, 3)]
    (pipeline / "extract" / "2020" / "c0").mkdir(parents=True)
    folder = pipeline / "chain_exact_title+title_bm25+biblio" / "2020" / "c0"

    def ok(i: EntryId, n: int) -> Decision:
        return Decision(i, DecisionStatus.OK, WorkKey(KeyScheme.OPENALEX, f"W{n}"))

    folder.mkdir(parents=True)
    write_decisions(
        folder / "decisions.jsonl", [ok(ids[0], 1), ok(ids[1], 2), ok(ids[2], 3)]
    )
    write_step_record(
        folder / "steps.jsonl",
        [],
        [
            StepAssignment(ids[0], "title_bm25"),
            StepAssignment(ids[1], "title_bm25"),
            StepAssignment(ids[2], "exact_title"),
        ],
    )
    write_retrievals(
        folder / "retrievals.jsonl",
        [
            RetrievalResult(
                i,
                RetrievalStatus.OK,
                (
                    Candidate(
                        Work(
                            OpenAlexId(f"W{n}"),
                            "Deep learning for graphs",
                            ("A. Smith",),
                            year=2020,
                        ),
                        33.0,
                    ),
                ),
            )
            for i, n in zip(ids, (1, 2, 3), strict=True)
        ],
    )
    write_extractions(
        pipeline / "extract" / "2020" / "c0" / "extractions.jsonl",
        [
            Extraction(
                i, title="Deep learning for graphs", authors=("Smith",), year=2020
            )
            for i in ids
        ],
    )
    return ids


def test_read_bm25_links_and_tool(tmp_path: Path) -> None:
    pipeline = tmp_path / "pipeline"
    ids = _write_chain(pipeline, "x")
    labels = [
        GoldLabel(ids[0], WorkKey(KeyScheme.OPENALEX, "W1")),
        GoldLabel(ids[2], WorkKey(KeyScheme.OPENALEX, "W3")),
    ]
    write_labels(tmp_path / "labels.jsonl", labels)
    write_version_classes(tmp_path / "classes.jsonl", [])
    write_identity_buckets(tmp_path / "buckets.jsonl", [])
    out = tmp_path / "out"
    code = tool.main(
        [
            "--name",
            "t",
            "--pipeline",
            str(pipeline),
            "--labels",
            str(tmp_path / "labels.jsonl"),
            "--classes",
            str(tmp_path / "classes.jsonl"),
            "--buckets",
            str(tmp_path / "buckets.jsonl"),
            "--entry-prefix",
            "",
            "--score-grid",
            "0:40:20",
            "--similarity-grid",
            "0:1:1",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    result = json.loads((out / "t.json").read_text())
    present, absent = result["groups"]["present"], result["groups"]["absent"]
    assert (present["n_links"], present["n_correct"]) == (1, 1)
    assert (absent["n_links"], absent["n_wrong"]) == (1, 1)
    rules = {(r["name"], r["parameter"]): r for r in absent["rules"]}
    assert rules[("R1_score", 40.0)]["wrong_removed"] == 1
    assert rules[("R1_score", 20.0)]["wrong_removed"] == 0
    assert (out / "t.txt").read_text().startswith("data set t")


def test_parse_grid() -> None:
    assert tool.parse_grid("0:1:0.5") == [0.0, 0.5, 1.0]
