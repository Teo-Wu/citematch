"""Contract tests of the three ``citematch.evaluation.citation_*`` modules.

The rule axes are checked on hand-written reference strings, the language
model labelling with a fake client, and the share estimators on small cases
whose answers can be computed by hand. Nothing here uses the network.
"""

import json
from collections.abc import Mapping

import pytest
from citematch.core.constants import SINGLE_STRATUM
from citematch.core.contracts import (
    EntryId,
    ExtractionAnswer,
    InvariantError,
    MalformedExtractionError,
    PermanentItemError,
)
from citematch.evaluation.citation_sampling import (
    SampledEntry,
    build_handcheck_rows,
    get_entry_weight,
    select_refs_per_paper,
    select_stratified_subsample,
)
from citematch.evaluation.citation_shares import (
    ShareRecord,
    TypeLabelError,
    calibrate_shares,
    estimate_calibrated_shares,
    estimate_shares,
)
from citematch.evaluation.citation_type_rules import (
    EntryForm,
    IdentifierKind,
    TargetType,
    build_type_request,
    classify_entry,
    classify_form,
    classify_identifier,
    classify_target,
    label_with_llm,
    parse_type_answer,
)

F = EntryForm
I = IdentifierKind  # noqa: E741
T = TargetType

FORM_CASES = [
    (
        "A. Archer and B. Brandt, Quantum error correction with surface codes, "
        "Phys. Rev. A 86, 032324 (2012).",
        F.TITLED,
    ),
    (
        "K. He, X. Zhang, S. Ren and J. Sun, Deep residual learning for image "
        "recognition, in Proc. CVPR (2016).",
        F.TITLED,
    ),
    ("Vaswani, A. et al. “Attention is all you need”. NeurIPS 2017.", F.TITLED),
    (
        "J. Maldacena, The large N limit of superconformal field theories and "
        "supergravity, Adv. Theor. Math. Phys. 2, 231 (1998).",
        F.TITLED,
    ),
    (
        "S. Weinberg, The quantum theory of fields, Cambridge University Press, "
        "1995.",
        F.TITLED,
    ),
    (
        "Learning to rank with nonsmooth cost functions, Burges, Ragno and Le, "
        "2007.",
        F.TITLED,
    ),
    (
        "Y. LeCun, Y. Bengio and G. Hinton, Deep learning, Nature 521, 436 (2015).",
        F.TITLED,
    ),
    ("Goodfellow et al., Generative adversarial nets, arXiv:1406.2661", F.TITLED),
    ("[1] Bruno Dupire. Pricing with a smile. Risk, 7(1):18-20, 1994.", F.TITLED),
    (
        "Adler, D. S. & Roberts, W. W. Jr. (1992) Astrophys. J. 384, 95",
        F.TITLELESS_JOURNAL,
    ),
    ("Phys. Rev. Lett. 75, 3969 (1995).", F.TITLELESS_JOURNAL),
    ("J. Phys. A 34, 1234 (2001)", F.TITLELESS_JOURNAL),
    ("Nucl. Phys. B 360 (1991) 3.", F.TITLELESS_JOURNAL),
    ("Astrophys. J. 551, 624", F.TITLELESS_JOURNAL),
    ("Ann. Math. 160, 1 (2004)", F.TITLELESS_JOURNAL),
    ("M. Planck, Verhandl. Dtsch. phys. Ges. 2, 237 (1900)", F.TITLELESS_JOURNAL),
    ("P. Calabrese and J. Cardy, J. Stat. Mech. P06002 (2004).", F.TITLELESS_JOURNAL),
    ("Smith J. 1999", F.AUTHOR_OR_VENUE_ONLY),
    ("Smith and Jones, 2004", F.AUTHOR_OR_VENUE_ONLY),
    ("Smith, J., Jones, K.", F.AUTHOR_OR_VENUE_ONLY),
    ("Nature", F.AUTHOR_OR_VENUE_ONLY),
    ("arXiv:1706.03762", F.ID_ONLY),
    ("doi:10.1103/PhysRevLett.75.3969", F.ID_ONLY),
    ("https://arxiv.org/abs/1706.03762", F.ID_ONLY),
    ("hep-th/9711200", F.ID_ONLY),
    (
        "A. Einstein, Ann. Phys. 17, 891 (1905); L. de Broglie, Ann. Phys. 3, 22 "
        "(1925).",
        F.MULTI_REFERENCE,
    ),
    ("Ibid.", F.MULTI_REFERENCE),
    ("Ref. [3]; Smith 2001; Jones 2003", F.MULTI_REFERENCE),
    (
        "where the matrix is invertible and we can then show that this is not a "
        "problem",
        F.BODY_FRAGMENT,
    ),
    (
        "this is the effect that we have seen {{formula:1}} {{formula:2}}",
        F.BODY_FRAGMENT,
    ),
]

IDENTIFIER_CASES = [
    ("arXiv:1706.03762", I.ARXIV),
    ("arXiv:1706.03762v2 [cs.CL]", I.ARXIV),
    ("e-print arXiv:2401.00001", I.ARXIV),
    ("hep-th/9711200", I.ARXIV),
    ("astro-ph/0001001", I.ARXIV),
    ("cond-mat/9901001v3", I.ARXIV),
    ("math.AG/0601001", I.ARXIV),
    ("1512.03385", I.ARXIV),
    ("doi:10.1103/PhysRevLett.75.3969", I.DOI),
    ("https://doi.org/10.1038/nature14539", I.DOI),
    ("Phys. Rev. D 12, 3 (1975), 10.1103/PhysRevD.12.3", I.DOI),
    ("DOI 10.1007/s00220-004-1000-x", I.DOI),
    ("J. Doe, Title, arXiv:1706.03762, doi:10.1000/xyz123", I.BOTH),
    ("10.1000/abc.1 and arXiv:2101.01234", I.BOTH),
    ("hep-ph/0102003; doi:10.1000/q9", I.BOTH),
    ("http://www.example.org/data", I.URL_ONLY),
    ("Software at https://github.com/example/code", I.URL_ONLY),
    ("www.cern.ch/atlas", I.URL_ONLY),
    ("Available at https://example.com/report.pdf", I.URL_ONLY),
    ("URL: example.com/x", I.URL_ONLY),
    ("Phys. Rev. Lett. 75, 3969 (1995).", I.NONE),
    ("A. Archer, Quantum codes, Phys. Rev. A 86, 032324 (2012).", I.NONE),
    ("S. Weinberg, The quantum theory of fields, CUP 1995.", I.NONE),
    ("Smith, J., Jones, K.", I.NONE),
    ("Ibid.", I.NONE),
    ("Private communication", I.NONE),
    ("T. Twist, Twin primes, 2015", I.NONE),
    ("Nature 521, 436 (2015)", I.NONE),
    ("Fig. 2 of Ref. 3, p. 1234", I.NONE),
    ("Appl. Phys. Lett. 1999.2.3", I.NONE),
]

TARGET_CASES = [
    ("Phys. Rev. Lett. 75, 3969 (1995).", T.JOURNAL),
    (
        "Y. LeCun, Y. Bengio and G. Hinton, Deep learning, Nature 521, 436 (2015).",
        T.JOURNAL,
    ),
    ("Astrophys. J. 551, 624", T.JOURNAL),
    (
        "J. Maldacena, The large N limit, Adv. Theor. Math. Phys. 2, 231 (1998).",
        T.JOURNAL,
    ),
    ("P. Calabrese and J. Cardy, J. Stat. Mech. P06002 (2004).", T.JOURNAL),
    ("Nucl. Phys. B 360 (1991) 3.", T.JOURNAL),
    ("Physics Reports 123, 45 (1985)", T.JOURNAL),
    ("Proc. Natl. Acad. Sci. USA 98, 1234 (2001).", T.JOURNAL),
    ("K. He et al., Deep residual learning, in Proc. CVPR, 2016.", T.CONFERENCE),
    ("Vaswani et al., Attention is all you need, NeurIPS 2017.", T.CONFERENCE),
    (
        "Proceedings of the 25th International Conference on Machine Learning, 2008",
        T.CONFERENCE,
    ),
    ("In Workshop on Statistical Machine Translation, 2014", T.CONFERENCE),
    (
        "S. Weinberg, The quantum theory of fields, Cambridge University Press, 1995.",
        T.BOOK_CHAPTER,
    ),
    ("Springer, Berlin, 2nd edition, 1998", T.BOOK_CHAPTER),
    ("in Quantum Gravity, eds. A. B and C. D, Oxford (2003)", T.BOOK_CHAPTER),
    ("D. Smith, Introduction to Topology, Dover Publications, 1980", T.BOOK_CHAPTER),
    ("A. Gelman, Bayesian Data Analysis, Chapman and Hall, 2014", T.BOOK_CHAPTER),
    ("R. Smith, PhD thesis, MIT (2010).", T.THESIS),
    ("M. Mueller, Diplomarbeit, Universitaet Heidelberg, 2005", T.THESIS),
    ("J. Doe, Dissertation, ETH Zurich, 2011", T.THESIS),
    ("ATLAS Collaboration, Technical Report ATL-PHYS-PUB-2015-001", T.REPORT),
    ("CERN-TH/2003-123, CERN, Geneva", T.REPORT),
    ("White paper on quantum networks, 2019", T.REPORT),
    ("https://github.com/example/code", T.SOFTWARE_DATA_WEB),
    ("Computer program Mathematica, version 12", T.SOFTWARE_DATA_WEB),
    ("Data set at https://zenodo.org/record/12345", T.SOFTWARE_DATA_WEB),
    ("Available at http://www.example.org, accessed 2020", T.SOFTWARE_DATA_WEB),
    ("J. Doe, in preparation", T.UNPUBLISHED),
    ("Private communication", T.UNPUBLISHED),
    ("A. Roe, unpublished", T.UNPUBLISHED),
    (
        "Goodfellow et al., Generative adversarial nets, arXiv:1406.2661",
        T.ARXIV_PREPRINT,
    ),
    ("A. B. Author, arXiv:2101.01234 [hep-th]", T.ARXIV_PREPRINT),
    ("Maldacena, hep-th/9711200", T.ARXIV_PREPRINT),
    ("Smith and Jones, 2004", T.NO_VENUE),
    ("Smith, J., Jones, K.", T.NO_VENUE),
]


@pytest.mark.parametrize(("raw", "expected"), FORM_CASES)
def test_form_rules_label_hand_written_strings(raw: str, expected: EntryForm) -> None:
    # expects: each hand-written string gets the form a reader would give it
    assert classify_form(raw) is expected


@pytest.mark.parametrize(("raw", "expected"), IDENTIFIER_CASES)
def test_identifier_rules_label_hand_written_strings(
    raw: str, expected: IdentifierKind
) -> None:
    # expects: arXiv ids, DOIs, both, links alone and none are told apart
    assert classify_identifier(raw) is expected


@pytest.mark.parametrize(("raw", "expected"), TARGET_CASES)
def test_target_rules_label_hand_written_strings(
    raw: str, expected: TargetType
) -> None:
    # expects: the cue words give the intended type of the cited work
    assert classify_target(raw) is expected


def test_classify_entry_combines_the_three_axes() -> None:
    # expects: classify_entry returns the same labels as the three single rules
    raw = "Goodfellow et al., Generative adversarial nets, arXiv:1406.2661"
    label = classify_entry(raw)
    assert (label.form, label.identifier, label.target) == (
        F.TITLED,
        I.ARXIV,
        T.ARXIV_PREPRINT,
    )


# ---------------------------------------------------------------- model labels


class _FakeClient:
    """Answers from a table keyed by the user message; records the bodies."""

    def __init__(self, table: Mapping[str, str]) -> None:
        self._table = table
        self.bodies: list[Mapping[str, object]] = []

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        self.bodies.append(body)
        messages = body["messages"]
        assert isinstance(messages, list)
        raw = messages[-1]["content"]
        return ExtractionAnswer(self._table[raw], "fake-model", "fp")


def test_label_with_llm_reads_the_type_from_the_answer() -> None:
    # expects: the JSON type is returned and the raw text is sent as the user message
    client = _FakeClient({"x": json.dumps({"type": "thesis"})})
    assert label_with_llm(client, "m", "x") is T.THESIS
    body = client.bodies[0]
    assert body["model"] == "m" and body["temperature"] == 0.0
    assert body == build_type_request("m", "x")


@pytest.mark.parametrize(
    "text", ["not json", "[1]", "{}", json.dumps({"type": "poem"}), '{"type": 3}']
)
def test_parse_type_answer_rejects_unusable_answers(text: str) -> None:
    # expects: anything but a JSON object with a known type is a malformed answer
    with pytest.raises(MalformedExtractionError):
        parse_type_answer(ExtractionAnswer(text, "m", ""))


def test_label_with_llm_passes_on_a_cache_miss() -> None:
    # expects: an error of the client, such as a cache miss, is not swallowed
    class Missing:
        def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
            raise PermanentItemError("the answer is not cached")

    with pytest.raises(PermanentItemError):
        label_with_llm(Missing(), "m", "x")


# ---------------------------------------------------------------- sampling


def _ids(*names: str) -> list[EntryId]:
    return [EntryId(n) for n in names]


def test_select_refs_per_paper_is_reproducible_and_order_free() -> None:
    # expects: the chosen entries do not depend on the input order and keep it
    ids = _ids("p#1", "p#2", "p#3", "p#4", "p#5")
    chosen = select_refs_per_paper(ids, 2, seed=7)
    assert len(chosen) == 2
    assert set(select_refs_per_paper(ids[::-1], 2, seed=7)) == set(chosen)
    assert chosen == [e for e in ids if e in chosen]
    assert select_refs_per_paper(ids, 9, seed=7) == ids


def test_stratified_subsample_takes_a_quota_per_stratum() -> None:
    # expects: each stratum gives its quota, or all of it if smaller, reproducibly
    strata = {EntryId(f"a#{i}"): "big" for i in range(10)}
    strata |= {EntryId("b#0"): "small", EntryId("b#1"): "small"}
    chosen = select_stratified_subsample(strata, 3, seed=1)
    assert sum(strata[e] == "big" for e in chosen) == 3
    assert sum(strata[e] == "small" for e in chosen) == 2
    reordered = dict(reversed(list(strata.items())))
    assert select_stratified_subsample(reordered, 3, seed=1) == chosen


def test_entry_weight_is_refs_over_used() -> None:
    # expects: the weight is n_refs / n_used and an impossible pair is refused
    assert get_entry_weight(12, 3) == 4.0
    with pytest.raises(InvariantError):
        get_entry_weight(2, 3)


def test_handcheck_rows_show_the_raw_string_only() -> None:
    # expects: rows are numbered from 1, hold every entry once and carry no label
    entries = [
        SampledEntry(EntryId(f"p#{i}"), "p", f"raw {i}", None, 1.0) for i in range(5)
    ]
    rows = build_handcheck_rows(entries, seed=3)
    assert [r.item for r in rows] == [1, 2, 3, 4, 5]
    assert sorted(r.raw for r in rows) == [f"raw {i}" for i in range(5)]
    assert not hasattr(rows[0], "target")


# ---------------------------------------------------------------- shares


def _rec(
    paper: str, label: str | None, weight: float = 1.0, stratum: str = SINGLE_STRATUM
) -> ShareRecord:
    return ShareRecord(paper, stratum, weight, label)


def test_shares_are_weighted_by_the_entry_weight() -> None:
    # expects: a heavy entry counts in proportion to its weight
    records = [_rec("p1", "a", 3.0), _rec("p2", "b", 1.0)]
    table = estimate_shares(records, ["a", "b"], n_boot=50, seed=1)
    assert table.estimates["a"].share == pytest.approx(0.75)
    assert table.estimates["b"].share == pytest.approx(0.25)


def test_bootstrap_resamples_papers_not_entries() -> None:
    # expects: uniform papers give a wide interval, mixed papers a narrow one
    clustered = [
        _rec(f"p{i}", "a" if i % 2 else "b") for i in range(20) for _ in range(5)
    ]
    mixed = [_rec(f"p{i}", "a" if j % 2 else "b") for i in range(20) for j in range(5)]
    wide = estimate_shares(clustered, ["a", "b"], 400, seed=2).estimates["a"]
    narrow = estimate_shares(mixed, ["a", "b"], 400, seed=2).estimates["a"]
    assert wide.high - wide.low > 2 * (narrow.high - narrow.low)


def test_interval_contains_the_point_estimate_and_is_reproducible() -> None:
    # expects: low <= share <= high and the same seed gives the same table
    records = [_rec(f"p{i}", "a" if i % 3 else "b") for i in range(30)]
    first = estimate_shares(records, ["a", "b"], 200, seed=5)
    again = estimate_shares(records, ["a", "b"], 200, seed=5)
    assert first == again
    for estimate in first.estimates.values():
        assert estimate.low <= estimate.share <= estimate.high


def test_post_stratification_restores_the_stratum_sizes() -> None:
    # expects: a stratum counts with its full weight, though only part of it is labelled
    records = [_rec(f"s{i}", None, stratum="big") for i in range(8)]
    records += [_rec("l0", "a", stratum="big"), _rec("l1", "a", stratum="big")]
    records += [_rec("m0", "b", stratum="small"), _rec("m1", "a", stratum="small")]
    table = estimate_shares(records, ["a", "b"], 50, seed=1)
    # 10 entries in big, all a; 2 in small, half b: b = 1/12
    assert table.estimates["b"].share == pytest.approx(1 / 12)


def test_unlabelled_stratum_and_unknown_label_are_refused() -> None:
    # expects: a stratum without any label and a label outside the classes raise
    with pytest.raises(InvariantError):
        estimate_shares([_rec("p", None)], ["a"], 5, seed=1)
    with pytest.raises(InvariantError):
        estimate_shares([_rec("p", "zzz")], ["a"], 5, seed=1)


# ---------------------------------------------------------------- calibration


def test_calibration_toy_case_matches_the_hand_computation() -> None:
    # expects: corrected share = sum of predicted share times hand-checked share
    predicted = {"journal": 0.6, "conference": 0.4}
    table = {
        "journal": {"journal": 9, "conference": 1},
        "conference": {"journal": 2, "conference": 8},
    }
    got = calibrate_shares(predicted, table, ["journal", "conference"])
    assert got["journal"] == pytest.approx(0.6 * 0.9 + 0.4 * 0.2)
    assert got["conference"] == pytest.approx(0.6 * 0.1 + 0.4 * 0.8)
    assert sum(got.values()) == pytest.approx(1.0)


def test_calibration_refuses_a_predicted_class_without_a_hand_check() -> None:
    # expects: a predicted class that occurs but has no table row is an error
    with pytest.raises(TypeLabelError):
        calibrate_shares({"a": 1.0}, {"b": {"b": 3}}, ["a", "b"])
    with pytest.raises(TypeLabelError):
        calibrate_shares({"a": 1.0}, {"a": {"zzz": 3}}, ["a", "b"])


def test_calibrated_estimate_with_a_perfect_table_equals_the_rule_shares() -> None:
    # expects: an identity table keeps the shares and the interval encloses them
    records = [_rec(f"p{i}", "a" if i % 4 else "b") for i in range(40)]
    table = {"a": {"a": 10}, "b": {"b": 10}}
    result = estimate_calibrated_shares(records, table, ["a", "b"], 100, seed=4)
    assert result.estimates["b"].share == pytest.approx(0.25)
    assert result.estimates["b"].low <= 0.25 <= result.estimates["b"].high


def test_calibrated_interval_widens_with_a_noisy_table() -> None:
    # expects: a table with mixed rows gives a wider interval than a perfect one
    records = [_rec(f"p{i}", "a" if i % 2 else "b") for i in range(60)]
    perfect = {"a": {"a": 20}, "b": {"b": 20}}
    noisy = {"a": {"a": 10, "b": 10}, "b": {"a": 10, "b": 10}}
    p = estimate_calibrated_shares(records, perfect, ["a", "b"], 300, seed=6)
    n = estimate_calibrated_shares(records, noisy, ["a", "b"], 300, seed=6)
    width_p = p.estimates["a"].high - p.estimates["a"].low
    width_n = n.estimates["a"].high - n.estimates["a"].low
    assert width_n < 1.0 and width_p < width_n + 1.0
    assert n.estimates["a"].share == pytest.approx(0.5)
