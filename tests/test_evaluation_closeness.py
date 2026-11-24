"""Tests of the near-neighbour closeness rules of the synthetic target set."""

from collections.abc import Sequence

import pytest
from citematch.core.contracts import OpenAlexId, Work
from citematch.core.keyed_hash import get_hash_key
from citematch.core.text import get_content_words, get_jaccard
from citematch.evaluation.closeness import (
    ClosenessBin,
    choose_keyed,
    get_author_key,
    get_bin,
    get_bin_quotas,
    get_closeness,
    get_comparable_author_keys,
    get_filled_quotas,
    get_identifiers,
    get_version_set,
    is_author_set_overlap,
    is_doi_extension,
    is_duplicate_record,
    is_unknown_author_duplicate,
    split_present_absent,
)


def make_work(
    work_id: str,
    title: str | None = "Quantum transport in disordered graphene ribbons",
    authors: tuple[str, ...] | None = ("A. Smith", "B. Jones"),
    year: int | None = 2015,
    doi: str | None = None,
    arxiv_id: str | None = None,
) -> Work:
    """Return a work with the given fields and a common default title."""
    return Work(OpenAlexId(work_id), title, authors, None, year, doi, arxiv_id)


def test_content_words_drop_stopwords_and_fold() -> None:
    # expects: content words are folded index words without the stopwords.
    words = get_content_words("The Physics of Müller's Ribbons and Graphs")
    assert words == frozenset({"physics", "muller", "s", "ribbons", "graphs"})
    assert get_content_words(None) == frozenset()


def test_jaccard_handles_empty_sets() -> None:
    # expects: two empty word sets have Jaccard 0.0, not a division error.
    assert get_jaccard(frozenset(), frozenset()) == 0.0
    assert get_jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == pytest.approx(
        1 / 3
    )


def test_author_key_unifies_collaboration_names() -> None:
    # expects: spellings of one collaboration share a key and persons key by
    # surname.
    assert get_author_key("The ATLAS Collaboration") == get_author_key(
        "ATLAS collaboration"
    )
    assert get_author_key("Smith, A.") == get_author_key("A. Smith") == "smith"


def test_author_overlap_ignores_order_and_truncation() -> None:
    # expects: a reordered or cut-short author list still overlaps, a disjoint
    # one does not, and missing authors never overlap.
    full = make_work("W1", authors=("A. Smith", "B. Jones", "C. Wu", "D. Kim"))
    cut = make_work("W2", authors=("Jones, B.", "Smith, A."))
    other = make_work("W3", authors=("E. Lee", "F. Park"))
    empty = make_work("W4", authors=None)
    assert is_author_set_overlap(full, cut)
    assert not is_author_set_overlap(full, other)
    assert not is_author_set_overlap(full, empty)


def test_duplicate_record_needs_title_authors_and_close_years() -> None:
    # expects: a duplicate needs a nearly identical title, overlapping authors
    # and a year gap of at most three; a missing year does not separate.
    target = make_work("W1")
    assert is_duplicate_record(target, make_work("W2", year=2018))
    assert not is_duplicate_record(target, make_work("W3", year=2019))
    assert is_duplicate_record(target, make_work("W4", year=None))
    assert not is_duplicate_record(target, make_work("W5", authors=("E. Lee",)))
    assert not is_duplicate_record(
        target, make_work("W6", title="Quantum transport in clean graphene sheets")
    )


def test_empty_author_set_is_unknown_and_does_not_separate() -> None:
    # expects: a record without authors is a duplicate when title and year
    # agree, but not when the title differs.
    target = make_work("W1")
    assert is_duplicate_record(target, make_work("W2", authors=()))
    assert is_duplicate_record(make_work("W3", authors=None), target)
    assert not is_duplicate_record(
        target, make_work("W4", title="Something else entirely", authors=())
    )


def test_generic_title_needs_known_authors() -> None:
    # expects: a title with fewer than three content words never matches a
    # record whose author set is unknown.
    target = make_work("W1", title="Introduction")
    generic = make_work("W2", title="Introduction", authors=())
    assert not is_duplicate_record(target, generic)


def test_unknown_author_duplicates_do_not_chain() -> None:
    # expects: a record that joined through an unknown author set does not pull
    # in further author-less records; a known-author duplicate still does.
    target = make_work("W1", year=2010)
    no_authors = make_work("W2", authors=(), year=2007)
    chained = make_work("W3", authors=(), year=2004)
    known = make_work("W4", year=2013)
    known_chain = make_work("W5", year=2016)
    members = get_version_set(
        target, [no_authors, chained, known, known_chain], lambda _: ()
    )
    assert list(members) == ["W1", "W2", "W4", "W5"]


def test_non_latin_author_set_is_unknown() -> None:
    # expects: an author set written without any Latin letter counts as unknown,
    # so a transliterated record with the same title and year is a duplicate.
    chinese = make_work("W2", authors=("王月明", "梁九卿"))
    assert get_comparable_author_keys(chinese) is None
    assert is_duplicate_record(make_work("W1", authors=("Yueming Wang",)), chinese)
    assert get_comparable_author_keys(make_work("W3", authors=("Ł. Wąs",))) == (
        frozenset({"was"})
    )


def test_author_overlap_ignores_organisations() -> None:
    # expects: an added agency or collaboration does not lower the overlap, and
    # a set of organisations only is unknown.
    plain = make_work("W1", authors=("C. McGuffey", "J. Kim", "M. S. Wei"))
    with_agency = make_work(
        "W2", authors=("National Nuclear Security Administration", "C. McGuffey")
    )
    assert is_author_set_overlap(plain, with_agency)
    only_org = make_work("W3", authors=("The ATLAS Collaboration",))
    assert get_comparable_author_keys(only_org) is None


def test_doi_extension_links_supplements() -> None:
    # expects: a DOI that continues another with a dot or slash and a suffix is
    # an extension in both directions; a longer number is not.
    article = make_work("W1", doi="10.1364/oe.14.002385")
    media = make_work("W2", doi="10.1364/OE.14.002385.m002")
    assert is_doi_extension(article, media)
    assert is_doi_extension(media, article)
    assert is_doi_extension(article, make_work("W3", doi="10.1364/oe.14.002385/supp"))
    assert not is_doi_extension(article, make_work("W4", doi="10.1364/oe.14.0023851"))
    assert not is_doi_extension(article, make_work("W5"))


def test_version_set_includes_doi_extension_candidates() -> None:
    # expects: a candidate whose DOI extends the target DOI joins the version
    # set even with another title and other authors.
    target = make_work("W1", doi="10.1364/oe.14.002385")
    media = make_work(
        "W2", title="Media 2", authors=("E. Lee",), doi="10.1364/oe.14.002385.m002"
    )
    assert list(get_version_set(target, [media], lambda _: ())) == ["W1", "W2"]


def test_identifiers_link_arxiv_doi_to_arxiv_id() -> None:
    # expects: an arXiv DOI also yields the bare arXiv id, and versions are cut.
    work = make_work("W1", doi="https://doi.org/10.48550/arXiv.1803.02469")
    assert get_identifiers(work) == frozenset(
        {"10.48550/arxiv.1803.02469", "1803.02469"}
    )
    assert get_identifiers(make_work("W2", arxiv_id="arXiv:1803.02469v2")) == (
        frozenset({"1803.02469"})
    )


def test_version_set_closes_over_identifiers_and_duplicates() -> None:
    # expects: identifier twins found by lookup, their own twins, and duplicate
    # records among the candidates all join the version set.
    target = make_work("W10", doi="10.1/a")
    twin = make_work("W20", title="Other title", doi="10.1/a", arxiv_id="1801.1")
    twin_of_twin = make_work("W30", title="Preprint", arxiv_id="1801.1")
    duplicate = make_work("W40", year=2016)
    distractor = make_work("W50", authors=("E. Lee",))
    index = {"10.1/a": (target, twin), "1801.1": (twin, twin_of_twin)}

    def lookup(identifier: str) -> Sequence[Work]:
        return index.get(identifier, ())

    members = get_version_set(target, [duplicate, distractor], lookup)
    assert list(members) == ["W10", "W20", "W30", "W40"]


def test_closeness_skips_version_set_and_breaks_ties_by_id() -> None:
    # expects: the neighbour is the closest work outside the version set, the
    # lowest work id among ties.
    target = make_work("W1", title="alpha beta gamma delta")
    same = make_work("W2", title="alpha beta gamma delta")
    near_b = make_work("W9", title="alpha beta gamma epsilon", authors=("E. Lee",))
    near_a = make_work("W8", title="alpha beta gamma zeta", authors=("E. Lee",))
    result = get_closeness(target, [same, near_b, near_a], {same.work_id: same})
    assert result.neighbour == near_a
    assert result.value == pytest.approx(3 / 5)
    assert result.closeness_bin == ClosenessBin.B1


def test_closeness_without_candidates_is_bin_zero() -> None:
    # expects: a target with no remaining candidate has closeness 0.0 in B0.
    result = get_closeness(make_work("W1"), [], {})
    assert result == type(result)(0.0, None, ClosenessBin.B0)


def test_high_closeness_bins_by_first_author() -> None:
    # expects: at or above the high edge, the same first author gives B3 and
    # another first author B2.
    target = make_work("W1", title="a b c d e f g h i j")
    same_first = make_work("W2", title="a b c d e f g h i k", authors=("Smith, A.",))
    other_first = make_work("W3", title="a b c d e f g h i k", authors=("E. Lee",))
    assert get_closeness(target, [same_first], {}).closeness_bin == ClosenessBin.B3
    assert get_closeness(target, [other_first], {}).closeness_bin == ClosenessBin.B2


@pytest.mark.parametrize(
    ("value", "same", "expected"),
    [
        (0.49, True, ClosenessBin.B0),
        (0.5, True, ClosenessBin.B1),
        (0.79, True, ClosenessBin.B1),
        (0.8, False, ClosenessBin.B2),
        (0.8, True, ClosenessBin.B3),
    ],
)
def test_bin_edges(value: float, same: bool, expected: ClosenessBin) -> None:
    # expects: the low edge opens B1 and the high edge opens B2 and B3.
    assert get_bin(value, same) == expected


def test_bin_quotas_sum_to_target() -> None:
    # expects: quotas are equal up to one, the remainder goes to the low bins.
    quotas = get_bin_quotas(1042)
    assert sum(quotas.values()) == 1042
    assert quotas == {
        ClosenessBin.B0: 261,
        ClosenessBin.B1: 261,
        ClosenessBin.B2: 260,
        ClosenessBin.B3: 260,
    }


def test_filled_quotas_pass_gaps_down_to_bin_zero() -> None:
    # expects: a short B3 passes its gap to B2, a short B2 on to B1, and the
    # class total holds while the bins have enough works together.
    quotas = {b: 10 for b in ClosenessBin}
    available = {
        ClosenessBin.B0: 100,
        ClosenessBin.B1: 12,
        ClosenessBin.B2: 13,
        ClosenessBin.B3: 4,
    }
    filled = get_filled_quotas(quotas, available)
    assert filled == {
        ClosenessBin.B0: 11,
        ClosenessBin.B1: 12,
        ClosenessBin.B2: 13,
        ClosenessBin.B3: 4,
    }
    short = get_filled_quotas(quotas, {ClosenessBin.B0: 5})
    assert sum(short.values()) == 5


TWO_BINS = (ClosenessBin.B0, ClosenessBin.B1)


@pytest.mark.parametrize(
    ("total", "b0", "b1"),
    [(1042, 521, 521), (180, 90, 90), (178, 89, 89), (150, 75, 75), (7, 4, 3)],
)
def test_two_bin_quotas_split_equally(total: int, b0: int, b1: int) -> None:
    # expects: with B0 and B1 only, each class target splits equally over the
    # two bins, the odd one to B0, and B2 and B3 get no quota.
    quotas = get_bin_quotas(total, TWO_BINS)
    assert quotas == {ClosenessBin.B0: b0, ClosenessBin.B1: b1}


def test_two_bin_filled_quotas_pass_gap_from_b1_to_b0() -> None:
    # expects: a short B1 passes its gap to B0 so the class total holds, and
    # only the two quota bins appear in the result.
    quotas = get_bin_quotas(150, TWO_BINS)
    filled = get_filled_quotas(
        quotas,
        {
            ClosenessBin.B0: 200,
            ClosenessBin.B1: 60,
            ClosenessBin.B2: 50,
            ClosenessBin.B3: 50,
        },
    )
    assert filled == {ClosenessBin.B0: 90, ClosenessBin.B1: 60}
    # expects: a short B0 cannot pass its gap anywhere, so the total falls short.
    short = get_filled_quotas(quotas, {ClosenessBin.B0: 70, ClosenessBin.B1: 300})
    assert short == {ClosenessBin.B0: 70, ClosenessBin.B1: 75}


def test_two_bin_cells_split_half_present() -> None:
    # expects: every drawn class and bin cell splits 50/50 into present and
    # absent, the odd item present, with no item on both sides.
    quotas = get_bin_quotas(151, TWO_BINS)
    for closeness_bin, quota in quotas.items():
        cell = [f"{closeness_bin}-W{i}" for i in range(quota * 3)]
        drawn = choose_keyed(cell, quota, 42, "target-bin", str)
        present, absent = split_present_absent(drawn, 42, "target-presence", str)
        assert len(present) == quota - quota // 2
        assert len(absent) == quota // 2
        assert set(present).isdisjoint(absent)
        assert set(present) | set(absent) == set(drawn)


def test_keyed_choice_ignores_input_order() -> None:
    # expects: the keyed choice and the presence split depend on the items, not
    # on their order, and the split puts the odd item on the present side.
    items = [f"W{i}" for i in range(11)]
    first = choose_keyed(items, 4, 42, "p", str)
    assert first == choose_keyed(list(reversed(items)), 4, 42, "p", str)
    present, absent = split_present_absent(items, 42, "q", str)
    assert (len(present), len(absent)) == (6, 5)
    assert sorted(present + absent) == sorted(items)


def test_hash_key_rejects_separator_in_purpose() -> None:
    # expects: a purpose with the separator character is refused.
    with pytest.raises(ValueError):
        get_hash_key(42, "a\x1fb", "W1")


LONG_TITLE = "Quantum transport in disordered graphene ribbons"


def test_unknown_author_duplicate_holds_when_one_author_set_is_unknown() -> None:
    # expects: a record without authors may be a duplicate of a record with
    # authors, in either order, if both titles are long enough.
    known = make_work("W1")
    for unknown in (make_work("W2", authors=None), make_work("W2", authors=())):
        assert is_unknown_author_duplicate(known, unknown)
        assert is_unknown_author_duplicate(unknown, known)


def test_unknown_author_duplicate_holds_when_both_author_sets_are_unknown() -> None:
    # expects: two records without authors count if both titles are long enough.
    first = make_work("W1", authors=None)
    second = make_work("W2", authors=None)
    assert is_unknown_author_duplicate(first, second)


def test_unknown_author_duplicate_treats_non_latin_names_as_unknown() -> None:
    # expects: an author list without a Latin letter is an unknown set, so it
    # does not block the rule.
    known = make_work("W1")
    cyrillic = make_work("W2", authors=("Иван Петров",))
    assert is_unknown_author_duplicate(known, cyrillic)


def test_unknown_author_duplicate_is_false_when_both_author_sets_are_known() -> None:
    # expects: known author sets are left to the overlap test, however long the
    # titles are.
    first = make_work("W1", authors=("A. Smith",))
    second = make_work("W2", authors=("C. Miller",))
    assert not is_unknown_author_duplicate(first, second)


def test_unknown_author_duplicate_needs_enough_title_words_on_both_sides() -> None:
    # expects: three content words are enough, two are not, and the shorter
    # title decides; a missing title has no words.
    three = make_work("W1", title="Quantum disordered graphene", authors=None)
    two = make_work("W2", title="Quantum graphene", authors=None)
    no_title = make_work("W3", title=None, authors=None)
    long = make_work("W4", title=LONG_TITLE)
    assert is_unknown_author_duplicate(three, long)
    assert not is_unknown_author_duplicate(two, long)
    assert not is_unknown_author_duplicate(long, two)
    assert not is_unknown_author_duplicate(no_title, long)


def test_unknown_author_duplicate_rejects_a_generic_title() -> None:
    # expects: a generic title names too many works to match without authors.
    generic = make_work("W1", title="Introduction", authors=None)
    same = make_work("W2", title="Introduction")
    assert not is_unknown_author_duplicate(generic, same)
