"""Table-driven tests of the shared text fold, on the index and the query side."""

import pytest
from citematch.core.constants import TITLE_TOKENS_FIELD
from citematch.core.contracts import OpenAlexId, Work
from citematch.core.text import author_surname, fold_text, normalise_title, tokenise
from citematch.storage.index_store import get_index_fields, tokenise_for_index

# Pairs of spellings that must meet: (id, one spelling, the other spelling).
TITLE_VARIANTS = [
    ("ae-ligature", "Encyclopædia of Physics", "Encyclopaedia of Physics"),
    ("o-slash", "Søren on Gödel", "Soren on Godel"),
    ("oe-ligature", "Cœur of the matter", "Coeur of the matter"),
    ("l-stroke", "Łukasiewicz logic", "Lukasiewicz logic"),
    ("d-stroke", "Đurđević sets", "Durdevic sets"),
    ("thorn", "Þórr and graphs", "Thorr and graphs"),
    ("dotless-i", "Kırım graphs", "Kirim graphs"),
    ("sharp-s", "Große Strukturen", "Grosse Strukturen"),
    ("umlaut-plain", "Über Zahlen", "Uber Zahlen"),
    ("cyrillic", "Квантовая теория поля", "Kvantovaia teoriia polia"),
    ("greek-words", "Ελληνικά μαθηματικά", "Ellenika mathematika"),
    ("greek-letter-name", "The α decay of nuclei", "The alpha decay of nuclei"),
    ("greek-letter-final", "The ς parameter", "The sigma parameter"),
    ("greek-latex", "The $\\alpha$ decay", "The α decay"),
    ("cjk-spaces", "量子場の理論", "量子 場の 理論"),
    ("ligature-fi", "The ﬁnal state", "The final state"),
]

SURNAME_VARIANTS = [
    ("umlaut-plain", "Müller, H.", "Muller, H."),
    ("o-slash", "Søren Kierkegård", "Soren Kierkegard"),
    ("l-stroke", "Łukasiewicz, J.", "J. Lukasiewicz"),
    ("cyrillic", "Ландау, Л.", "Landau, L."),
]


def _words(fields: dict[str, list[str | int]], name: str) -> set[str]:
    """Return the words of the first value of an index field."""
    return set(str(fields[name][0]).split())


@pytest.mark.parametrize(
    ("one", "other"),
    [v[1:] for v in TITLE_VARIANTS],
    ids=[v[0] for v in TITLE_VARIANTS],
)
def test_title_spellings_meet_on_both_sides(one: str, other: str) -> None:
    # expects: every word of the query fold of one spelling is among the words
    # that the index holds for the other (the index may add umlaut spellings),
    # and the plain fold of both is equal.
    indexed = get_index_fields(Work(OpenAlexId("W1"), title=one))
    queried = tokenise(other)
    assert queried != []
    assert set(queried) <= _words(indexed, TITLE_TOKENS_FIELD)
    assert tokenise(one) == tokenise(other)


@pytest.mark.parametrize(
    ("one", "other"),
    [v[1:] for v in SURNAME_VARIANTS],
    ids=[v[0] for v in SURNAME_VARIANTS],
)
def test_author_spellings_meet_on_both_sides(one: str, other: str) -> None:
    # expects: the folded surname of one spelling equals the folded surname of
    # the other spelling.
    surname = author_surname(one)
    assert surname is not None
    assert surname == author_surname(other)


def test_a_greek_letter_inside_a_greek_word_is_not_spelled_out() -> None:
    # expects: letters that belong to a Greek word are transliterated, not named.
    assert fold_text("αβγ") == "abg"


def test_different_words_stay_different() -> None:
    # expects: the fold does not merge titles that share no word.
    assert not set(tokenise("Квантовая теория")) & set(
        tokenise("Classical theory of gravity")
    )
    assert tokenise("Müller") != tokenise("Miller")
    assert tokenise("Mueller") != tokenise("Muller")


def test_the_exact_title_key_keeps_the_unarxive_form() -> None:
    # expects: normalise_title is unchanged by the fold, so that the exact title
    # lookup keeps unarXive's keys (no digraph folding, no Greek names).
    assert normalise_title("Mueller α") == "mueller a"
    assert normalise_title("Müller") == "muller"


# A Müller work is indexed as muller and mueller; each query spelling finds it.
UMLAUT_QUERIES = ["Müller", "Muller", "Mueller", "MÜLLER", "Mu\u0308ller"]


@pytest.mark.parametrize("query", UMLAUT_QUERIES)
def test_every_spelling_of_an_umlaut_word_finds_the_indexed_work(query: str) -> None:
    # expects: the title of a Müller work holds both spellings, and the plain
    # query fold of every spelling is one of them.
    work = Work(OpenAlexId("W1"), title="Müller loops")
    fields = get_index_fields(work)
    (word,) = [w for w in tokenise(query) if w != ""]
    assert word in _words(fields, TITLE_TOKENS_FIELD)
    assert author_surname(query) == word


def test_index_expansion_keeps_word_order_and_only_touches_umlaut_words() -> None:
    # expects: the spelled-out form follows its word; other words appear once.
    assert tokenise_for_index("Über die Müller-Gleichung") == [
        "uber", "ueber", "die", "muller", "mueller", "gleichung",
    ]  # fmt: skip


DISTINCT_FROM = {
    "Xue": "Xu",
    "Yue": "Yu",
    "Bae": "Ba",
    "Choe": "Cho",
    "question": "qution",
}


@pytest.mark.parametrize("word", ["Xue", "Yue", "Bae", "Choe", "question"])
def test_words_with_ue_ae_oe_stay_unchanged_and_distinct(word: str) -> None:
    # expects: no vowel collapse; the fold leaves the word as it is, the index
    # adds nothing, and it differs from the word without the e.
    assert fold_text(word) == word.lower()
    assert tokenise_for_index(word) == [word.lower()]

    assert tokenise(word) != tokenise(DISTINCT_FROM[word])
