"""Contract tests for ``core/text.py`` (the unarXive title normalisation)."""

import pytest
from citematch.core.text import normalise_biblio_token, normalise_title


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("  Deep-Learning: Methods!  ", "deep learning methods"),
        ("Bob's Method", "bob s method"),
        ("Bob’s “New” Method", "bob s new method"),
        ("Café Résumé", "cafe resume"),
        ("Self-Attention", "self attention"),
        ("", ""),
        ("?! --", ""),
    ],
    ids=[
        "case-punctuation-white-space",
        "apostrophe-is-a-separator",
        "typographic-quotes",
        "accents",
        "hyphen",
        "empty",
        "symbols-only",
    ],
)
def test_normalise_title_follows_the_unarxive_rules(title: str, expected: str) -> None:
    # expects: non-word runs become one space, quotes are not deleted, accents are
    # transliterated, the result is stripped and lower case
    assert normalise_title(title) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("041701(R)", "41701"),
        ("0", "0"),
        ("000", "0"),
        ("L5", "l5"),
        ("0a1", "0a1"),
        ("54(2)", "54"),
        ("1862-1868", "1862"),
        ("E1234", "e1234"),
        ("  S12 ", "s12"),
        ("---", ""),
        ("", ""),
    ],
)
def test_normalise_biblio_token(value: str, expected: str) -> None:
    # expects: lower case, first run of letters and digits, leading zeros of numbers
    # dropped, letter prefixes kept
    assert normalise_biblio_token(value) == expected
