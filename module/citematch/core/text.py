"""Text normalisation shared by the steps.

The normalisation is that of the unarXive reference matching
(``match_references_openalex.py``).
"""

import re
import unicodedata

from unidecode import unidecode

from citematch.core.constants import (
    ABBREVIATION,
    ARXIV_PREFIX,
    ARXIV_SUFFIX,
    AUTHOR_NAME_SUFFIXES,
    AUTHOR_TRAILING_ET_AL,
    CAPITAL,
    CLOSENESS_STOPWORDS,
    DOI_PREFIX,
    GREEK_LETTER_NAMES,
    INITIALS_BLOCK,
    JOURNAL_WORDS,
    MAX_JOURNAL_NAME_WORDS,
    NON_WORD,
    SURNAME_FIRST_MIN_LETTERS,
)

# A single Greek letter that is not part of a Greek word: no other letter of the
# Greek blocks directly before or after it. Greek words are transliterated
# letter by letter instead, because "ellenika" matches "Ελληνικά".
_LONE_GREEK_LETTER = re.compile(
    r"(?<![\u0370-\u03ff\u1f00-\u1fff])([\u03b1-\u03c9])"
    r"(?![\u0370-\u03ff\u1f00-\u1fff])"
)

# A character of a script that is written without spaces (kana, Han, Hangul).
# Each one becomes its own word, so that the placement of spaces in the source
# does not matter and a kana is not glued to the syllable of the next kanji.
_UNSPACED_SCRIPT = re.compile(
    "[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)

# The two-letter spellings of the German umlauts.
_UMLAUT_DIGRAPHS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})


def fold_text(text: str) -> str:
    """Return the text in the form in which all words are compared.

    This is the one folding of the project; the index and every query go
    through it (``tokenise``), so that two spellings of a word meet in the
    same form. The steps, in this order:

    1. NFKC and casefolding: ligatures, full-width letters and ``ß`` (``ss``).
    2. A Greek letter that stands alone becomes its name, so a maths title
       with ``α`` meets one with ``alpha``.
    3. ``unidecode``: accents go, letters without a decomposition become
       Latin (``æ`` gives ``ae``, ``ø`` gives ``o``, ``ł`` gives ``l``),
       and whole Cyrillic, Greek or CJK words become their Latin
       transliteration, lower-cased again. Every kana, Han or Hangul
       character is its own word, so a title without spaces still has words.

    The result may still contain punctuation; callers split it on
    ``NON_WORD``. Translated titles are not matched.
    """
    folded = unicodedata.normalize("NFKC", text).casefold()
    named = _LONE_GREEK_LETTER.sub(
        lambda match: f" {GREEK_LETTER_NAMES[match.group(1)]} ", folded
    )
    spaced = _UNSPACED_SCRIPT.sub(lambda match: f" {match.group()} ", named)
    return unidecode(spaced).lower()


def spell_umlauts_out(text: str) -> str:
    """Return the text with ä, ö and ü written as ``ae``, ``oe`` and ``ue``.

    Only the index uses this: a word with an umlaut is indexed in both
    spellings, so that Müller is found by Muller, Mueller and Müller. The
    query is folded plainly (ü gives u) and never spelled out.
    """
    return unicodedata.normalize("NFKC", text).casefold().translate(_UMLAUT_DIGRAPHS)


def normalise_title(text: str) -> str:
    """Return the text in the title form of unarXive's reference matching.

    The steps, in this order: every run of non-word characters (regex
    ``\\W+``) becomes one space; white space is collapsed; the text is
    decomposed (NFD) and transliterated to ASCII with ``unidecode``;
    it is stripped and lower-cased. Quotes are not deleted, so "Bob's"
    becomes "bob s". Nothing is dropped, so a one-word title stays one word.
    The retrieval and the exact-title lookup use the same function, so that a
    title key and a title comparison always agree.
    """
    spaced = " ".join(NON_WORD.sub(" ", text).split())
    return unidecode(unicodedata.normalize("NFD", spaced)).strip().lower()


_BIBLIO_TOKEN = re.compile(r"[a-z0-9]+")


def normalise_biblio_token(value: str) -> str:
    """Return the lookup form of a volume or page number.

    The value is NFKC-normalised and lower-cased, and only its first run of
    ASCII letters and digits is kept: "041701(R)" gives "041701", "54(2)"
    gives "54", "1862-1868" gives "1862" and "E1234" gives "e1234". Leading
    zeros of a purely numeric token are dropped ("041701" gives "41701", "0"
    stays "0"); letter prefixes stay, because "L5" and "5" are different
    pages. The result is empty if the value has no such character. The
    index and the reference side use this one function, so that a
    cited page and an indexed page always compare in the same form.
    """
    match = _BIBLIO_TOKEN.search(unicodedata.normalize("NFKC", value).casefold())
    if not match:
        return ""
    token = match.group()
    return (token.lstrip("0") or "0") if token.isdigit() else token


def normalise_doi(doi: str) -> str:
    """Return the lookup form of a DOI: no resolver prefix, lower case."""
    return DOI_PREFIX.sub("", doi.strip()).lower()


def normalise_arxiv_id(arxiv_id: str) -> str:
    """Return the lookup form of an arXiv id: no prefix, version or ``.pdf``."""
    return ARXIV_SUFFIX.sub("", ARXIV_PREFIX.sub("", arxiv_id.strip())).lower()


def tokenise(text: str) -> list[str]:
    """Split text into folded words.

    The text is folded with ``core.text.fold_text`` and split on non-word
    characters. The index folds titles with it and retrieval folds the query
    with it, so both agree.
    """
    return NON_WORD.sub(" ", fold_text(text)).split()


def is_venue_like(title: str, venue: str | None) -> bool:
    """Return whether an extracted title is really the venue.

    This is true if the normalised title equals or is contained in the
    normalised venue (on token boundaries, only if the venue has tokens),
    if the title is a journal extraction made only of
    abbreviations, single capitals and tokens with a digit (at least one
    abbreviation), or if it is a short journal name.
    """
    words = " ".join(tokenise(title))
    place = " ".join(tokenise(venue or ""))
    if place and f" {words} " in f" {place} ":
        return True
    tokens = title.replace(",", " ").split()
    if any(ABBREVIATION.fullmatch(t) for t in tokens) and all(
        ABBREVIATION.fullmatch(t) or CAPITAL.fullmatch(t) or any(c.isdigit() for c in t)
        for t in tokens
    ):
        return True
    return len(tokens) <= MAX_JOURNAL_NAME_WORDS and bool(
        JOURNAL_WORDS & set(words.split())
    )


def author_surname(name: str) -> str | None:
    """Return the folded surname of an author name, or ``None`` if it has none.

    If the name has a comma, the surname is the last word before the first
    comma (``"Creutz, M."``); otherwise it is the last word of the name
    (``"M. Creutz"``). Words of one letter (initials) are skipped when a
    longer word exists, so ``"Creutz M."`` also gives ``creutz``. Words are
    folded with ``tokenise``. The index and the query builder both use this.
    """
    head = name.split(",", 1)[0] if "," in name else name
    words = tokenise(head) or tokenise(name)
    long_words = [word for word in words if len(word) > 1]
    candidates = long_words or words
    return candidates[-1] if candidates else None


def get_surname_spellings(name: str) -> set[str]:
    """Return the folded readings of the surname of an author name.

    A trailing "et al." and a generational suffix such as "Jr." are removed
    first, from the whole name and from the part before a comma
    (``_strip_name_tail``). The surname is then taken with ``author_surname``:
    the last word before a comma, otherwise the last word, so that
    "Smith, J.", "J. Smith" and "John A. Smith" all give ``smith``. A name
    without a comma that ends in a block of two or three capitals, such as
    "Smith JA", may be written surname first; for it the first word is a
    second reading, if that word is surname-shaped (``_is_surname_shaped``).
    An all-capitals surname as in "Wei LIU" or "J. LIU" gives no such reading.
    Every reading is also given with umlauts spelled out, so that "Müller"
    and "Mueller" meet. Two names share a surname if their sets
    share one exact folded word; there is no fuzzy comparison.
    """
    if "," in name:
        head, rest = name.split(",", 1)
        name = f"{_strip_name_tail(head)},{rest}"
    words = _strip_name_tail(name).split()
    forms = [" ".join(words)]
    if (
        "," not in forms[0]
        and len(words) > 1
        and INITIALS_BLOCK.fullmatch(words[-1])
        and _is_surname_shaped(words[0])
    ):
        forms.append(words[0])
    spellings = (
        author_surname(spelling)
        for form in forms
        for spelling in (form, spell_umlauts_out(form))
    )
    return {surname for surname in spellings if surname is not None}


def _is_surname_shaped(word: str) -> bool:
    """Tell whether a word is a capitalised word that is long enough for a surname.

    Initials such as "J." and short given names such as "Wei" do not count.
    """
    return (
        len(word) >= SURNAME_FIRST_MIN_LETTERS and word.isalpha() and word.istitle()
    )


def _strip_name_tail(name: str) -> str:
    """Return the name without a trailing "et al." or generational suffix.

    The removal is repeated, so "Smith Jr. et al." gives "Smith", but at
    least one word is always kept, so that a name that is only "Jr" stays.
    """
    words = name.split()
    et_al = list(AUTHOR_TRAILING_ET_AL)
    while len(words) > 1:
        tail = [_fold_word(w) for w in words[-len(et_al) :]]
        if len(words) > len(et_al) and tail == et_al:
            words = words[: -len(et_al)]
        elif _fold_word(words[-1]) in AUTHOR_NAME_SUFFIXES:
            words = words[:-1]
        else:
            break
    return " ".join(words)


def _fold_word(word: str) -> str:
    """Return a word folded with ``tokenise`` and its punctuation dropped."""
    return "".join(tokenise(word))


def get_content_words(title: str | None) -> frozenset[str]:
    """Return the folded words of a title without the stopwords.

    The words are those of ``core.text.tokenise``, the folding of the
    index; a missing title has no words.
    """
    if not title:
        return frozenset()
    return frozenset(w for w in tokenise(title) if w not in CLOSENESS_STOPWORDS)


def get_jaccard(first: frozenset[str], second: frozenset[str]) -> float:
    """Return the Jaccard similarity of two word sets, 0.0 if both are empty."""
    union = first | second
    return len(first & second) / len(union) if union else 0.0
