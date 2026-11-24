"""Fabricated cited works for the absent cases of the synthetic set.

An absent case of the synthetic reference set cites a work that does not
exist. It is built from two real works of the same type class: the seed T
(the former absent target) gives the title, which a language model rewrites
into a plausible title of a different paper of the same field, and the donor
work U (another work of the class with another first author) gives the
authors, the year and the venue. The volume, the pages and the identifiers
keep the shape of U's but get keyed new digits, so that an absent reference
looks like a present one and still points at no indexed work.

This module holds the pure rules: the request body and the parsing of the
answer, the bin test of a fabricated title, the keyed choice of U, the keyed
volume, page and identifier draws, the word-substitution fallback and the
JSON form of a fabricated work. The tool ``tools/dataset/FabricateAbsent.py``
asks the model, measures the titles against the index and writes the
records. Every random choice is a keyed hash of a purpose and an item,
hashed with ``citematch.core.keyed_hash.get_key`` and the seed of the run.

The module depends only on the core and storage packages.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Sequence
from enum import StrEnum

from citematch.core.constants import (
    CLOSENESS_HIGH_EDGE,
    CLOSENESS_LOW_EDGE,
    CLOSENESS_STOPWORDS,
    FABRICATE_ANSWER_KEY,
    FABRICATE_KEEP_DENOMINATOR,
    FABRICATE_KEEP_MIN_POSITIONS,
    FABRICATE_KEEP_NUMERATOR,
    FABRICATE_MAX_TITLE_CHARS,
    FABRICATE_MIN_B0_CONTENT_WORDS,
    FABRICATE_MIN_SUFFIX_DIGITS,
    FABRICATE_MIN_WORD_LENGTH,
    FABRICATE_PAGE_MARGIN,
    FABRICATE_PAGE_SPREAD_DIVISOR,
    FABRICATE_PROMPT,
    FABRICATE_PURPOSE_DONOR_WORK,
    FABRICATE_PURPOSE_FALLBACK,
    FABRICATE_PURPOSE_IDENTIFIER,
    FABRICATE_PURPOSE_PAGE,
    FABRICATE_RETRY_SENTENCES,
    FABRICATE_WORK_PREFIX,
    GENERATE_ARXIV_DOI_PREFIX,
    TEMPERATURE,
)
from citematch.core.contracts import EntryId, OpenAlexId, Work
from citematch.core.keyed_hash import get_key
from citematch.core.text import author_surname, spell_umlauts_out, tokenise
from citematch.storage.records import Fields

# A token split into leading punctuation, its word and trailing punctuation.
_TOKEN_PARTS = re.compile(r"^(\W*)(.*?)(\W*)$")
# The first run of digits of a page, with what stands before and after it.
_PAGE_PARTS = re.compile(r"^(\D*)(\d+)(.*)$")


class TitlePath(StrEnum):
    """How the title of a fabricated work was made.

    ``FIRST_PROMPT`` is the answer to the first request, ``SECOND_PROMPT``
    the answer to the second request with the bin sentence, and
    ``FALLBACK`` a keyed word substitution of the seed title.
    """

    FIRST_PROMPT = "first_prompt"
    SECOND_PROMPT = "second_prompt"
    FALLBACK = "fallback"


def build_title_body(
    model: str, seed_title: str, retry_bin: str | None
) -> dict[str, object]:
    """Build the request body that asks the model for a new title.

    The layout is that of the extraction requests (model, temperature, no
    fallback model, a JSON answer, a system and a user message), so the
    extraction client and its answer cache serve it unchanged. Without
    ``retry_bin`` the system message is ``FABRICATE_PROMPT``; with it, the
    bin sentence of ``FABRICATE_RETRY_SENTENCES`` follows.

    Raises
    ------
    KeyError:
        If ``retry_bin`` names no bin with a retry sentence.
    """
    system = FABRICATE_PROMPT
    if retry_bin is not None:
        system = f"{system} {FABRICATE_RETRY_SENTENCES[retry_bin]}"
    return {
        "model": model,
        "temperature": TEMPERATURE,
        "disable_fallbacks": True,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": seed_title},
        ],
    }


def parse_title_answer(text: str) -> str | None:
    """Return the title of an answer, or ``None`` if the answer is unusable.

    The answer must be one JSON object whose only key is
    ``FABRICATE_ANSWER_KEY`` and whose value is a string with at least one
    word and at most ``FABRICATE_MAX_TITLE_CHARS`` characters. Runs of white
    space are joined into single spaces.
    """
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict) or set(parsed) != {FABRICATE_ANSWER_KEY}:
        return None
    value = parsed[FABRICATE_ANSWER_KEY]
    if not isinstance(value, str):
        return None
    title = " ".join(value.split())
    if not tokenise(title) or len(title) > FABRICATE_MAX_TITLE_CHARS:
        return None
    return title


def is_in_bin(value: float, slot_bin: str) -> bool:
    """Tell whether a closeness value lands in the bin of a slot.

    ``B0`` takes values below the low edge, ``B1`` values from the low edge
    up to, but not including, the high edge. A value at or above the high
    edge (a near-identical neighbour) fits no slot.

    Raises
    ------
    ValueError:
        If the slot bin is neither ``B0`` nor ``B1``.
    """
    if slot_bin == "B0":
        return value < CLOSENESS_LOW_EDGE
    if slot_bin == "B1":
        return CLOSENESS_LOW_EDGE <= value < CLOSENESS_HIGH_EDGE
    raise ValueError(f"a fabricated work has no slot in bin {slot_bin!r}")


def get_first_surname(work: Work) -> str | None:
    """Return the folded surname of the first author that has one."""
    for name in work.authors or ():
        if surname := author_surname(name):
            return surname
    return None


def get_surname_readings(name: str) -> frozenset[str]:
    """Return every folded word that the metadata step may read as a surname.

    These are the surname of ``author_surname``, the same with umlauts
    spelled out, and the first word of the name (a surname written first,
    as in "Smith JA"). The set is deliberately wide: it serves a clash test
    in which a false clash only costs a redraw.
    """
    readings = {
        author_surname(name),
        author_surname(spell_umlauts_out(name)),
        *tokenise(name)[:1],
    }
    return frozenset(reading for reading in readings if reading)


def pick_donor_work(
    entry_id: EntryId, seed_work: Work, pool: Sequence[Work], seed: int
) -> Work:
    """Choose the donor work U of the authors, the year and the venue.

    The candidates are the works of ``pool`` (the works of the seed's class)
    other than the seed that have authors and a year and whose first-author
    surname differs from the seed's. The candidate with the lowest keyed
    hash of the entry id and its work id is chosen, so the choice does not
    depend on the order of the pool.

    Raises
    ------
    ValueError:
        If no work of the pool qualifies.
    """
    seed_surname = get_first_surname(seed_work)
    candidates = [
        work
        for work in pool
        if work.work_id != seed_work.work_id
        and work.year is not None
        and (surname := get_first_surname(work)) is not None
        and surname != seed_surname
    ]
    if not candidates:
        raise ValueError(f"no donor work for {entry_id}")
    return min(
        candidates,
        key=lambda work: (
            get_key(seed, FABRICATE_PURPOSE_DONOR_WORK, f"{entry_id}|{work.work_id}"),
            work.work_id,
        ),
    )


def draw_pages(
    donor: Work, entry_id: EntryId, attempt: int, seed: int
) -> tuple[str | None, str | None]:
    """Draw a keyed first and last page in the shape of the donor's pages.

    The first run of digits of the donor's first page is replaced by a
    number drawn from about half to one and a half times its value (never
    the value itself), with the same number of digits if it had leading
    zeros; a letter prefix such as "L" or "e" and any suffix stay. A last
    page keeps the donor's page count. A donor without a first page gives
    none; a first page without a digit is dropped together with the last
    page, because it could not be changed.

    Returns
    -------
    first_page: str | None
        The drawn first page.
    last_page: str | None
        The drawn last page, or ``None`` if the donor has none that can be
        shifted with the first page.
    """
    if not donor.first_page:
        return None, None
    match = _PAGE_PARTS.match(donor.first_page)
    if match is None:
        return None, None
    before, digits, after = match.groups()
    value = int(digits)
    low = max(1, value // FABRICATE_PAGE_SPREAD_DIVISOR)
    high = (
        value + value // FABRICATE_PAGE_SPREAD_DIVISOR + FABRICATE_PAGE_MARGIN
    )
    key = get_key(seed, FABRICATE_PURPOSE_PAGE, f"{entry_id}|{attempt}")
    drawn = low + key % (high - low)
    if drawn >= value:
        # The donor's own value is skipped, so the page always changes.
        drawn += 1
    width = len(digits) if digits.startswith("0") else 0
    first = f"{before}{str(drawn).zfill(width)}{after}"
    last = None
    if donor.last_page and donor.last_page.isdigit() and digits == donor.first_page:
        span = int(donor.last_page) - value
        if span > 0:
            last = str(drawn + span).zfill(width)
    return first, last


def scramble_digits(
    text: str,
    keep: int,
    entry_id: EntryId,
    purpose_item: str,
    seed: int,
    first_digit: str | None = None,
) -> str:
    """Replace every digit of ``text`` after the first ``keep`` digits.

    Each new digit is a keyed draw of the entry, ``purpose_item`` and the
    digit's position among the digits, so two texts with the same digit
    layout get the same new digits. With ``first_digit`` the first replaced
    digit is that digit instead of a draw.
    """
    out = []
    seen = 0
    for char in text:
        if char.isdigit():
            if seen == keep and first_digit is not None:
                char = first_digit
            elif seen >= keep:
                key = get_key(
                    seed,
                    FABRICATE_PURPOSE_IDENTIFIER, f"{entry_id}|{purpose_item}|{seen}"
                )
                char = str(key % 10)
            seen += 1
        out.append(char)
    return "".join(out)


def draw_identifiers(
    donor: Work, entry_id: EntryId, attempt: int, seed: int
) -> tuple[str | None, str | None]:
    """Draw a keyed DOI and arXiv id in the shape of the donor's identifiers.

    A fabricated work carries an identifier of a kind only if the donor
    does, so that the masking of the generator removes the same kinds of
    text from absent and present references. The arXiv id keeps its first
    four digits (the year and month, or the old-style year and month); its
    sequence number starts with a 9 and the rest of its digits are drawn.
    An arXiv DOI gets the drawn arXiv id; any other DOI keeps its registrant
    prefix and gets new digits in its suffix, and a suffix with fewer than
    four digits (a dense series such as "stag211") gets four drawn digits
    appended.
    The draw depends on ``attempt``, so a draw that meets an indexed work can
    be repeated.

    Returns
    -------
    doi: str | None
        The drawn DOI, lower case.
    arxiv_id: str | None
        The drawn arXiv id.
    """
    arxiv_id = None
    if donor.arxiv_id:
        arxiv_id = _scramble_arxiv_id(donor.arxiv_id, entry_id, attempt, seed)
    doi = None
    if donor.doi:
        lowered = donor.doi.lower()
        if lowered.startswith(GENERATE_ARXIV_DOI_PREFIX):
            rest = lowered[len(GENERATE_ARXIV_DOI_PREFIX) :]
            doi = GENERATE_ARXIV_DOI_PREFIX + _scramble_arxiv_id(
                rest, entry_id, attempt, seed
            )
        else:
            prefix, slash, suffix = lowered.partition("/")
            if sum(char.isdigit() for char in suffix) < FABRICATE_MIN_SUFFIX_DIGITS:
                # A short series is often full in the index, and a suffix
                # without a digit could not change at all.
                suffix = f"{suffix}.0000"
            doi = (
                prefix
                + slash
                + scramble_digits(suffix, 0, entry_id, f"doi{attempt}", seed)
            )
    return doi, arxiv_id


def _scramble_arxiv_id(
    arxiv_id: str, entry_id: EntryId, attempt: int, seed: int
) -> str:
    """Draw the digits of an arXiv id after its year and month.

    The sequence number starts with a 9, so that it lies above the numbers
    that most months reached and rarely names a real preprint.
    """
    item = f"arxiv{attempt}"
    return scramble_digits(arxiv_id, 4, entry_id, item, seed, first_digit="9")


def build_fabricated_work(
    entry_id: EntryId,
    title: str,
    donor: Work,
    pages: tuple[str | None, str | None],
    identifiers: tuple[str | None, str | None],
) -> Work:
    """Build the fabricated work of an absent entry.

    It has the given title, the authors, the venue and the year of the
    donor, the donor's volume (which fits the venue and the year), the drawn
    pages and identifiers, no other identifier and no citation count. Its
    work id is ``FABRICATE_WORK_PREFIX`` followed by the entry id, which is
    never an OpenAlex id.
    """
    first_page, last_page = pages
    doi, arxiv_id = identifiers
    return Work(
        work_id=OpenAlexId(f"{FABRICATE_WORK_PREFIX}{entry_id}"),
        title=title,
        authors=donor.authors,
        venue=donor.venue,
        year=donor.year,
        doi=doi,
        arxiv_id=arxiv_id,
        volume=donor.volume,
        first_page=first_page,
        last_page=last_page,
        issn_l=donor.issn_l,
    )


def is_content_word(word: str) -> bool:
    """Tell whether a word has a folded token that is not a stopword."""
    return any(token not in CLOSENESS_STOPWORDS for token in tokenise(word))


def get_vocabulary(titles: Iterable[str]) -> tuple[str, ...]:
    """Return the substitute words of the fallback, sorted and unique.

    A substitute word is a title word made only of letters, with at least
    ``FABRICATE_MIN_WORD_LENGTH`` of them, that is a content word; it is
    kept in lower case.
    """
    words = set()
    for title in titles:
        for token in title.split():
            word = _split_token(token)[1].lower()
            if (
                word.isalpha()
                and len(word) >= FABRICATE_MIN_WORD_LENGTH
                and is_content_word(word)
            ):
                words.add(word)
    return tuple(sorted(words))


def substitute_words(
    title: str,
    slot_bin: str,
    vocabulary: Sequence[str],
    entry_id: EntryId,
    attempt: int,
    seed: int,
) -> str:
    """Rewrite a seed title by keyed word substitution (the fallback).

    For ``B0`` every content word of the title is replaced, and a title with
    fewer than ``FABRICATE_MIN_B0_CONTENT_WORDS`` content words gets
    substitute words appended up to that number. For ``B1`` with
    ``n`` content words, ``ceil(2n / 3)`` stay and the others are replaced,
    which puts the content-word Jaccard with the seed between one half and
    four fifths; a title with fewer than three content words keeps them all
    and gets one substitute word appended. Which words stay and which
    substitutes are taken are keyed draws of the entry and the attempt.
    Substitutes are never words of the seed title; a replaced word that
    began with a capital letter gets a capitalised substitute, and its
    surrounding punctuation stays.

    Raises
    ------
    ValueError:
        If the vocabulary has no word that is not in the seed title.
    """
    tokens = title.split()
    own = set(tokenise(title))
    choices = [word for word in vocabulary if not own.intersection(tokenise(word))]
    if not choices:
        raise ValueError(f"no substitute words for {entry_id}")
    positions = [i for i, t in enumerate(tokens) if is_content_word(t)]
    item = f"{entry_id}|{attempt}"

    def take(slot: int) -> str:
        key = get_key(seed, FABRICATE_PURPOSE_FALLBACK, f"{item}|word|{slot}")
        return choices[key % len(choices)]

    if slot_bin == "B0":
        replaced = positions
    elif len(positions) >= FABRICATE_KEEP_MIN_POSITIONS:
        kept = math.ceil(
            FABRICATE_KEEP_NUMERATOR * len(positions) / FABRICATE_KEEP_DENOMINATOR
        )
        ordered = sorted(
            positions,
            key=lambda i: get_key(seed, FABRICATE_PURPOSE_FALLBACK, f"{item}|keep|{i}"),
        )
        replaced = sorted(ordered[kept:])
    else:
        return f"{title} {take(len(tokens)).capitalize()}"
    out = list(tokens)
    for position in replaced:
        before, word, after = _split_token(tokens[position])
        substitute = take(position)
        if word[:1].isupper():
            substitute = substitute.capitalize()
        out[position] = f"{before}{substitute}{after}"
    if slot_bin == "B0":
        # A title of one or two content words is often the exact title of
        # some indexed work; substitutes are appended up to the minimum.
        for extra in range(FABRICATE_MIN_B0_CONTENT_WORDS - len(positions)):
            word = take(len(tokens) + extra)
            out.append(word.capitalize() if tokens[-1][:1].isupper() else word)
    return " ".join(out)


def _split_token(token: str) -> tuple[str, str, str]:
    """Split a token into leading punctuation, its word and trailing punctuation."""
    match = _TOKEN_PARTS.match(token)
    assert match is not None, "the pattern matches every string"
    before, word, after = match.groups()
    return before, word, after


def work_to_row(work: Work) -> dict[str, object]:
    """Return the JSON form of a fabricated work (the fields it can have)."""
    return {
        "work_id": work.work_id,
        "title": work.title,
        "authors": list(work.authors) if work.authors is not None else None,
        "venue": work.venue,
        "year": work.year,
        "doi": work.doi,
        "arxiv_id": work.arxiv_id,
        "volume": work.volume,
        "first_page": work.first_page,
        "last_page": work.last_page,
        "issn_l": work.issn_l,
    }


def fabricated_work_from_fields(fields: Fields) -> Work:
    """Read a fabricated work from its JSON form (see ``work_to_row``).

    Raises
    ------
    ValueError:
        If a field is missing or has the wrong type, or the work id is not a
        fabricated id.
    """
    work_id = fields.get_str("work_id")
    if not work_id.startswith(FABRICATE_WORK_PREFIX):
        raise ValueError(f"not a fabricated work id: {work_id!r}")
    return Work(
        work_id=OpenAlexId(work_id),
        title=fields.get_opt_str("title"),
        authors=fields.get_opt_str_tuple("authors"),
        venue=fields.get_opt_str("venue"),
        year=fields.get_opt_int("year"),
        doi=fields.get_opt_str("doi"),
        arxiv_id=fields.get_opt_str("arxiv_id"),
        volume=fields.get_opt_str("volume"),
        first_page=fields.get_opt_str("first_page"),
        last_page=fields.get_opt_str("last_page"),
        issn_l=fields.get_opt_str("issn_l"),
    )
