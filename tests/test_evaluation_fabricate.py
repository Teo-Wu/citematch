"""Tests of the pure rules of the fabricated absent works.

No test touches the network or an index.
"""

import json

import pytest
from citematch.core.constants import (
    FABRICATE_PROMPT,
    FABRICATE_PURPOSE_IDENTIFIER,
    FABRICATE_RETRY_SENTENCES,
)
from citematch.core.contracts import EntryId, OpenAlexId, Work
from citematch.core.keyed_hash import get_key
from citematch.core.text import get_content_words, get_jaccard
from citematch.evaluation.fabricate import (
    build_fabricated_work,
    build_title_body,
    draw_identifiers,
    draw_pages,
    fabricated_work_from_fields,
    get_vocabulary,
    is_in_bin,
    parse_title_answer,
    pick_donor_work,
    scramble_digits,
    substitute_words,
    work_to_row,
)
from citematch.storage.records import Fields

SEED = 42
ENTRY = EntryId("synth-0000#b0")


def _work(n: int, first_author: str, **changes: object) -> Work:
    fields: dict[str, object] = {
        "title": f"Title {n}",
        "authors": (first_author, "Second Author"),
        "venue": "Physical Review B",
        "year": 2010,
    }
    fields.update(changes)
    return Work(OpenAlexId(f"W{n}"), **fields)  # type: ignore[arg-type]


def test_title_body_adds_the_bin_sentence_only_on_retry() -> None:
    # expects: the first body has the plain prompt, the retry body the bin
    # sentence after it; the seed title is the user message
    first = build_title_body("m", "Seed title", None)
    retry = build_title_body("m", "Seed title", "B1")
    messages = first["messages"]
    assert isinstance(messages, list)
    assert messages[0]["content"] == FABRICATE_PROMPT
    assert messages[1]["content"] == "Seed title"
    retry_messages = retry["messages"]
    assert isinstance(retry_messages, list)
    assert retry_messages[0]["content"] == (
        f"{FABRICATE_PROMPT} {FABRICATE_RETRY_SENTENCES['B1']}"
    )
    assert first["model"] == "m" and first["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"title": "  Spin  waves in\\nmagnets "}', "Spin waves in magnets"),
        ('{"title": ""}', None),
        ('{"title": "..."}', None),
        ('{"title": 3}', None),
        ('{"title": "A", "note": "x"}', None),
        ("not json", None),
        ('["A"]', None),
        (json.dumps({"title": "x" * 301}), None),
    ],
)
def test_parse_title_answer(text: str, expected: str | None) -> None:
    # expects: exactly one string title with a word, white space joined
    assert parse_title_answer(text) == expected


@pytest.mark.parametrize(
    ("value", "slot_bin", "expected"),
    [
        (0.0, "B0", True),
        (0.4999, "B0", True),
        (0.5, "B0", False),
        (0.5, "B1", True),
        (0.7999, "B1", True),
        (0.8, "B1", False),
        (1.0, "B1", False),
        (0.3, "B1", False),
    ],
)
def test_bin_edges(value: float, slot_bin: str, expected: bool) -> None:
    # expects: B0 below 0.5, B1 from 0.5 to below 0.8, nothing at 0.8 or above
    assert is_in_bin(value, slot_bin) is expected


def test_bin_rejects_dropped_bins() -> None:
    # expects: B2 and B3 have no fabricated slot
    with pytest.raises(ValueError):
        is_in_bin(0.9, "B2")


def test_donor_work_has_another_first_author_and_ignores_order() -> None:
    # expects: never the seed, never the seed's first surname, never a work
    # without a year; the choice does not depend on the pool order
    seed = _work(1, "Anna Smith")
    pool = [
        seed,
        _work(2, "A. Smith"),
        _work(3, "Bob Jones", year=None),
        _work(4, "Carla Diaz"),
        _work(5, "Dan Wu"),
    ]
    chosen = pick_donor_work(ENTRY, seed, pool, SEED)
    assert chosen.work_id in {"W4", "W5"}
    assert pick_donor_work(ENTRY, seed, list(reversed(pool)), SEED) == chosen
    with pytest.raises(ValueError):
        pick_donor_work(ENTRY, seed, pool[:3], SEED)


def test_pages_keep_their_shape_and_change() -> None:
    # expects: prefix and zero padding kept, value changed, page count kept,
    # no first page gives none, a draw depends on the attempt
    donor = _work(2, "Bob", first_page="0450", last_page="0459")
    first, last = draw_pages(donor, ENTRY, 0, SEED)
    assert first is not None and len(first) == 4 and first != "0450"
    assert last is not None and len(last) == 4 and int(last) - int(first) == 9
    plain = _work(2, "Bob", first_page="450", last_page="459")
    first, last = draw_pages(plain, ENTRY, 0, SEED)
    assert first is not None and first != "450" and 225 <= int(first) <= 685
    assert last == str(int(first) + 9)
    letter = _work(2, "Bob", first_page="L12")
    first, _ = draw_pages(letter, ENTRY, 0, SEED)
    assert first is not None and first.startswith("L") and first != "L12"
    assert draw_pages(_work(2, "Bob"), ENTRY, 0, SEED) == (None, None)
    assert draw_pages(_work(2, "Bob", first_page="iv"), ENTRY, 0, SEED) == (
        None,
        None,
    )
    draws = {draw_pages(plain, ENTRY, a, SEED)[0] for a in range(10)}
    assert len(draws) > 1


def test_identifiers_follow_the_donor_kinds() -> None:
    # expects: a DOI keeps its prefix, an arXiv id its year and month, an
    # arXiv DOI the drawn arXiv id; no identifier without one on the donor
    donor = _work(2, "Bob", doi="10.1103/PhysRevB.81.123456", arxiv_id="1001.12345")
    doi, arxiv_id = draw_identifiers(donor, ENTRY, 0, SEED)
    assert doi is not None and doi.startswith("10.1103/physrevb.")
    assert doi != "10.1103/physrevb.81.123456"
    assert arxiv_id is not None and arxiv_id.startswith("1001.9")
    assert arxiv_id != "1001.12345"
    preprint = _work(2, "Bob", doi="10.48550/arXiv.1001.12345", arxiv_id="1001.12345")
    doi, arxiv_id = draw_identifiers(preprint, ENTRY, 0, SEED)
    assert doi == f"10.48550/arxiv.{arxiv_id}"
    assert draw_identifiers(_work(2, "Bob"), ENTRY, 0, SEED) == (None, None)
    lettered = _work(2, "Bob", doi="10.32130/src.abc-def")
    doi, _ = draw_identifiers(lettered, ENTRY, 0, SEED)
    assert doi is not None and doi.startswith("10.32130/src.abc-def.")
    assert doi[-4:].isdigit()
    assert draw_identifiers(donor, ENTRY, 1, SEED) != draw_identifiers(
        donor, ENTRY, 0, SEED
    )


def test_fabricated_work_takes_donor_metadata_and_round_trips() -> None:
    # expects: donor authors, venue, year and volume, drawn pages and ids,
    # a fabricated id, and the same work after the JSON round trip
    donor = _work(2, "Bob Jones", volume="81", first_page="450")
    work = build_fabricated_work(
        ENTRY, "A new title", donor, ("312", None), ("10.1103/x.1", None)
    )
    assert work.work_id == "fabricated:synth-0000#b0"
    assert (work.authors, work.venue, work.year, work.volume) == (
        donor.authors,
        donor.venue,
        2010,
        "81",
    )
    assert (work.title, work.first_page, work.doi) == (
        "A new title",
        "312",
        "10.1103/x.1",
    )
    assert work.cited_by_count is None and work.pubmed_id is None
    assert fabricated_work_from_fields(
        Fields(json.loads(json.dumps(work_to_row(work))))
    ) == work
    with pytest.raises(ValueError):
        fabricated_work_from_fields(Fields({**work_to_row(work), "work_id": "W2"}))
    with pytest.raises(ValueError):
        fabricated_work_from_fields(Fields({**work_to_row(work), "year": "2010"}))


VOCABULARY = get_vocabulary(
    [
        "Quantum transport with graphene ribbons",
        "Phonon scattering in silicon nanowires",
        "Topological insulators: surface states",
    ]
)


def test_vocabulary_keeps_long_alphabetic_content_words() -> None:
    # expects: lower case, sorted, no stopwords and no short words
    assert "graphene" in VOCABULARY and "topological" in VOCABULARY
    assert "with" not in VOCABULARY and "in" not in VOCABULARY
    assert list(VOCABULARY) == sorted(VOCABULARY)


def test_fallback_b0_replaces_every_content_word() -> None:
    # expects: no content word of the seed is left; punctuation stays
    seed = "Magnetic order: frustrated spin chains"
    title = substitute_words(seed, "B0", VOCABULARY, ENTRY, 0, SEED)
    assert ":" in title
    assert not get_content_words(seed) & get_content_words(title)


@pytest.mark.parametrize(
    "seed",
    [
        "Magnetic order in frustrated spin chains",
        "Electronic structure of layered cuprate superconductors at low doping",
        "Spin chains",
        "Magnetism",
    ],
)
def test_fallback_b1_lands_between_the_edges(seed: str) -> None:
    # expects: the Jaccard with the seed lies in [0.5, 0.8) for every attempt
    for attempt in range(5):
        title = substitute_words(seed, "B1", VOCABULARY, ENTRY, attempt, SEED)
        value = get_jaccard(get_content_words(seed), get_content_words(title))
        assert 0.5 <= value < 0.8, (title, value)


def test_fallback_is_keyed_by_attempt() -> None:
    # expects: the same attempt gives the same title, other attempts differ
    seed = "Magnetic order in frustrated spin chains"
    one = substitute_words(seed, "B1", VOCABULARY, ENTRY, 0, SEED)
    assert one == substitute_words(seed, "B1", VOCABULARY, ENTRY, 0, SEED)
    others = {
        substitute_words(seed, "B1", VOCABULARY, ENTRY, a, SEED) for a in range(6)
    }
    assert len(others) > 1
    with pytest.raises(ValueError):
        substitute_words("Graphene", "B0", ("graphene",), ENTRY, 0, SEED)


def test_fallback_b0_lengthens_short_titles() -> None:
    # expects: a one-word title becomes three new content words
    title = substitute_words("The Binac", "B0", VOCABULARY, ENTRY, 0, SEED)
    words = get_content_words(title)
    assert len(words) == 3 and "binac" not in words


def _draw(item: str, position: int) -> str:
    """The keyed digit that ``scramble_digits`` draws at a digit position."""
    key = get_key(
        SEED, FABRICATE_PURPOSE_IDENTIFIER, f"{ENTRY}|{item}|{position}"
    )
    return str(key % 10)


def test_scramble_digits_keeps_the_first_digits_and_all_other_characters() -> None:
    # expects: the first `keep` digits and every non-digit stay; each later digit
    # is the keyed draw of its position among the digits.
    text = "10.1103/PhysRevB.12.3456"
    out = scramble_digits(text, 3, ENTRY, "doi", SEED)
    digits = [c for c in text if c.isdigit()]
    drawn = digits[:3] + [_draw("doi", n) for n in range(3, len(digits))]
    assert [c for c in out if c.isdigit()] == drawn
    assert [c for c in out if not c.isdigit()] == [c for c in text if not c.isdigit()]


def test_scramble_digits_with_keep_beyond_the_digit_count_changes_nothing() -> None:
    # expects: no digit is replaced if the text has no more than `keep` digits.
    assert scramble_digits("ab12cd", 2, ENTRY, "p", SEED) == "ab12cd"
    assert scramble_digits("ab12cd", 9, ENTRY, "p", SEED) == "ab12cd"
    assert scramble_digits("", 0, ENTRY, "p", SEED) == ""


def test_scramble_digits_first_digit_replaces_only_the_first_drawn_digit() -> None:
    # expects: with first_digit the digit right after the kept ones is that digit
    # and the later digits are still drawn.
    out = scramble_digits("a1b2c3d4", 1, ENTRY, "p", SEED, first_digit="9")
    assert out == f"a1b9c{_draw('p', 2)}d{_draw('p', 3)}"


def test_scramble_digits_ignores_first_digit_when_nothing_is_replaced() -> None:
    # expects: first_digit does not touch the kept digits.
    out = scramble_digits("12", 2, ENTRY, "p", SEED, first_digit="9")
    assert out == "12"


def test_scramble_digits_gives_equal_layouts_equal_new_digits() -> None:
    # expects: the new digits depend on the digit position, not on the text, so
    # two texts with one layout get the same replacement.
    first = scramble_digits("a1b2c3", 1, ENTRY, "p", SEED)
    second = scramble_digits("x-7 8 9", 1, ENTRY, "p", SEED)
    assert [c for c in first if c.isdigit()] == ["1", _draw("p", 1), _draw("p", 2)]
    assert [c for c in second if c.isdigit()] == ["7", _draw("p", 1), _draw("p", 2)]


def test_scramble_digits_is_keyed_by_entry_and_purpose_item() -> None:
    # expects: the same call repeats; another entry or purpose item draws other
    # digits (checked on a long digit run so a collision is not plausible).
    text = "1" * 30
    base = scramble_digits(text, 0, ENTRY, "doi", SEED)
    assert scramble_digits(text, 0, ENTRY, "doi", SEED) == base
    assert scramble_digits(text, 0, EntryId("synth-0000#b1"), "doi", SEED) != base
    assert scramble_digits(text, 0, ENTRY, "pages", SEED) != base
    assert len(base) == 30 and base.isdigit()
