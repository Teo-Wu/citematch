"""Render synthetic reference strings from OpenAlex metadata with donor noise.

A synthetic reference is the metadata of one target work (a ``Work`` of the
local index) written as a raw reference string, with the noise of one real
donor string of the silver development split. The donor profile comes from
``tools/dataset/FitStringProfiles.py``; it says how the donor showed its own
gold work: title status and typo rate, author format, how many authors and
"et al.", venue status, whether year, volume and pages are present, LaTeX
residue, formula placeholders, the identifiers the masking cut and the
artefacts it left. The renderer applies all of these features of one donor
to the target, so that the features keep the correlations of a real string.

The profiles do not record the order of the fields. The order is therefore
a modelling choice: the citation style follows the author format and
whether the title is shown (``choose_style``).

The identifiers that the donor's masking cut (``cut_kinds``) are written
with the target's own DOI or arXiv id. The caller then masks the string
exactly as the silver set masks
(``citematch.evaluation.masking.mask_like_silver``), so the seams and
artefacts of the masking arise the same way.

Every function here is pure: no file, no index and no network. Every choice
is a keyed hash of the seed, a purpose and the entry id
(``citematch.core.keyed_hash.get_key``), so a fixed seed gives the same
strings byte for byte.
"""

from __future__ import annotations

import unicodedata
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from citematch.core.constants import (
    GENERATE_ARXIV_DOI_PREFIX,
    GENERATE_DONOR_FORMULAS,
    GENERATE_DROP_DIVISOR,
    GENERATE_ENTRIES_PER_PAPER,
    GENERATE_LATEX_ACCENTS,
    GENERATE_LONG_WORD_LETTERS,
    GENERATE_MAX_LATEX,
    GENERATE_MIN_TRUNCATE_WORDS,
    GENERATE_PURPOSE_DONOR,
    GENERATE_PURPOSE_FORMULA,
    GENERATE_PURPOSE_LATEX,
    GENERATE_PURPOSE_STYLE,
    GENERATE_PURPOSE_TITLE,
    GENERATE_PURPOSE_TWIN_ENTRY,
    GENERATE_PURPOSE_TWIN_SAMPLE,
    GENERATE_PURPOSE_TYPO,
    GENERATE_STYLE_FIRST_SHARE,
    GENERATE_SURNAME_PARTICLES,
    GENERATE_TRANSLITERATION,
    GENERATE_TRUNCATE_KEEP,
    GENERATE_TWIN_BIN,
    GENERATE_TWIN_PREFIX,
    GENERATE_TYPO_OPERATIONS,
    PROFILE_SUBTITLE_SEPARATORS,
    PROFILE_TYPO_MIN_LETTERS,
    SYNTH_VENUE_ABBREVIATIONS,
    SYNTH_VENUE_ALTERNATIVE_SEPARATOR,
    SYNTH_VENUE_CUT_AFTER_LETTERS,
    SYNTH_VENUE_DROPPED_WORDS,
    SYNTH_VENUE_KEPT_LETTERS,
    SYNTH_VENUE_MIN_WORDS,
)
from citematch.core.contracts import (
    EntryId,
    OpenAlexId,
    Work,
    split_entry_id,
)
from citematch.core.keyed_hash import get_key, get_unit
from citematch.core.text import normalise_arxiv_id, normalise_doi
from citematch.storage.records import Fields

# The two values of the presence of a target in the targets file.
PRESENT = "present"
ABSENT = "absent"


class TitleStatus(StrEnum):
    """How the gold title appears in a donor string."""

    VERBATIM = "verbatim"
    CASE_CHANGED = "case_changed"
    SUBTITLE_DROPPED = "subtitle_dropped"
    TRUNCATED = "truncated"
    FORMULA = "formula"
    WORD_EDITS = "word_edits"
    MISSING = "missing"


class VenueStatus(StrEnum):
    """How the gold venue appears in a donor string."""

    FULL = "full"
    ABBREVIATED = "abbreviated"
    DROPPED = "dropped"
    MACRO_LOST = "macro_lost"
    NO_GOLD = "no_gold"


class AuthorFormat(StrEnum):
    """How the first author found in a donor string is written."""

    SURNAME_INITIALS = "surname_initials"
    INITIALS_SURNAME = "initials_surname"
    FULL_NAME = "full_name"
    SURNAME_GIVEN = "surname_given"
    SURNAME_ONLY = "surname_only"
    OTHER = "other"
    NONE = "none"


class CitationStyle(StrEnum):
    """The field order and punctuation of a rendered string."""

    # Authors, venue, volume, page and year, no title (old physics style).
    TITLELESS = "titleless"
    # Authors, year, venue, volume and page, no title (astronomy style).
    TITLELESS_YEAR_FIRST = "titleless_year_first"
    # Authors, title, venue, volume, page and the year in parentheses.
    APS = "aps"
    # Authors, quoted title, venue, "vol." and "pp.", year.
    IEEE = "ieee"
    # Authors, year in parentheses, title, venue, volume and pages.
    APA = "apa"
    # Authors, year, title, venue, volume and page, all comma-separated.
    HARVARD = "harvard"
    # Full names, title, venue, volume:pages and year.
    ACM = "acm"


# The two styles among which the keyed hash picks, per author format, when
# the title is shown and when it is not.
_TITLED_STYLES = {
    AuthorFormat.INITIALS_SURNAME: (CitationStyle.APS, CitationStyle.IEEE),
    AuthorFormat.OTHER: (CitationStyle.APS, CitationStyle.IEEE),
    AuthorFormat.NONE: (CitationStyle.APS, CitationStyle.IEEE),
    AuthorFormat.SURNAME_INITIALS: (CitationStyle.APA, CitationStyle.HARVARD),
    AuthorFormat.SURNAME_GIVEN: (CitationStyle.APA, CitationStyle.HARVARD),
    AuthorFormat.SURNAME_ONLY: (CitationStyle.APA, CitationStyle.HARVARD),
    AuthorFormat.FULL_NAME: (CitationStyle.ACM, CitationStyle.IEEE),
}
_YEAR_FIRST_FORMATS = frozenset(
    {
        AuthorFormat.SURNAME_INITIALS,
        AuthorFormat.SURNAME_GIVEN,
        AuthorFormat.SURNAME_ONLY,
    }
)
# The words before the venue that name the kind of a work, per class.
_KIND_WORDS = {"thesis": "PhD thesis", "report": "Technical Report"}
_IN_CLASSES = frozenset({"conference", "book_chapter"})


@dataclass(frozen=True)
class Donor:
    """The noise profile of one real donor string (a row of ``profiles.jsonl``).

    ``year``, ``volume`` and ``pages`` are ``None`` when the donor's gold
    work had no such value, so the donor says nothing about it.
    """

    entry_id: str
    donor_class: str
    era: str
    discipline: str
    citing_year: int
    title: TitleStatus
    title_typo_rate: float | None
    title_word_edits: int | None
    venue: VenueStatus
    author_format: AuthorFormat
    authors_gold: int
    authors_listed: int
    et_al: bool
    year: bool | None
    volume: bool | None
    pages: bool | None
    latex_residue: int
    formula_placeholders: int
    cut_kinds: tuple[str, ...]
    artefacts: tuple[str, ...]

    @classmethod
    def from_fields(cls, fields: Fields) -> Donor:
        """Build a donor from one line of ``profiles.jsonl``.

        Raises
        ------
        ValueError:
            If a field is missing, has the wrong type or an unknown value.
        """
        return cls(
            entry_id=fields.get_str("entry_id"),
            donor_class=fields.get_str("class"),
            era=fields.get_str("era"),
            discipline=fields.get_str("discipline"),
            citing_year=fields.get_int("citing_year"),
            title=fields.get_enum("title", TitleStatus),
            title_typo_rate=fields.get_opt_float("title_typo_rate"),
            title_word_edits=fields.get_opt_int("title_word_edits"),
            venue=fields.get_enum("venue", VenueStatus),
            author_format=fields.get_enum("author_format", AuthorFormat),
            authors_gold=fields.get_int("authors_gold"),
            authors_listed=fields.get_int("authors_listed"),
            et_al=fields.get_bool("et_al"),
            year=fields.get_opt_bool("year"),
            volume=fields.get_opt_bool("volume"),
            pages=fields.get_opt_bool("pages"),
            latex_residue=fields.get_int("latex_residue"),
            formula_placeholders=fields.get_int("formula_placeholders"),
            cut_kinds=fields.get_str_tuple("cut_kinds"),
            artefacts=fields.get_str_tuple("artefacts"),
        )


@dataclass(frozen=True)
class Target:
    """One target of the synthetic set (a row of ``targets.jsonl``)."""

    entry_id: EntryId
    work_id: OpenAlexId
    target_class: str
    closeness_bin: str
    is_present: bool

    @classmethod
    def from_fields(cls, fields: Fields) -> Target:
        """Build a target from one line of ``targets.jsonl``.

        Raises
        ------
        ValueError:
            If a field is missing or the presence is neither present nor
            absent.
        """
        presence = fields.get_str("presence")
        if presence not in (PRESENT, ABSENT):
            raise ValueError(f"unknown presence {presence!r}")
        return cls(
            entry_id=EntryId(fields.get_str("entry_id")),
            work_id=OpenAlexId(fields.get_str("work_id")),
            target_class=fields.get_str("class"),
            closeness_bin=fields.get_str("bin"),
            is_present=presence == PRESENT,
        )

    def get_presence(self) -> str:
        """Return ``present`` or ``absent``."""
        return PRESENT if self.is_present else ABSENT


@dataclass(frozen=True)
class Applied:
    """What the renderer wrote for one entry, for the audit record.

    It differs from the donor where the target lacks a value (no venue, no
    arXiv id) or where a feature cannot be copied exactly.
    """

    title: TitleStatus
    typos: int
    words_dropped: int
    author_format: AuthorFormat
    authors_listed: int
    authors_total: int
    et_al: bool
    venue: VenueStatus
    year: bool
    volume: bool
    pages: bool
    latex: int
    formula_placeholders: int
    identifiers: tuple[str, ...]
    artefacts: tuple[str, ...]


@dataclass(frozen=True)
class Rendered:
    """One synthetic reference: the string before masking, style and record."""

    entry_id: EntryId
    raw: str
    style: CitationStyle
    applied: Applied


@dataclass
class _Parts:
    """The rendered fields of one reference before they are put in order."""

    authors: str = ""
    title: str = ""
    venue: str = ""
    empty_venue_slot: bool = False
    volume: str = ""
    first_page: str = ""
    page_range: str = ""
    year: str = ""
    kind: str = ""
    in_word: bool = False
    tail: list[str] = field(default_factory=list)
    extra_slot: bool = False


# ------------------------------------------------------------------ donors


def pick_donor(
    entry_id: EntryId, work_year: int | None, donors: Sequence[Donor], seed: int
) -> Donor:
    """Return the donor of an entry among the donors of the target's class.

    Only donors whose citing paper is not older than the target work are
    eligible, so that no string cites a work from its future. A target
    younger than every donor takes the donors of the latest citing year.
    The choice among the eligible donors is a keyed hash of the entry id.

    Parameters
    ----------
    entry_id:
        The synthetic entry; its id keys the choice.
    work_year:
        The publication year of the target work, ``None`` if unknown.
    donors:
        The donors of the target's class, in a fixed order.
    seed:
        The seed of every keyed choice.

    Raises
    ------
    ValueError:
        If ``donors`` is empty.
    """
    if not donors:
        raise ValueError(f"no donor for entry {entry_id}")
    eligible = list(donors)
    if work_year is not None:
        latest = max(donor.citing_year for donor in donors)
        floor = min(work_year, latest)
        eligible = [donor for donor in donors if donor.citing_year >= floor]
    key = get_key(seed, GENERATE_PURPOSE_DONOR, entry_id)
    return eligible[key % len(eligible)]


def choose_style(
    entry_id: EntryId, author_format: AuthorFormat, has_title: bool, seed: int
) -> CitationStyle:
    """Return the citation style of an entry.

    Without a title, surname-first formats take the year-first style and the
    others the old physics style. With a title, each author format has two
    styles that commonly use it, and a keyed hash picks one.
    """
    if not has_title:
        if author_format in _YEAR_FIRST_FORMATS:
            return CitationStyle.TITLELESS_YEAR_FIRST
        return CitationStyle.TITLELESS
    first, second = _TITLED_STYLES[author_format]
    coin = get_unit(seed, GENERATE_PURPOSE_STYLE, entry_id)
    return first if coin < GENERATE_STYLE_FIRST_SHARE else second


# ----------------------------------------------------------------- authors


def _is_non_latin_word(word: str) -> bool:
    """Tell whether a word has letters, and none of them is Latin."""
    letters = [char for char in word if char.isalpha()]
    return bool(letters) and not any(
        unicodedata.name(char, "").startswith("LATIN") for char in letters
    )


def transliterate_word(word: str) -> str:
    """Write the Cyrillic and Greek letters of a word in ASCII.

    The table is ``GENERATE_TRANSLITERATION``. A capital letter gives a
    capital (``Ж`` gives ``Zh``), and gives all capitals when a capital
    follows (``ЖУКОВ`` gives ``ZHUKOV``). Greek accents are dropped and
    ``ου`` gives ``ou``. Every other character, CJK included, stays as it is.
    """
    result: list[str] = []
    for index, char in enumerate(word):
        base = char
        if "\u0370" <= char <= "\u03ff" or "\u1f00" <= char <= "\u1fff":
            base = unicodedata.normalize("NFD", char)[0]
        written = GENERATE_TRANSLITERATION.get(base.lower())
        if base.lower() == "υ" and index and word[index - 1].lower() in "οόὀὁ":
            written = "u"  # the Greek digraph ου
        if written is None:
            result.append(char)
        elif not char.isupper():
            result.append(written)
        elif index + 1 < len(word) and word[index + 1].isupper():
            result.append(written.upper())
        else:
            result.append(written.capitalize())
    return "".join(result)


def drop_non_latin_parts(name: str) -> str:
    """Return a name as a reference string writes it: Latin script only.

    Cyrillic and Greek words are transliterated (``Нефедов`` gives
    ``Nefedov``). A name part in another script (CJK, for which no
    dictionary-free transliteration exists) is dropped when the Latin parts
    that remain hold more than initials, as in ``Wei Zhang 张伟``. A name
    that would shrink to initials is returned as it is.
    """
    words = [transliterate_word(word) for word in name.split()]
    kept = [word for word in words if not _is_non_latin_word(word)]
    if not any(sum(char.isalpha() for char in word) > 1 for word in kept):
        return " ".join(words)
    return " ".join(kept)


def split_name(name: str) -> tuple[str, str]:
    """Split a display name into its given names and its surname.

    The surname is the last word together with the lower-case particles
    before it (``van der``). A name of one word is a surname alone.
    """
    words = name.split()
    if len(words) <= 1:
        return "", name.strip()
    start = len(words) - 1
    while start > 1 and words[start - 1].lower() in GENERATE_SURNAME_PARTICLES:
        start -= 1
    return " ".join(words[:start]), " ".join(words[start:])


def get_initials(given: str) -> str:
    """Return the initials of given names: ``Jean-Pierre Paul`` gives ``J.-P. P.``."""
    initials = []
    for word in given.split():
        if not any("a" <= char.lower() <= "z" for char in word):
            continue  # a word without a Latin letter has no initial in Latin script
        parts = [part for part in word.split("-") if part]
        initials.append("-".join(f"{part[0]}." for part in parts))
    return " ".join(initials)


def format_author(name: str, author_format: AuthorFormat) -> str:
    """Return one author name in the given format.

    A name without given names, or whose given names have no Latin letter
    to take an initial from, is written as its surname in the initial
    formats.
    """
    given, surname = split_name(drop_non_latin_parts(name))
    initials = get_initials(given)
    if not given:
        return surname
    match author_format:
        case AuthorFormat.FULL_NAME:
            return f"{given} {surname}"
        case AuthorFormat.SURNAME_GIVEN:
            return f"{surname}, {given}"
        case AuthorFormat.SURNAME_ONLY:
            return surname
        case _ if not initials:
            return surname
        case AuthorFormat.SURNAME_INITIALS:
            return f"{surname}, {initials}"
        case AuthorFormat.OTHER:
            return f"{initials.replace(' ', '')} {surname}"
        case _:
            return f"{initials} {surname}"


def count_listed_authors(donor: Donor, total: int) -> tuple[int, bool]:
    """Return how many of ``total`` authors are listed and whether "et al." follows.

    The donor's share of listed gold authors is scaled to the target; at
    least one author is listed if the donor listed any. "et al." needs a
    cut list, so with it at least one author is left out.
    """
    if total == 0 or donor.authors_listed == 0:
        return 0, False
    share = donor.authors_listed / donor.authors_gold if donor.authors_gold else 1.0
    listed = min(total, max(1, int(share * total + 0.5)))
    if donor.et_al and total > 1:
        listed = min(listed, total - 1)
    return listed, donor.et_al and listed < total


def join_authors(names: Sequence[str], et_al: bool, style: CitationStyle) -> str:
    """Join author names with the conjunction of the style."""
    if not names:
        return ""
    if et_al:
        separator = ", " if style in (CitationStyle.APA, CitationStyle.HARVARD) else " "
        return ", ".join(names) + separator + "et al."
    if len(names) == 1:
        return names[0]
    if style is CitationStyle.TITLELESS_YEAR_FIRST or style is CitationStyle.HARVARD:
        return ", ".join(names)
    conjunction = "&" if style is CitationStyle.APA else "and"
    comma = "," if len(names) > 2 else ""  # noqa: PLR2004 (serial comma from 3 names)
    return f"{', '.join(names[:-1])}{comma} {conjunction} {names[-1]}"


# ------------------------------------------------------------------- title


def change_case(title: str) -> str:
    """Return the title in the other case convention.

    A title in title case (most long words capitalised) becomes sentence
    case, as a BibTeX style without braces prints it; a title in sentence
    case gets its long words capitalised.
    """
    long_words = [
        word for word in title.split() if len(word) > GENERATE_LONG_WORD_LETTERS
    ]
    capitalised = sum(1 for word in long_words if word[:1].isupper())
    if long_words and capitalised * 2 >= len(long_words):
        return title[:1] + title[1:].lower()
    return " ".join(
        word[:1].upper() + word[1:]
        if len(word) > GENERATE_LONG_WORD_LETTERS
        else word
        for word in title.split()
    )


def shorten_title(title: str, entry_id: EntryId, seed: int) -> str:
    """Return a leading part of the title words (a truncated title)."""
    words = title.split()
    if len(words) < GENERATE_MIN_TRUNCATE_WORDS:
        return title
    low, high = GENERATE_TRUNCATE_KEEP
    share = low + (high - low) * get_unit(seed, GENERATE_PURPOSE_TITLE, entry_id)
    keep = min(len(words) - 1, max(1, int(len(words) * share)))
    return " ".join(words[:keep])


def drop_subtitle(title: str, entry_id: EntryId, seed: int) -> str:
    """Return the title before its first subtitle separator, else a truncation."""
    cuts = [title.find(sep) for sep in PROFILE_SUBTITLE_SEPARATORS if sep in title]
    cuts = [cut for cut in cuts if cut > 0]
    if cuts:
        return title[: min(cuts)].rstrip()
    return shorten_title(title, entry_id, seed)


def drop_words(
    title: str, count: int, entry_id: EntryId, seed: int
) -> tuple[str, int]:
    """Drop up to ``count`` title words other than the first, chosen by key.

    At most a third of the words go. Returns the title and the number of
    dropped words.
    """
    words = title.split()
    count = min(count, max(1, len(words) // GENERATE_DROP_DIVISOR), len(words) - 1)
    if count <= 0:
        return title, 0
    ranked = sorted(
        range(1, len(words)),
        key=lambda i: get_key(seed, GENERATE_PURPOSE_TITLE, f"{entry_id}/{i}"),
    )
    gone = set(ranked[:count])
    return " ".join(w for i, w in enumerate(words) if i not in gone), count


def add_typos(
    text: str, rate: float, entry_id: EntryId, seed: int
) -> tuple[str, int]:
    """Write about ``rate`` times the letters of ``text`` typos into its words.

    A typo swaps two inner letters, drops one or doubles one, inside a word
    of letters only that is long enough to show it. Returns the text and
    the number of typos written.
    """
    letters = sum(1 for char in text if char.isalpha())
    wanted = max(1, int(rate * letters + 0.5)) if rate > 0 else 0
    words = text.split(" ")
    written = 0
    for number in range(wanted):
        candidates = [
            i
            for i, word in enumerate(words)
            if word.isalpha() and len(word) > PROFILE_TYPO_MIN_LETTERS
        ]
        if not candidates:
            break
        key = get_key(seed, GENERATE_PURPOSE_TYPO, f"{entry_id}/{number}")
        index = candidates[key % len(candidates)]
        word = words[index]
        at = 1 + (key >> 8) % (len(word) - 2)
        operation = (key >> 16) % GENERATE_TYPO_OPERATIONS
        if operation == 0:
            word = word[:at] + word[at + 1] + word[at] + word[at + 2 :]
        elif operation == 1:
            word = word[:at] + word[at + 1 :]
        else:
            word = word[:at] + word[at] + word[at:]
        words[index] = word
        written += 1
    return " ".join(words), written


def render_title(
    title: str, donor: Donor, entry_id: EntryId, seed: int
) -> tuple[str, int, int]:
    """Return the title as the donor showed its own, with typos and dropped words.

    Returns the title text, the number of typos and of dropped words. A
    formula title is written verbatim; its placeholder comes from
    ``formula_placeholders``.
    """
    dropped = 0
    match donor.title:
        case TitleStatus.CASE_CHANGED:
            title = change_case(title)
        case TitleStatus.SUBTITLE_DROPPED:
            title = drop_subtitle(title, entry_id, seed)
        case TitleStatus.TRUNCATED:
            title = shorten_title(title, entry_id, seed)
        case TitleStatus.WORD_EDITS:
            title, dropped = drop_words(
                title, donor.title_word_edits or 1, entry_id, seed
            )
        case _:
            pass  # verbatim and formula keep the title as it is
    typos = 0
    if donor.title_typo_rate:
        title, typos = add_typos(title, donor.title_typo_rate, entry_id, seed)
    return title, typos, dropped


def add_formula_placeholders(
    title: str, count: int, entry_id: EntryId, seed: int
) -> tuple[str, int]:
    """Replace up to ``count`` title words (never the first) by formula placeholders.

    The placeholder has the form unarXive uses, ``{{formula:<uuid>}}``, with
    a uuid from the keyed hash.
    """
    words = title.split()
    written = 0
    for number in range(min(count, len(words) - 1)):
        item = f"{entry_id}/{number}"
        index = 1 + get_key(seed, GENERATE_PURPOSE_FORMULA, item) % (len(words) - 1)
        if words[index].startswith("{{formula:"):
            continue
        high = get_key(seed, GENERATE_PURPOSE_FORMULA, f"{item}/high")
        low = get_key(seed, GENERATE_PURPOSE_FORMULA, f"{item}/low")
        words[index] = f"{{{{formula:{uuid.UUID(int=(high << 64) | low)}}}}}"
        written += 1
    return " ".join(words), written


# ------------------------------------------------------------------- venue


def abbreviate_venue(venue: str) -> str:
    """Abbreviate a venue name in the manner of ISO 4.

    Known words take their abbreviation, articles and prepositions go, other
    words of more than ``SYNTH_VENUE_CUT_AFTER_LETTERS`` letters keep their
    first ``SYNTH_VENUE_KEPT_LETTERS`` and a full stop. A name of fewer than
    ``SYNTH_VENUE_MIN_WORDS`` words is returned unchanged.
    """
    words = venue.split()
    if len(words) < SYNTH_VENUE_MIN_WORDS:
        return venue
    short = []
    for word in words:
        lower = word.lower()
        if lower in SYNTH_VENUE_DROPPED_WORDS:
            continue
        if lower in SYNTH_VENUE_ABBREVIATIONS:
            short.append(SYNTH_VENUE_ABBREVIATIONS[lower])
        elif word.isalpha() and len(word) > SYNTH_VENUE_CUT_AFTER_LETTERS:
            kept = word[:SYNTH_VENUE_KEPT_LETTERS]
            short.append(kept[0].upper() + kept[1:].lower() + ".")
        else:
            short.append(word)
    return " ".join(short)


def render_venue(venue: str | None, status: VenueStatus) -> tuple[str, VenueStatus]:
    """Return the venue text and the status that was applied.

    A donor whose own gold work had no venue (``no_gold``) drops the venue;
    a target without a venue is ``no_gold`` whatever the donor did. A name
    that lists alternatives with a slash (``Doklady/Physics``) is cut to its
    first alternative.
    """
    if not venue:
        return "", VenueStatus.NO_GOLD
    venue = venue.split(SYNTH_VENUE_ALTERNATIVE_SEPARATOR)[0].strip()
    match status:
        case VenueStatus.FULL:
            return venue, status
        case VenueStatus.ABBREVIATED:
            return abbreviate_venue(venue), status
        case VenueStatus.MACRO_LOST:
            return "", status
        case _:
            return "", VenueStatus.DROPPED


# ------------------------------------------------------------- identifiers


def get_arxiv_id(work: Work) -> str | None:
    """Return the arXiv id of a work, also when only its arXiv DOI has it."""
    if work.arxiv_id:
        return normalise_arxiv_id(work.arxiv_id)
    if work.doi and normalise_doi(work.doi).startswith(GENERATE_ARXIV_DOI_PREFIX):
        return normalise_doi(work.doi)[len(GENERATE_ARXIV_DOI_PREFIX) :]
    return None


def get_identifier_text(kind: str, work: Work) -> str | None:
    """Return the identifier surface that a masking rule of ``kind`` removes.

    The target's own DOI or arXiv id is used. ``None`` when the target has
    no identifier of that kind or the kind names no identifier the target
    can have (MR and Zbl numbers, stray prefixes).
    """
    doi = normalise_doi(work.doi) if work.doi else None
    arxiv = get_arxiv_id(work)
    if kind == "doi" and doi:
        return f"doi:{doi}"
    if kind in ("doi_host", "other_url"):
        if doi:
            return f"https://doi.org/{doi}"
        if arxiv:
            return f"https://arxiv.org/abs/{arxiv}"
    if arxiv:
        match kind:
            case "arxiv_url":
                return f"https://arxiv.org/abs/{arxiv}"
            case "arxiv_prefix":
                return f"arXiv:{arxiv}"
            case "new_id" | "old_id":
                return arxiv
            case "corr_abs":
                return f"CoRR abs/{arxiv}"
            case "category_tag" if "/" in arxiv:
                return f"[{arxiv.split('/')[0]}]"
            case _:
                return None
    return None


def build_tail(donor: Donor, work: Work) -> tuple[list[str], tuple[str, ...]]:
    """Return the trailing pieces (artefact words and identifiers) of an entry.

    The artefact words come first in reading order (``arXiv preprint``,
    ``DOI``, ``URL``, ``Available at``), each before the identifier it
    usually introduces. Returns the pieces and the identifier kinds written.
    """
    artefacts = set(donor.artefacts)
    kinds: list[str] = []
    texts: dict[str, str] = {}
    for kind in dict.fromkeys(donor.cut_kinds):
        text = get_identifier_text(kind, work)
        if text is not None and text not in texts.values():
            kinds.append(kind)
            texts[kind] = text
    pieces: list[str] = []
    lead = [
        w
        for a, w in (("arxiv_word", "arXiv"), ("preprint_word", "preprint"))
        if a in artefacts
    ]
    arxiv_texts = [texts[k] for k in kinds if k not in ("doi", "doi_host", "other_url")]
    if lead or arxiv_texts:
        pieces.append(" ".join([*lead, *arxiv_texts]))
    if "doi" in texts:
        pieces.append(
            " ".join([*(["DOI"] if "doi_word" in artefacts else []), texts["doi"]])
        )
    elif "doi_word" in artefacts:
        pieces.append("DOI")
    url_lead = [
        w
        for a, w in (("available_at", "Available at"), ("url_word", "URL"))
        if a in artefacts
    ]
    urls = [texts[k] for k in kinds if k in ("doi_host", "other_url")]
    if url_lead or urls:
        pieces.append(" ".join([*url_lead, *urls]))
    return pieces, tuple(kinds)


# ------------------------------------------------------------------ layout


def latexify(parts: _Parts, count: int, entry_id: EntryId, seed: int) -> int:
    """Write up to ``count`` pieces of LaTeX into the parts; return how many.

    Accented letters of the author list become LaTeX accents first; then a
    keyed title word, or else the venue, is set in ``\\textit``.
    """
    written = 0
    for char, command in GENERATE_LATEX_ACCENTS.items():
        if written >= count:
            return written
        if char in parts.authors:
            parts.authors = parts.authors.replace(char, command, 1)
            written += 1
    if written < count and parts.title:
        words = parts.title.split()
        index = get_key(seed, GENERATE_PURPOSE_LATEX, entry_id) % len(words)
        words[index] = f"\\textit{{{words[index]}}}"
        parts.title = " ".join(words)
        written += 1
    elif written < count and parts.venue:
        parts.venue = f"{{\\it {parts.venue}}}"
        written += 1
    return written


def _join(pieces: Sequence[str], separator: str = ", ") -> str:
    """Join the non-empty pieces."""
    return separator.join(piece for piece in pieces if piece)


# Stands for the venue that a lost macro left empty, until the layout is done.
_EMPTY_SLOT = "\x00"

# The styles whose venue block starts with "In" for a conference or a chapter.
_STYLES_WITH_IN = (CitationStyle.APA, CitationStyle.ACM, CitationStyle.IEEE)


def _venue_block(parts: _Parts, with_in: bool) -> str:
    """Return the kind word and the venue, or the mark of an emptied venue."""
    if parts.empty_venue_slot:
        return _join([parts.kind, _EMPTY_SLOT])
    venue = parts.venue
    if with_in and parts.in_word and venue:
        venue = f"In {venue}"
    return _join([parts.kind, venue])


def _layout_authors_first(parts: _Parts, venue: str) -> str:
    """Lay out the styles that end the reference with the year in brackets."""
    source = _join([_join([venue, parts.volume], " "), parts.first_page])
    body = _join([parts.authors, parts.title, source])
    return f"{body} ({parts.year})" if parts.year else body


def _layout_year_first(parts: _Parts, venue: str) -> str:
    """Lay out the styles that put the year right after the authors."""
    return _join(
        [parts.authors, parts.year, parts.title, venue, parts.volume, parts.first_page]
    )


def _layout_ieee(parts: _Parts, venue: str) -> str:
    """Lay out the IEEE style: the title in quotes, volume and pages labelled."""
    head = parts.authors
    if parts.title:
        head = f'{head}, "{parts.title},"' if head else f'"{parts.title},"'
    rest = _join(
        [
            venue,
            f"vol. {parts.volume}" if parts.volume else "",
            f"pp. {parts.page_range}" if parts.page_range else "",
            parts.year,
        ]
    )
    if parts.title and not rest:
        head = head[:-2] + '"'  # nothing follows the title
    separator = " " if parts.title else ", "
    return _join([head, rest], separator)


def _layout_apa(parts: _Parts, venue: str) -> str:
    """Lay out the APA style: the year in brackets after the authors."""
    head = f"{parts.authors} ({parts.year})" if parts.year else parts.authors
    source = _join([venue, parts.volume, parts.page_range])
    return _join([head, parts.title, source], ". ")


def _layout_default(parts: _Parts, venue: str) -> str:
    """Lay out the plain style: authors and title, then the source."""
    pages = (
        f"{parts.volume}:{parts.page_range}"
        if parts.volume and parts.page_range
        else parts.volume or parts.page_range
    )
    return _join(
        [
            _join([parts.authors, parts.title], ". "),
            _join([venue, pages, parts.year]),
        ],
        ". ",
    )


def _finish_body(body: str, parts: _Parts) -> str:
    """Resolve the empty slots, add the tail and close the reference."""
    body = body.replace(_EMPTY_SLOT + " ", ", ").replace(_EMPTY_SLOT, "")
    if parts.extra_slot and not parts.empty_venue_slot and ", " in body:
        # A field that a macro left empty, before the last field of the body.
        head, last = body.rsplit(", ", 1)
        body = f"{head}, , {last}"
    if parts.tail:
        body = body.rstrip(".") + ", " + ", ".join(parts.tail)
    return body.rstrip(" ,") + "."


def layout(parts: _Parts, style: CitationStyle) -> str:
    """Put the rendered fields in the order and punctuation of the style.

    An emptied venue leaves its separator, as in ``1999, , 513, 805``.
    """
    venue = _venue_block(parts, style in _STYLES_WITH_IN)
    match style:
        case CitationStyle.TITLELESS | CitationStyle.APS:
            body = _layout_authors_first(parts, venue)
        case CitationStyle.TITLELESS_YEAR_FIRST | CitationStyle.HARVARD:
            body = _layout_year_first(parts, venue)
        case CitationStyle.IEEE:
            body = _layout_ieee(parts, venue)
        case CitationStyle.APA:
            body = _layout_apa(parts, venue)
        case _:
            body = _layout_default(parts, venue)
    return _finish_body(body, parts)


# ------------------------------------------------------------------ render


def _render_title_field(
    work: Work, donor: Donor, entry_id: EntryId, seed: int
) -> tuple[str, TitleStatus, int, int, int]:
    """Render the title of a work the way the donor wrote its own.

    Returns
    -------
    tuple:
        The title text, its status, and the counts of typos, dropped words
        and formula placeholders written into it.
    """
    if not work.title or donor.title is TitleStatus.MISSING:
        return "", TitleStatus.MISSING, 0, 0, 0
    title, typos, dropped = render_title(work.title.rstrip(" ."), donor, entry_id, seed)
    formulas = 0
    if donor.formula_placeholders:
        # The donor's placeholders stood for formulas of its own title; the
        # target title has none, so one placeholder stands for them.
        title, formulas = add_formula_placeholders(
            title, GENERATE_DONOR_FORMULAS, entry_id, seed
        )
    return title, donor.title, typos, dropped, formulas


def _get_page_range(work: Work) -> str:
    """Return the page range of a work, or its first page if it has no end."""
    if work.first_page and work.last_page and work.last_page != work.first_page:
        return f"{work.first_page}–{work.last_page}"
    return work.first_page or ""


def render_entry(
    entry_id: EntryId, work: Work, target_class: str, donor: Donor, seed: int
) -> Rendered:
    """Render one target work as a masked reference string with donor noise.

    Parameters
    ----------
    entry_id:
        The synthetic entry; it keys every choice.
    work:
        The target work from the local index.
    target_class:
        The type class of the target (``journal``, ``thesis`` and so on);
        it adds a kind word (thesis, report) or "In" (conference, chapter).
    donor:
        The donor profile to copy.
    seed:
        The seed of every keyed choice.

    Returns
    -------
    rendered: Rendered
        The raw string before masking, its style and the applied features.
    """
    parts = _Parts()
    parts.title, title_status, typos, dropped, formulas = _render_title_field(
        work, donor, entry_id, seed
    )
    names = work.authors or ()
    listed, et_al = count_listed_authors(donor, len(names))
    author_format = donor.author_format if listed else AuthorFormat.NONE
    style = choose_style(entry_id, author_format, bool(parts.title), seed)
    parts.authors = join_authors(
        [format_author(name, author_format) for name in names[:listed]], et_al, style
    )
    parts.venue, venue_status = render_venue(work.venue, donor.venue)
    parts.empty_venue_slot = venue_status is VenueStatus.MACRO_LOST
    parts.kind = _KIND_WORDS.get(target_class, "")
    parts.in_word = target_class in _IN_CLASSES
    show_year = donor.year is not False and work.year is not None
    show_volume = donor.volume is not False and bool(work.volume)
    show_pages = donor.pages is not False and bool(work.first_page)
    parts.year = str(work.year) if show_year else ""
    parts.volume = (work.volume or "") if show_volume else ""
    if show_pages:
        parts.first_page = work.first_page or ""
        parts.page_range = _get_page_range(work)
    latex = latexify(
        parts, min(donor.latex_residue, GENERATE_MAX_LATEX), entry_id, seed
    )
    parts.tail, kinds = build_tail(donor, work)
    parts.extra_slot = "empty_slot" in donor.artefacts
    raw = layout(parts, style)
    if "trailing_colon" in donor.artefacts:
        raw = raw.rstrip(".") + ":"
    applied = Applied(
        title=title_status,
        typos=typos,
        words_dropped=dropped,
        author_format=author_format,
        authors_listed=listed,
        authors_total=len(names),
        et_al=et_al,
        venue=venue_status,
        year=show_year,
        volume=show_volume,
        pages=show_pages,
        latex=latex,
        formula_placeholders=formulas,
        identifiers=kinds,
        artefacts=tuple(a for a in donor.artefacts if a in _WRITTEN_ARTEFACTS),
    )
    return Rendered(entry_id, raw, style, applied)


# The artefacts that ``build_tail`` and ``render_entry`` can write; the
# others (``archive_prefix``) are left out.
_WRITTEN_ARTEFACTS = frozenset(
    {
        "arxiv_word",
        "preprint_word",
        "url_word",
        "doi_word",
        "available_at",
        "empty_slot",
        "trailing_colon",
    }
)


# ------------------------------------------------------------------ papers


def get_paper_years(
    citing_years: Mapping[EntryId, int],
) -> dict[str, int]:
    """Return the year of every synthetic paper: the latest citing year of its donors.

    A paper is the part of the entry id before ``#``. The year places the
    paper in its year directory of the input; no stage reads it otherwise.
    """
    years: dict[str, int] = {}
    for entry_id, year in citing_years.items():
        paper_id, _ = split_entry_id(entry_id)
        years[paper_id] = max(year, years.get(paper_id, year))
    return years


def get_entry_order(entry_id: EntryId) -> tuple[str, int]:
    """Return the sort key of an entry: paper id, then the number of ``bK``."""
    paper_id, key = split_entry_id(entry_id)
    return paper_id, int(key.lstrip("b"))


# ------------------------------------------------------------------- twins


@dataclass(frozen=True)
class TwinSource:
    """A silver dev reference whose gold work gets a synthetic twin."""

    entry_id: str
    work_id: OpenAlexId
    source_class: str


@dataclass(frozen=True)
class TwinTarget(Target):
    """A target that is the twin of a silver dev reference."""

    source: str = ""


def get_quotas(counts: Mapping[str, int], total: int) -> dict[str, int]:
    """Split ``total`` over the classes in the shares of ``counts``.

    The largest remainders get the rest; a tie goes to the class name that
    sorts first.

    Raises
    ------
    ValueError:
        If ``counts`` holds no positive count.
    """
    whole = sum(counts.values())
    if whole <= 0:
        raise ValueError("no class to split over")
    exact = {name: total * count / whole for name, count in counts.items()}
    quotas = {name: int(value) for name, value in exact.items()}
    rest = total - sum(quotas.values())
    by_remainder = sorted(exact, key=lambda name: (quotas[name] - exact[name], name))
    for name in by_remainder[:rest]:
        quotas[name] += 1
    return quotas


def select_twins(
    candidates: Sequence[TwinSource], quotas: Mapping[str, int], seed: int
) -> list[TwinTarget]:
    """Draw the twin sources per class and give each a synthetic entry id.

    Each class draws its quota in the order of a keyed hash of the silver
    entry id. The drawn sources are then put in the order of a second keyed
    hash and numbered ``twin-NNNN#bK``, ten entries per paper. The returned
    targets are present, carry the bin ``unbinned`` and name their silver
    entry in ``source``.

    Raises
    ------
    ValueError:
        If a class has fewer candidates than its quota, or a silver entry
        id repeats.
    """
    if len({c.entry_id for c in candidates}) != len(candidates):
        raise ValueError("a silver entry id repeats among the twin candidates")
    drawn: list[TwinSource] = []
    for name, quota in sorted(quotas.items()):
        pool = sorted(
            (c for c in candidates if c.source_class == name),
            key=lambda c: (
                get_key(seed, GENERATE_PURPOSE_TWIN_SAMPLE, c.entry_id),
                c.entry_id,
            ),
        )
        if len(pool) < quota:
            raise ValueError(
                f"class {name} has {len(pool)} twin candidates, {quota} wanted"
            )
        drawn.extend(pool[:quota])
    drawn.sort(
        key=lambda c: (
            get_key(seed, GENERATE_PURPOSE_TWIN_ENTRY, c.entry_id),
            c.entry_id,
        )
    )
    return [
        TwinTarget(
            entry_id=EntryId(
                f"{GENERATE_TWIN_PREFIX}-{number // GENERATE_ENTRIES_PER_PAPER:04d}"
                f"#b{number % GENERATE_ENTRIES_PER_PAPER}"
            ),
            work_id=source.work_id,
            target_class=source.source_class,
            closeness_bin=GENERATE_TWIN_BIN,
            is_present=True,
            source=source.entry_id,
        )
        for number, source in enumerate(drawn)
    ]
