"""Fit the noise profile of every real donor string of the silver dev split.

Synthetic references are rendered from OpenAlex metadata and must look like
the reference strings of unarXive. Each synthetic reference copies the noise
profile of one real donor string of the same class, era and discipline, so
that the features of one string keep their correlations. This tool measures
those profiles. It runs by hand and makes no request.

The donors are the masked silver dev entries, that is the strings exactly as
the pipeline sees them, of the forms ``titled`` and ``titleless_journal``.
Each donor string is aligned with the metadata of its gold work, which comes
from the resolved works of the identifiers. Only the dev split is read: the
tool refuses an entry whose silver record names another split.

Every feature is measured on words. A word is a run of letters and digits in
the string, compared in the folded form of ``fold_text``.

- Title. The gold title words are matched against the string words with
  ``difflib``; matched runs that lie at most a few words apart form the title
  span, and the span with the most matched words wins. The title is missing
  if the span covers less than half of the gold words. Otherwise it is
  verbatim (same words, same case), case changed (same folded words),
  subtitle dropped (a leading part of the gold words that ends where the gold
  title starts a subtitle), truncated (another leading part), formula (the
  span holds LaTeX) or word edits (anything else, with the number of edited
  words). The typo rate is the number of character edits in word pairs that
  differ by a small edit distance, over the characters of the gold title.
- Authors. The surname of each gold author is searched in order before the
  title span. The format is read at the first surname found: initials after
  it, initials before it, a full given name before it, or a full given name
  after a comma. "et al." or "and others" anywhere sets the et al. flag.
- Venue. Full if all content words of the gold venue stand in a row, and
  abbreviated if at least two string words in a row are prefixes of the
  leading gold venue words, or one capitalised word is built from prefixes of
  them (ApJ, MNRAS). Otherwise lost to a macro if the volume is present and
  directly follows the year or an empty slot, and dropped if not.
- Year, volume and first page are present if their lookup form is a word of
  the string. A missing gold value gives no measurement (``None``).
- LaTeX residue is the number of LaTeX commands, braces after ``^`` or ``_``
  and dollar signs.
- Masking. The cuts of the masking rule are counted on the original string of
  the sample, and their rule names are recorded. The artefacts are the words
  and empty slots that the cuts left in the masked string.

Usage (from the repository root)::

    uv run --frozen python tools/dataset/FitStringProfiles.py \\
        --silver runs/2026-11-04-silver-hpc/silver \\
        --resolved runs/2026-11-04-silver-hpc/resolve_ids/dev \\
        --sample runs/2026-11-04-silver-hpc/sample/unarxive_sample.jsonl.gz \\
        --out runs/2026-11-08-synthetic/profiles
"""

from __future__ import annotations

import argparse
import difflib
import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from citematch.core.constants import (
    PROFILE_ARTEFACT_PATTERNS,
    PROFILE_DONOR_FORMS,
    PROFILE_ET_AL_PATTERN,
    PROFILE_FORMULA_PATTERN,
    PROFILE_LATEX_PATTERN,
    PROFILE_MIN_CELL_DONORS,
    PROFILE_SPLIT,
    PROFILE_SUBTITLE_SEPARATORS,
    PROFILE_TITLE_MAX_GAP,
    PROFILE_TITLE_MIN_SHARE,
    PROFILE_TYPO_MIN_LETTERS,
    SILVER_RESIDUE_PATTERNS,
    SYNTH_VENUE_DROPPED_WORDS,
)
from citematch.core.contracts import ConfigError, Work
from citematch.core.text import fold_text, normalise_biblio_token
from citematch.evaluation.masking import (
    MASK_RULES,
    find_mask_spans,
    mask_identifiers_at_cuts,
)
from citematch.evaluation.synthetic import AuthorFormat, TitleStatus, VenueStatus
from citematch.storage.fingerprint import get_code_state, get_sha256
from citematch.storage.jsonl import open_atomic_text, read_resolved

ROOT = Path(__file__).resolve().parents[2]

# A word of a string: a run of letters and digits.
_WORD = re.compile(r"[^\W_]+")
# The capital letters of Latin script with the accented ones of Latin-1, and
# the whole of Latin Extended-A (whose capitals and small letters alternate).
_UPPER = "A-Z\u00c0-\u00de\u0100-\u017f"
# Initials such as "J.", "J.-P." or "JP" right after a surname and a comma,
# followed by a separator, "and", "et al.", a number, a capitalised word (the
# title) or the end of the string.
_INITIALS_AFTER = re.compile(
    rf"^\s*,?\s*(?:[{_UPPER}][a-z]?\.?\s*-?\s*){{1,4}}"
    rf"(?=[,;:&(]|and\b|et\b|\d|[{_UPPER}][a-z]|$)"
)
# Initials such as "J. C." or "A.-M." right before a surname.
_INITIALS_BEFORE = re.compile(rf"(?:[{_UPPER}][a-z]?\.\s*-?\s*)+$")
# The part of a surname before its last word: a hyphenated part or a particle.
_SURNAME_HEAD = re.compile(
    r"(?:[^\W\d_]+[-\u2010']"
    r"|\b(?:van|von|der|den|de|dos|da|del|di|du|la|le|ten|ter)\s+)$",
    re.IGNORECASE,
)
# A full given name, optionally with a middle initial, right before a surname.
_GIVEN_BEFORE = re.compile(rf"[{_UPPER}][a-z\u00df-\u024f]+(?:\s+[{_UPPER}]\.?)?\s+$")
# Initials without full stops, such as "K " or "JP ", right before a surname.
_BARE_INITIALS_BEFORE = re.compile(rf"(?:^|[\s,;&])(?:[{_UPPER}]{{1,2}}\s+)+$")
# The rest of a hyphenated surname after the word that was found.
_SURNAME_TAIL = re.compile(r"^(?:[-\u2010][^\W\d_]+)+")
# A surname followed directly by "et al.", a comma, "and" or a year.
_SURNAME_ALONE = re.compile(r"^\s*(?:et\.?\s*al\b|,|and\b|\(?\d{4})")
# A full given name after a surname and a comma.
_GIVEN_AFTER = re.compile(rf"^\s*,\s*[{_UPPER}][a-z\u00df-\u024f]+")
# A year word, possibly with a letter suffix as in "2011b".
_YEAR_WORD = re.compile(r"(?:1[89]|20)\d\d[a-z]?")
# An empty slot right before a word: two separators with nothing between.
_EMPTY_SLOT_BEFORE = re.compile(r"[,;:]\s*,\s*$")


class FallbackLevel(StrEnum):
    """The grouping from which the rates of a cell are taken."""

    CLASS_ERA_DISCIPLINE = "class_era_discipline"
    CLASS_ERA = "class_era"
    CLASS = "class"


@dataclass(frozen=True)
class Token:
    """A word of a string with its folded form and its character span."""

    text: str
    folded: str
    start: int
    end: int


@dataclass(frozen=True)
class TitleMatch:
    """The measured title of a donor string.

    ``start`` and ``end`` are the indices of the first and one past the last
    string word of the title span; both are ``None`` if the title is missing,
    and so are the typo rate and the word edits.
    """

    status: TitleStatus
    start: int | None
    end: int | None
    typo_rate: float | None
    word_edits: int | None


@dataclass(frozen=True)
class AuthorMatch:
    """The measured author list of a donor string."""

    format: AuthorFormat
    gold: int
    listed: int
    et_al: bool


@dataclass(frozen=True)
class MaskMatch:
    """What the masking cut from the original string and what it left."""

    cuts: int | None
    kinds: tuple[str, ...]
    artefacts: tuple[str, ...]


@dataclass(frozen=True)
class DonorProfile:
    """The noise profile of one donor string; it holds no text of the string.

    ``year``, ``volume`` and ``pages`` are ``None`` when the gold work has no
    such value. ``cuts`` is ``None`` when the original string is not in the
    sample.
    """

    entry_id: str
    work_id: str
    entry_class: str
    form: str
    era: str
    discipline: str
    citing_year: int
    length: int
    title: str
    title_typo_rate: float | None
    title_word_edits: int | None
    venue: str
    author_format: str
    authors_gold: int
    authors_listed: int
    et_al: bool
    year: bool | None
    volume: bool | None
    pages: bool | None
    latex_residue: int
    formula_placeholders: int
    cuts: int | None
    cut_kinds: tuple[str, ...]
    artefacts: tuple[str, ...]


# ------------------------------------------------------------------ words


def get_tokens(text: str) -> list[Token]:
    """Return the words of ``text`` with their folded forms and spans.

    A word whose folded form is empty (a sign without a Latin spelling) is
    left out.
    """
    tokens = []
    for match in _WORD.finditer(text):
        folded = "".join(_WORD.findall(fold_text(match.group())))
        if folded:
            tokens.append(Token(match.group(), folded, match.start(), match.end()))
    return tokens


def get_edit_distance(left: str, right: str) -> int:
    """Return the Levenshtein distance of two strings."""
    previous = list(range(len(right) + 1))
    for i, char in enumerate(left, 1):
        current = [i]
        for j, other in enumerate(right, 1):
            cost = 0 if char == other else 1
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            )
        previous = current
    return previous[-1]


def is_typo(gold: str, seen: str) -> bool:
    """Return whether ``seen`` is ``gold`` with a few wrong characters."""
    longer = max(len(gold), len(seen))
    if min(len(gold), len(seen)) < PROFILE_TYPO_MIN_LETTERS:
        return False
    return 0 < get_edit_distance(gold, seen) <= longer // 3


# ------------------------------------------------------------------ title


def _find_title_span(gold: list[str], seen: list[str]) -> tuple[int, int, int] | None:
    """Return the best title span as first word, end word and matched words.

    Matched runs whose string positions lie at most a few words apart are
    joined into one span; the span with the most matched words wins, the
    earliest on a tie. The span then grows over the string words right
    before and after it that are typos of the gold words next to the matched
    ones, so that a typo in the first or last title word stays in the span.
    """
    matcher = difflib.SequenceMatcher(None, gold, seen, autojunk=False)
    blocks = [b for b in matcher.get_matching_blocks() if b.size]
    best: tuple[int, int, int] | None = None
    group: list[difflib.Match] = []
    for block in [*blocks, None]:
        if block is not None and (
            not group
            or block.b - (group[-1].b + group[-1].size) <= PROFILE_TITLE_MAX_GAP
        ):
            group.append(block)
            continue
        if group:
            matched = sum(b.size for b in group)
            if best is None or matched > best[2]:
                best = _grow_span(gold, seen, group, matched)
        group = [block] if block is not None else []
    return best


def _grow_span(
    gold: list[str], seen: list[str], group: list[difflib.Match], matched: int
) -> tuple[int, int, int]:
    """Return the span of a group of matched runs, grown over typo words."""
    start, gold_start = group[0].b, group[0].a
    end, gold_end = group[-1].b + group[-1].size, group[-1].a + group[-1].size
    while (
        start > 0 and gold_start > 0 and is_typo(gold[gold_start - 1], seen[start - 1])
    ):
        start -= 1
        gold_start -= 1
    while (
        end < len(seen) and gold_end < len(gold) and is_typo(gold[gold_end], seen[end])
    ):
        end += 1
        gold_end += 1
    return start, end, matched


def _get_subtitle_cuts(title: str, tokens: list[Token]) -> set[int]:
    """Return the word counts after which the gold title starts a subtitle."""
    cuts = set()
    for index, token in enumerate(tokens[:-1], 1):
        gap = title[token.end : tokens[index].start]
        if any(
            sep.strip() and sep.strip() in gap for sep in PROFILE_SUBTITLE_SEPARATORS
        ):
            cuts.add(index)
    return cuts


def _count_typos(gold: list[str], seen: list[str]) -> tuple[int, int]:
    """Return the typo characters and the edited words between two word lists.

    Replaced words are paired in order; a pair that is a typo adds its edit
    distance to the typo characters. Every replaced, inserted or deleted word
    counts as one edited word (the longer side of a replacement).
    """
    typos = 0
    edits = 0
    matcher = difflib.SequenceMatcher(None, gold, seen, autojunk=False)
    for tag, g0, g1, s0, s1 in matcher.get_opcodes():
        if tag == "equal":
            continue
        edits += max(g1 - g0, s1 - s0)
        if tag == "replace":
            for left, right in zip(gold[g0:g1], seen[s0:s1], strict=False):
                if is_typo(left, right):
                    typos += get_edit_distance(left, right)
    return typos, edits


def measure_title(raw: str, tokens: list[Token], title: str | None) -> TitleMatch:
    """Return how the gold title appears in the donor string.

    Parameters
    ----------
    raw:
        The masked donor string.
    tokens:
        The words of ``raw``.
    title:
        The gold title, or ``None`` if the gold work has none; then the title
        is missing.

    Returns
    -------
    TitleMatch:
        The status, the word span and, for a found title, the typo rate and
        the number of edited words.
    """
    missing = TitleMatch(TitleStatus.MISSING, None, None, None, None)
    gold_tokens = get_tokens(title or "")
    gold = [t.folded for t in gold_tokens]
    seen = [t.folded for t in tokens]
    span = _find_title_span(gold, seen) if gold else None
    if span is None:
        return missing
    start, end, matched = span
    if matched < PROFILE_TITLE_MIN_SHARE * len(gold) or (len(gold) > 1 and matched < 2):
        return missing
    window = seen[start:end]
    typos, edits = _count_typos(gold, window)
    typo_rate = typos / max(1, sum(len(word) for word in gold))
    text = raw[tokens[start].start : tokens[end - 1].end]
    status: TitleStatus
    if [t.text for t in tokens[start:end]] == [t.text for t in gold_tokens]:
        status = TitleStatus.VERBATIM
    elif window == gold:
        status = TitleStatus.CASE_CHANGED
    elif len(window) < len(gold) and window == gold[: len(window)]:
        cuts = _get_subtitle_cuts(title or "", gold_tokens)
        is_subtitle = len(window) in cuts
        status = TitleStatus.SUBTITLE_DROPPED if is_subtitle else TitleStatus.TRUNCATED
    elif PROFILE_FORMULA_PATTERN.search(text) or PROFILE_LATEX_PATTERN.search(text):
        status = TitleStatus.FORMULA
    else:
        status = TitleStatus.WORD_EDITS
    return TitleMatch(status, start, end, typo_rate, edits)


# ---------------------------------------------------------------- authors


def get_surname(author: str) -> str:
    """Return the folded last word of an author's surname.

    A name with a comma is "Surname, Given"; otherwise the surname is the
    last word. A trailing "Jr", a Roman numeral or a single letter (OpenAlex
    sometimes appends an initial, as in "Andrea Cappelli A") is skipped.
    """
    name = author.split(",")[0] if "," in author else author
    words = [t.folded for t in get_tokens(name)]
    while len(words) > 1 and (
        words[-1] in {"jr", "sr", "ii", "iii", "iv"} or len(words[-1]) == 1
    ):
        words.pop()
    return words[-1] if words else ""


def _read_author_format(raw: str, token: Token) -> AuthorFormat:
    """Return the format of the author whose surname ends in ``token``.

    The surname is first extended over hyphenated parts on both sides and
    over particles such as "van der" on the left, so that "J.-M.
    Nava-Sedeno" reads as initials before the surname.
    """
    start = token.start
    while head := _SURNAME_HEAD.search(raw[:start]):
        start = head.start()
    before = raw[:start]
    after = _SURNAME_TAIL.sub("", raw[token.end :], count=1)
    if _GIVEN_BEFORE.search(before):
        return AuthorFormat.FULL_NAME
    if before.endswith((" ", ".", "-")) and _INITIALS_BEFORE.search(before.rstrip()):
        return AuthorFormat.INITIALS_SURNAME
    if _INITIALS_AFTER.match(after):
        return AuthorFormat.SURNAME_INITIALS
    if _BARE_INITIALS_BEFORE.search(before):
        return AuthorFormat.INITIALS_SURNAME
    if _GIVEN_AFTER.match(after):
        return AuthorFormat.SURNAME_GIVEN
    if _SURNAME_ALONE.match(after):
        return AuthorFormat.SURNAME_ONLY
    return AuthorFormat.OTHER


def measure_authors(
    raw: str, tokens: list[Token], authors: Sequence[str], limit: int
) -> AuthorMatch:
    """Return how the gold authors appear before word ``limit`` of the string.

    The surnames are searched in gold order; a surname that is not found is
    skipped and the search goes on from the last hit.
    """
    position = 0
    first: Token | None = None
    listed = 0
    for author in authors:
        surname = get_surname(author)
        if not surname:
            continue
        for index in range(position, limit):
            if tokens[index].folded == surname:
                first = first or tokens[index]
                listed += 1
                position = index + 1
                break
    form = AuthorFormat.NONE if first is None else _read_author_format(raw, first)
    is_et_al = PROFILE_ET_AL_PATTERN.search(raw) is not None
    return AuthorMatch(form, len(authors), listed, is_et_al)


# ------------------------------------------------------------------ venue


def get_venue_words(venue: str) -> list[str]:
    """Return the folded content words of a venue name.

    OpenAlex sometimes writes two spellings separated by ``/``; only the
    first is used.
    """
    first = venue.split("/")[0] if venue.count("/") == 1 else venue
    return [
        t.folded for t in get_tokens(first) if t.folded not in SYNTH_VENUE_DROPPED_WORDS
    ]


def _is_subsequence(part: str, word: str) -> bool:
    """Return whether the letters of ``part`` occur in ``word`` in order."""
    letters = iter(word)
    return all(char in letters for char in part)


def _is_acronym(text: str, words: list[str]) -> bool:
    """Return whether ``text`` is built from the leading venue words.

    The text is split into pieces, one per venue word in order and without
    gaps; each piece starts with the first letter of its word and its other
    letters occur in the word in order. At least two words must be used, so
    ApJ fits "astrophysical journal" and MNRAS fits "monthly notices royal
    astronomical society".
    """
    target = text.casefold()

    def fits(rest: str, index: int) -> bool:
        if not rest:
            return index > 1
        if index >= len(words):
            return False
        word = words[index]
        return any(
            fits(rest[size:], index + 1)
            for size in range(1, len(rest) + 1)
            if rest[0] == word[0] and _is_subsequence(rest[1:size], word[1:])
        )

    return fits(target, 0)


def _get_volume_index(tokens: list[Token], volume: str, start: int) -> int | None:
    """Return the index of the first word from ``start`` on that is the volume."""
    for index in range(start, len(tokens)):
        if _is_biblio_word(tokens[index].folded, volume):
            return index
    return None


def _get_prefix_run(folded: list[str], start: int, words: list[str]) -> int:
    """Return how many string words from ``start`` are prefixes of the venue."""
    run = 0
    while (
        run < len(words)
        and start + run < len(folded)
        and words[run].startswith(folded[start + run])
    ):
        run += 1
    return run


def measure_venue(
    raw: str,
    tokens: list[Token],
    venue: str | None,
    title: TitleMatch,
    volume: str,
    page: str,
) -> VenueStatus:
    """Return how the gold venue appears in the donor string.

    Only the content words outside the title span are searched, on both
    sides without the words that a venue abbreviation drops.

    - Full: all venue words stand in a row, in any order.
    - Abbreviated: two or more string words in a row are prefixes of the
      leading venue words; or the first venue word stands alone right before
      the volume (Physica A 412); or a word with two or more capitals is an
      acronym of the leading venue words (ApJ).
    - Lost to a macro: none of the above, but the volume and the first page
      are present and the volume follows an empty slot or the year directly.
    - Dropped: everything else. No gold: the gold work has no venue.

    ``volume`` and ``page`` are the lookup forms of the gold volume and first
    page, empty if absent.
    """
    words = get_venue_words(venue) if venue else []
    if not words:
        return VenueStatus.NO_GOLD
    skip = range(0)
    if title.start is not None and title.end is not None:
        skip = range(title.start, title.end)
    rest = [
        (i, t)
        for i, t in enumerate(tokens)
        if i not in skip and t.folded not in SYNTH_VENUE_DROPPED_WORDS
    ]
    folded = [t.folded for _, t in rest]
    for start in range(len(folded) - len(words) + 1):
        if sorted(folded[start : start + len(words)]) == sorted(words):
            return VenueStatus.FULL
    for start in range(len(folded)):
        run = _get_prefix_run(folded, start, words)
        if run >= 2 or (run == 1 and len(words) == 1):
            return VenueStatus.ABBREVIATED
        if (
            run == 1
            and folded[start] == words[0]
            and start + 1 < len(folded)
            and volume
            and _is_biblio_word(folded[start + 1], volume)
        ):
            return VenueStatus.ABBREVIATED
    for _, token in rest:
        capitals = sum(1 for char in token.text if char.isupper())
        if capitals >= 2 and _is_acronym(token.text, words):
            return VenueStatus.ABBREVIATED
    after = title.end if title.end is not None else 0
    index = _get_volume_index(tokens, volume, after) if volume else None
    has_page = bool(page) and any(_is_biblio_word(t.folded, page) for t in tokens)
    if index is not None and has_page:
        before = raw[: tokens[index].start]
        if _EMPTY_SLOT_BEFORE.search(before):
            return VenueStatus.MACRO_LOST
        if index > 0 and _YEAR_WORD.fullmatch(tokens[index - 1].folded):
            return VenueStatus.MACRO_LOST
    return VenueStatus.DROPPED


# ------------------------------------------------- year, volume and pages


def _is_biblio_word(word: str, value: str) -> bool:
    """Return whether a folded string word is the lookup form ``value``.

    A word such as "d58" also counts for the volume "58", because a series
    letter is often glued to the volume.
    """
    return (
        normalise_biblio_token(word) == value
        or word.lstrip("abcdefghijklmnopqrstuvwxyz") == value
    )


def is_value_present(tokens: list[Token], value: str | None) -> bool | None:
    """Return whether a volume or page is a word of the string.

    The result is ``None`` if the gold value is missing or has no lookup form.
    """
    lookup = normalise_biblio_token(value) if value else ""
    if not lookup:
        return None
    return any(_is_biblio_word(t.folded, lookup) for t in tokens)


def is_year_present(tokens: list[Token], year: int | None) -> bool | None:
    """Return whether the gold year is a word of the string, letter suffix allowed."""
    if year is None:
        return None
    pattern = re.compile(rf"{year}[a-z]?")
    return any(pattern.fullmatch(t.folded) for t in tokens)


# ---------------------------------------------------------------- masking


def measure_masking(original: str | None, masked: str) -> MaskMatch:
    """Return the cuts of the masking rule and the artefacts they left.

    The cuts are counted on the original string: the merged spans of the
    identifier rules, then the spans of the residue scrub on the result. The
    kinds are the names of the rules that matched. The artefacts are the
    names of the artefact patterns that match the masked string. Without an
    original string, the cut count is ``None`` and no kind is known.
    """
    artefacts = tuple(
        name for name, rule in PROFILE_ARTEFACT_PATTERNS if rule.search(masked)
    )
    if original is None:
        return MaskMatch(None, (), artefacts)
    kinds = {name for name, rule in MASK_RULES if rule.search(original)}
    cut = mask_identifiers_at_cuts(original)
    residue = [
        (name, match)
        for name, rule in SILVER_RESIDUE_PATTERNS
        for match in rule.finditer(cut)
        if match.end() > match.start()
    ]
    kinds |= {name for name, _ in residue}
    cuts = len(find_mask_spans(original)) + len(residue)
    return MaskMatch(cuts, tuple(sorted(kinds)), artefacts)


# ---------------------------------------------------------------- profile


@dataclass(frozen=True)
class Donor:
    """A donor entry with its masked string, original string and gold work."""

    entry_id: str
    masked: str
    original: str | None
    work: Work
    entry_class: str
    form: str
    era: str
    discipline: str
    citing_year: int


def build_profile(donor: Donor) -> DonorProfile:
    """Measure every feature of one donor string against its gold work."""
    work = donor.work
    # A formula placeholder is blanked out with spaces, so that its letters
    # and digits are no words but every offset stays the same.
    blanked = PROFILE_FORMULA_PATTERN.sub(
        lambda match: " " * len(match.group()), donor.masked
    )
    tokens = get_tokens(blanked)
    title = measure_title(donor.masked, tokens, work.title)
    limit = title.start if title.start is not None else len(tokens)
    authors = measure_authors(blanked, tokens, work.authors or (), limit)
    volume = normalise_biblio_token(work.volume) if work.volume else ""
    page = normalise_biblio_token(work.first_page) if work.first_page else ""
    venue = measure_venue(blanked, tokens, work.venue, title, volume, page)
    masking = measure_masking(donor.original, donor.masked)
    return DonorProfile(
        entry_id=donor.entry_id,
        work_id=work.work_id,
        entry_class=donor.entry_class,
        form=donor.form,
        era=donor.era,
        discipline=donor.discipline,
        citing_year=donor.citing_year,
        length=len(donor.masked),
        title=title.status.value,
        title_typo_rate=None if title.typo_rate is None else round(title.typo_rate, 4),
        title_word_edits=title.word_edits,
        venue=venue.value,
        author_format=authors.format.value,
        authors_gold=authors.gold,
        authors_listed=authors.listed,
        et_al=authors.et_al,
        year=is_year_present(tokens, work.year),
        volume=is_value_present(tokens, work.volume),
        pages=is_value_present(tokens, work.first_page),
        latex_residue=len(PROFILE_LATEX_PATTERN.findall(blanked)),
        formula_placeholders=len(PROFILE_FORMULA_PATTERN.findall(donor.masked)),
        cuts=masking.cuts,
        cut_kinds=masking.kinds,
        artefacts=masking.artefacts,
    )


# ---------------------------------------------------------------- summary


def get_rates(profiles: Sequence[DonorProfile]) -> dict[str, float]:
    """Return the shares and means of the features over a group of profiles.

    A share of a status is over all profiles of the group; a presence share
    is over the profiles whose gold work has the value; the mean typo rate is
    over the profiles with a found title. A rate without any profile to
    count is left out.
    """
    count = len(profiles)
    rates: dict[str, float] = {}
    for field, values in (
        ("title", TitleStatus),
        ("venue", VenueStatus),
        ("author_format", AuthorFormat),
    ):
        counter = Counter(getattr(p, field) for p in profiles)
        for value in values:
            rates[f"{field}.{value.value}"] = counter[value.value] / count
    rates["et_al"] = sum(p.et_al for p in profiles) / count
    with_authors = [p for p in profiles if p.authors_gold]
    if with_authors:
        rates["authors_listed_share"] = sum(
            min(1.0, p.authors_listed / p.authors_gold) for p in with_authors
        ) / len(with_authors)
    for field in ("year", "volume", "pages"):
        known = [getattr(p, field) for p in profiles if getattr(p, field) is not None]
        if known:
            rates[f"{field}_present"] = sum(known) / len(known)
    typos = [p.title_typo_rate for p in profiles if p.title_typo_rate is not None]
    if typos:
        rates["title_typo_rate"] = sum(typos) / len(typos)
        rates["title_any_typo"] = sum(1 for t in typos if t > 0) / len(typos)
    rates["latex_residue"] = sum(1 for p in profiles if p.latex_residue) / count
    rates["formula_placeholder"] = (
        sum(1 for p in profiles if p.formula_placeholders) / count
    )
    for name, _ in PROFILE_ARTEFACT_PATTERNS:
        rates[f"artefact.{name}"] = (
            sum(1 for p in profiles if name in p.artefacts) / count
        )
    return {key: round(value, 4) for key, value in rates.items()}


def build_summary(
    profiles: Sequence[DonorProfile], skipped: Mapping[str, int]
) -> dict[str, object]:
    """Return the summary: counts, rates per class and era, and the cells.

    Every class, era and discipline that occurs among the donors is a cell.
    A cell with fewer than the minimum donors takes its rates from its class
    and era, and if that group is small too, from its class; the level used
    is recorded per cell.
    """
    by_cell: dict[tuple[str, str, str], list[DonorProfile]] = defaultdict(list)
    by_class_era: dict[tuple[str, str], list[DonorProfile]] = defaultdict(list)
    by_class: dict[str, list[DonorProfile]] = defaultdict(list)
    for profile in profiles:
        by_cell[(profile.entry_class, profile.era, profile.discipline)].append(profile)
        by_class_era[(profile.entry_class, profile.era)].append(profile)
        by_class[profile.entry_class].append(profile)
    cells: dict[str, object] = {}
    for (entry_class, era, discipline), members in sorted(by_cell.items()):
        group = members
        level = FallbackLevel.CLASS_ERA_DISCIPLINE
        if len(group) < PROFILE_MIN_CELL_DONORS:
            group = by_class_era[(entry_class, era)]
            level = FallbackLevel.CLASS_ERA
        if len(group) < PROFILE_MIN_CELL_DONORS:
            group = by_class[entry_class]
            level = FallbackLevel.CLASS
        cells["|".join((entry_class, era, discipline))] = {
            "level": level.value,
            "donors_in_cell": len(members),
            "donors_used": len(group),
            "rates": get_rates(group),
        }
    return {
        "donors": len(profiles),
        "min_cell_donors": PROFILE_MIN_CELL_DONORS,
        "skipped_forms": dict(sorted(skipped.items())),
        "donors_per_class": dict(
            sorted(Counter(p.entry_class for p in profiles).items())
        ),
        "rates_all": get_rates(profiles),
        "rates_class_era": {
            f"{c}|{e}": {"donors": len(m), "rates": get_rates(m)}
            for (c, e), m in sorted(by_class_era.items())
        },
        "cells": cells,
    }


# ------------------------------------------------------------------ input


def _read_jsonl(path: Path) -> Iterator[dict[str, object]]:
    """Yield the records of a JSON lines file, gzip-compressed or not."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def _get_str(record: Mapping[str, object], key: str) -> str:
    value = record[key]
    if not isinstance(value, str):
        raise ConfigError(f"field {key!r} is not a string: {value!r}")
    return value


def read_masked(directory: Path) -> dict[str, str]:
    """Return the masked string of every entry of the ``<year>/*.jsonl`` files."""
    masked: dict[str, str] = {}
    for path in sorted(directory.glob("*/*.jsonl")):
        for paper in _read_jsonl(path):
            paper_id = _get_str(paper, "paper_id")
            entries = paper["bib_entries"]
            assert isinstance(entries, dict)
            for key, entry in entries.items():
                masked[f"{paper_id}#{key}"] = entry["bib_entry_raw"]
    return masked


def read_originals(sample: Path, wanted: set[str]) -> dict[str, str]:
    """Return the original strings of the wanted entries from the sample."""
    originals: dict[str, str] = {}
    for paper in _read_jsonl(sample):
        paper_id = _get_str(paper, "paper_id")
        entries = paper["bib_entries"]
        assert isinstance(entries, dict)
        for key, entry in entries.items():
            entry_id = f"{paper_id}#{key}"
            if entry_id in wanted:
                originals[entry_id] = entry["bib_entry_raw"]
    return originals


def read_donors(
    silver: Path, resolved: Path, sample: Path | None
) -> tuple[list[Donor], Counter[str]]:
    """Read the dev donors and count the entries of the skipped forms.

    Raises
    ------
    ConfigError:
        If a labelled entry is not of the dev split, has no class record or
        no resolved work, or if its resolved work is not its gold work.
    """
    meta = {
        _get_str(r, "entry_id"): r for r in _read_jsonl(silver / "silver_meta.jsonl")
    }
    strata = {_get_str(r, "entry_id"): r for r in _read_jsonl(silver / "strata.jsonl")}
    works = {
        str(r.entry_id): r.work
        for path in sorted(resolved.glob("*/*/resolved.jsonl"))
        for r in read_resolved(path)
    }
    masked = read_masked(silver / PROFILE_SPLIT / "in")
    labels = list(_read_jsonl(silver / PROFILE_SPLIT / "gold" / "labels.jsonl"))
    wanted = {_get_str(label, "entry_id") for label in labels}
    originals = read_originals(sample, wanted) if sample else {}
    donors: list[Donor] = []
    skipped: Counter[str] = Counter()
    for label in labels:
        entry_id = _get_str(label, "entry_id")
        record = meta.get(entry_id)
        if record is None or record.get("split") != PROFILE_SPLIT:
            raise ConfigError(f"entry {entry_id} is not of the dev split")
        stratum = strata.get(entry_id)
        work = works.get(entry_id)
        gold = label["work_id"]
        assert isinstance(gold, dict)
        if stratum is None or work is None or work.work_id != gold["value"]:
            raise ConfigError(f"entry {entry_id} has no class or no matching work")
        axes = stratum["axes"]
        assert isinstance(axes, dict)
        form = str(axes["form"])
        if form not in PROFILE_DONOR_FORMS:
            skipped[form] += 1
            continue
        year = record["year"]
        assert isinstance(year, int)
        donors.append(
            Donor(
                entry_id=entry_id,
                masked=masked[entry_id],
                original=originals.get(entry_id),
                work=work,
                entry_class=_get_str(stratum, "class"),
                form=form,
                era=str(axes["era"]),
                discipline=str(axes["discipline"]),
                citing_year=year,
            )
        )
    return donors, skipped


# ----------------------------------------------------------------- output


def _get_profile_row(profile: DonorProfile) -> dict[str, object]:
    row = asdict(profile)
    row["class"] = row.pop("entry_class")
    row["cut_kinds"] = list(profile.cut_kinds)
    row["artefacts"] = list(profile.artefacts)
    return row


def write_outputs(
    out: Path,
    profiles: Sequence[DonorProfile],
    summary: Mapping[str, object],
    inputs: Sequence[Path],
) -> None:
    """Write ``profiles.jsonl``, ``summary.json`` and ``manifest.json``.

    The manifest names the inputs by the path given on the command line and
    is written last.
    """
    out.mkdir(parents=True, exist_ok=True)
    with open_atomic_text(out / "profiles.jsonl") as stream:
        for profile in profiles:
            stream.write(
                json.dumps(_get_profile_row(profile), ensure_ascii=False) + "\n"
            )
    with open_atomic_text(out / "summary.json") as stream:
        stream.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    manifest = {
        **get_code_state(ROOT),
        "inputs": {str(p): get_sha256(p) for p in inputs},
        "outputs": {
            name: get_sha256(out / name) for name in ("profiles.jsonl", "summary.json")
        },
    }
    with open_atomic_text(out / "manifest.json") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser of the tool."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--silver", type=Path, required=True, help="silver set directory"
    )
    parser.add_argument("--resolved", type=Path, required=True, help="resolve_ids/dev")
    parser.add_argument("--sample", type=Path, help="sample with the original strings")
    parser.add_argument(
        "--out", "--out-dir", type=Path, required=True, help="output directory"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Fit the profiles of the dev donors and write them with a summary."""
    args = build_parser().parse_args(argv)
    donors, skipped = read_donors(args.silver, args.resolved, args.sample)
    profiles = [build_profile(donor) for donor in donors]
    summary = build_summary(profiles, skipped)
    inputs = [
        args.silver / "silver_meta.jsonl",
        args.silver / "strata.jsonl",
        args.silver / PROFILE_SPLIT / "gold" / "labels.jsonl",
        *sorted((args.silver / PROFILE_SPLIT / "in").glob("*/*.jsonl")),
        *sorted(args.resolved.glob("*/*/resolved.jsonl")),
        *([args.sample] if args.sample else []),
    ]
    write_outputs(args.out, profiles, summary, inputs)
    print(f"{len(profiles)} donors, skipped {dict(skipped)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
