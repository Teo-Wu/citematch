"""Reading the volume and first page of a cited work from its reference text.

Physics, astronomy and many other fields cite a journal article by venue,
volume and page ("Phys. Rev. A 54, 1862 (1996)") and often leave out the
title. The lookup by volume and first page uses this module to read the two
numbers out of the raw reference string, without a language model.
"""

import re
from dataclasses import dataclass

from citematch.core.text import normalise_biblio_token

# A page: an optional letter prefix as in "L5" or "e1234", then digits. A
# range such as "34-56" matches its first number only.
_PAGE = r"([A-Za-z]{0,2}\d+)"

# The explicit form with keywords: "vol. 12, no. 3, pp. 34-56", "Volume 12,
# pages 34-56". The issue number is skipped.
_KEYWORD_LOCATION = re.compile(
    r"\bvol(?:ume|\.)?\s*(\d+)\b[\s,;:]*(?:\(?\s*no\.?\s*\d+\)?[\s,;:]*)?"
    rf"(?:pp?\.?|pages?)\s*{_PAGE}",
    re.IGNORECASE,
)

# The bare form that follows the venue: an optional series letter ("A" in
# "Phys. Rev. A 54"), the volume, an optional issue or year in parentheses,
# a separator, and the page: "54, 1862", "412, 313", "77 (1996) 3865",
# "12(3):34-56".
_BARE_TAIL = r"(?:[A-Z]\s+)?(\d{1,4})(?!\d)(?:\s*\(\d+\))?\s*[,:;]?\s*" + _PAGE
_BARE_LOCATION = re.compile(r"^[\s,.;:]*" + _BARE_TAIL)

# The bare form without a known venue: a run of at least two abbreviated
# words ("Phys. Rev.") directly followed by the bare tail.
_ABBREVIATED_VENUE_LOCATION = re.compile(
    r"\b(?:[A-Z][A-Za-z]*\.\s*){2,}" + _BARE_TAIL
)


@dataclass(frozen=True)
class BiblioLocation:
    """The volume and first page of a cited work, both in lookup form.

    Both fields are the result of ``normalise_biblio_token`` and never empty.
    """

    volume: str
    first_page: str


def parse_biblio_location(raw: str, venue: str | None) -> BiblioLocation | None:
    """Read the volume and first page out of a raw reference string.

    The explicit keyword form ("vol. 12, pp. 34-56") is recognised anywhere
    in the text. The bare form ("54, 1862") is recognised only directly
    after the venue. If that finds nothing, because the venue is missing,
    does not occur in the text or itself ends in the volume, the bare form
    is recognised after a run of at least two abbreviated words such as
    "Phys. Rev.".

    Parameters
    ----------
    raw:
        The reference string as it stands in the bibliography.
    venue:
        The venue that the extraction read from the same reference, or
        ``None`` if it found none.

    Returns
    -------
    BiblioLocation | None
        The normalised volume and first page, or ``None`` if the text gives
        no volume together with a page.
    """
    text = " ".join(raw.split())
    after_venue = _get_text_after_venue(text, venue)
    if after_venue is not None:
        bare = _BARE_LOCATION.search(after_venue)
        if bare:
            return _build_location(bare.group(1), bare.group(2))
    keyword = _KEYWORD_LOCATION.search(text)
    if keyword:
        return _build_location(keyword.group(1), keyword.group(2))
    abbreviated = _ABBREVIATED_VENUE_LOCATION.search(text)
    if abbreviated:
        return _build_location(abbreviated.group(1), abbreviated.group(2))
    return None


def parse_biblio_locations(
    raw: str, venue: str | None
) -> tuple[BiblioLocation, ...]:
    """Read every distinct volume and first page out of a raw reference string.

    A reference string that cites several works holds several locations. This
    applies the three forms of ``parse_biblio_location`` to the whole text and
    collects all matches, so that the caller can tell a single citation from a
    multiple one. A location that occurs twice, also through two forms, is
    returned once.

    Returns
    -------
    tuple[BiblioLocation, ...]
        The distinct locations in order of first occurrence by form; empty if
        the text gives no volume together with a page.
    """
    text = " ".join(raw.split())
    matches: list[re.Match[str]] = []
    after_venue = _get_text_after_venue(text, venue)
    if after_venue is not None:
        bare = _BARE_LOCATION.search(after_venue)
        if bare:
            matches.append(bare)
    matches.extend(_KEYWORD_LOCATION.finditer(text))
    matches.extend(_ABBREVIATED_VENUE_LOCATION.finditer(text))
    locations: dict[BiblioLocation, None] = {}
    for match in matches:
        location = _build_location(match.group(1), match.group(2))
        if location is not None:
            locations[location] = None
    return tuple(locations)


def _get_text_after_venue(text: str, venue: str | None) -> str | None:
    """Return the text that follows the first occurrence of the venue."""
    if not venue or not venue.strip():
        return None
    start = text.casefold().find(" ".join(venue.split()).casefold())
    if start < 0:
        return None
    return text[start + len(" ".join(venue.split())) :]


def _build_location(volume: str, first_page: str) -> BiblioLocation | None:
    """Normalise both numbers; return ``None`` if either one is empty."""
    volume_token = normalise_biblio_token(volume)
    page_token = normalise_biblio_token(first_page)
    if not volume_token or not page_token:
        return None
    return BiblioLocation(volume=volume_token, first_page=page_token)
