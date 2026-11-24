"""GROBID as an alternative extractor, for the ablation and the runtime tool.

GROBID is a CRF parser of references. This module sends a raw reference to a
running GROBID server (``/api/processCitation``, no consolidation, so nothing
is looked up outside) and turns the TEI reply into an ``Extraction`` with the
title rules of the LLM path (``core.text.is_venue_like``, placeholder titles).
Every reply is cached per SHA-256 of the raw string. It is used by
``tools/ablation/GrobidExtract.py`` and ``tools/evaluation/RuntimeLatency.py``;
the pipeline itself does not use it.
"""

from __future__ import annotations

import hashlib
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

from citematch.core.constants import (
    GROBID_TIMEOUT_SECONDS,
    GROBID_YEAR,
    PLACEHOLDER_TITLES,
)
from citematch.core.contracts import (
    BibEntry,
    ErrorInfo,
    ErrorKind,
    Extraction,
    ExtractStatus,
)
from citematch.core.text import is_venue_like, tokenise


def _element_text(element: ET.Element | None) -> str | None:
    """Return the joined, stripped text of an element, or ``None`` if empty."""
    if element is None:
        return None
    text = " ".join("".join(element.itertext()).split())
    return text or None


def parse_grobid_tei(
    tei: str,
) -> tuple[str | None, tuple[str, ...], str | None, int | None]:
    """Return title, authors, venue and year from a GROBID ``biblStruct``."""
    root = ET.fromstring(tei)
    # The processCitation reply comes without the TEI namespace, other GROBID
    # replies with it; dropping namespaces makes both read the same.
    for element in root.iter():
        if element.tag.startswith("{"):
            element.tag = element.tag.split("}", 1)[1]
    title = _element_text(root.find(".//analytic/title"))
    journal = _element_text(root.find(".//monogr/title[@level='j']"))
    book = _element_text(root.find(".//monogr/title[@level='m']"))
    venue: str | None = journal or book
    if title is None:
        # Only a book title can stand for the cited work; a journal title
        # without an article title is a reference without a title.
        title, venue = book, journal
    authors: list[str] = []
    for person in root.iter("persName"):
        forenames = [_element_text(f) for f in person.findall("forename")]
        surname = _element_text(person.find("surname"))
        name = " ".join(p for p in [*forenames, surname] if p)
        if name:
            authors.append(name)
    year = None
    for date in root.iter("date"):
        found = GROBID_YEAR.search(date.get("when") or _element_text(date) or "")
        if found:
            year = int(found.group(1))
            break
    return title, tuple(authors), venue, year


def grobid_to_extraction(entry: BibEntry, tei: str) -> Extraction:
    """Turn a GROBID reply into an extraction with the LLM path's title rules."""
    title, authors, venue, year = parse_grobid_tei(tei)
    stripped = (title or "").strip()
    if (
        not stripped
        or " ".join(tokenise(stripped)) in PLACEHOLDER_TITLES
        or is_venue_like(stripped, venue)
    ):
        # As on the LLM path, a reference without a title keeps its authors,
        # venue and year, which the title-less bibliographic lookup uses.
        return Extraction(
            entry.entry_id,
            ExtractStatus.NO_RESULT,
            authors=authors or None,
            venue=venue,
            year=year,
        )
    return Extraction(
        entry.entry_id,
        ExtractStatus.OK,
        title=stripped,
        authors=authors or None,
        venue=venue,
        year=year,
    )


def fetch_grobid_tei(url: str, raw: str, cache_dir: Path) -> str:
    """Return GROBID's TEI for one raw reference, from the cache or the server."""
    key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    path = cache_dir / key[:2] / f"{key}.xml"
    if path.is_file():
        return path.read_text(encoding="utf-8")
    form = urllib.parse.urlencode({"citations": raw, "consolidateCitations": "0"})
    request = urllib.request.Request(
        f"{url.rstrip('/')}/api/processCitation",
        data=form.encode("utf-8"),
        headers={"Accept": "application/xml"},
    )
    with urllib.request.urlopen(request, timeout=GROBID_TIMEOUT_SECONDS) as reply:
        tei = str(reply.read().decode("utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tei, encoding="utf-8")
    return tei


def extract_entry_with_grobid(
    entry: BibEntry, url: str, cache_dir: Path
) -> Extraction:
    """Extract one entry; a blank raw string is NO_RESULT, a failure ERROR."""
    if not entry.raw.strip():
        return Extraction(entry.entry_id, ExtractStatus.NO_RESULT)
    try:
        return grobid_to_extraction(entry, fetch_grobid_tei(url, entry.raw, cache_dir))
    except (urllib.error.URLError, TimeoutError, ET.ParseError, OSError) as error:
        info = ErrorInfo(ErrorKind.TRANSIENT, type(error).__name__, str(error))
        return Extraction(entry.entry_id, ExtractStatus.ERROR, error=info)
