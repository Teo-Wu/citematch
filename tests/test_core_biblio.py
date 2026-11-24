"""Contract tests for ``core/biblio.py`` (volume and first page from raw text)."""

import pytest
from citematch.core.biblio import (
    BiblioLocation,
    parse_biblio_location,
    parse_biblio_locations,
)


@pytest.mark.parametrize(
    ("raw", "venue", "volume", "page"),
    [
        ("A. Smith, Phys. Rev. A 54, 1862 (1996).", "Phys. Rev. A", "54", "1862"),
        ("A. Smith, Phys. Rev. A 54, 1862 (1996).", "Phys. Rev.", "54", "1862"),
        ("J. Doe, Nature 412, 313 (2001)", "Nature", "412", "313"),
        ("K. Lee, ApJ 500, L5 (1998)", "ApJ", "500", "l5"),
        ("B. Wu, Phys. Rev. Lett. 77 (1996) 3865.", "Phys. Rev. Lett.", "77", "3865"),
        ("C. Roe, J. Chem. Phys. 98, 5648-5652", "J. Chem. Phys.", "98", "5648"),
        ("D. Poe, Science 291:1304-1351", "Science", "291", "1304"),
        ("E. Fry, J. Appl. Phys. 12(3):34-56", "J. Appl. Phys.", "12", "34"),
        ("F. Kay, PHYS. REV. D 80, 041701(R)", "Phys. Rev. D", "80", "41701"),
        ("G. Ito, Phys. Rev. B 99, 0123", "Phys. Rev. B", "99", "123"),
        ("H. Ng, Foo, vol. 12, pp. 34-56, 2010.", "Foo", "12", "34"),
        ("H. Ng, Foo, vol. 12, pp. 34-56, 2010.", None, "12", "34"),
        ("I. Li, Bar, Volume 7, no. 2, pages 101-110", None, "7", "101"),
        ("J. Ra, Baz, vol. 3, no. 4, p. 55", "Not in the text", "3", "55"),
        ("K. Oh, Phys.  Rev.\n E 61, 5000", "Phys. Rev. E", "61", "5000"),
        ("L. Xu, New J. Phys. 14, e1234", "New J. Phys.", "14", "e1234"),
        ("M. Yu, Phys. Rev. A 54, 1862 (1996).", None, "54", "1862"),
        (
            "P. Kuchment, Analysis on Graphs, Proc. Symp. Pure. Math. 77, 291 (2008)",
            "Proc. Symp. Pure. Math. 77",
            "77",
            "291",
        ),
        ("N. Zo, Phys. Rev. A 93 043821 (2016).", "Not in the text", "93", "43821"),
    ],
)
def test_parse_biblio_location_reads_real_style_references(
    raw: str, venue: str | None, volume: str, page: str
) -> None:
    # expects: the volume and first page are read in lookup form from physics style,
    # keyword style and series-letter references
    assert parse_biblio_location(raw, venue) == BiblioLocation(volume, page)


@pytest.mark.parametrize(
    ("raw", "venue"),
    [
        ("A. Smith, Some Title, Nature (2001).", "Nature"),
        ("A. Smith, Some Title, arXiv:1234.5678", None),
        ("A. Smith, Book Publishers, New York, 2001.", "Book Publishers"),
        ("A. Smith, Phys. Rev. A 54 (1996).", "Phys. Rev. A"),
        ("A. Smith, Nature 412, 313", None),
        ("A. B. Smith, 2001, 1234 pages", None),
        ("J. Doe, Proc. 2001, New York", None),
        ("A. Smith, Some Title, Cambridge Univ. Press 2001, 1234", None),
        ("A. Smith, Foo, vol. 12 (2010).", "Foo"),
        ("", None),
        ("A. Smith, Nature", ""),
    ],
)
def test_parse_biblio_location_gives_none_without_volume_and_page(
    raw: str, venue: str | None
) -> None:
    # expects: a reference without a volume together with a page, or a bare form without
    # a venue to anchor it, yields None
    assert parse_biblio_location(raw, venue) is None


def test_parse_biblio_locations_gives_one_location_for_one_citation() -> None:
    # expects: a reference that cites one work yields exactly its one location
    raw = "A. Smith, Phys. Rev. A 54, 1862 (1996)."
    assert parse_biblio_locations(raw, "Phys. Rev. A") == (
        BiblioLocation("54", "1862"),
    )


def test_parse_biblio_locations_gives_every_distinct_location() -> None:
    # expects: a reference that cites two works yields both locations
    raw = (
        "A. Smith, Phys. Rev. A 54, 1862 (1996); B. Roe, Phys. Rev. B 412, 313 (2001)."
    )
    found = parse_biblio_locations(raw, "Phys. Rev. A")
    assert set(found) == {BiblioLocation("54", "1862"), BiblioLocation("412", "313")}


def test_parse_biblio_locations_counts_a_repeated_location_once() -> None:
    # expects: the same location named twice, also through two forms, is returned once
    raw = "A. Smith, Phys. Rev. A 54, 1862 (1996), see Phys. Rev. A 54, 1862."
    assert parse_biblio_locations(raw, "Phys. Rev. A") == (
        BiblioLocation("54", "1862"),
    )
