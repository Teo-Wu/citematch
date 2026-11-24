"""Helpers for tests that need small works with authors, venue and year."""

from citematch.core.contracts import OpenAlexId, Work


def meta_work(
    n: int,
    title: str | None,
    authors: tuple[str, ...] | None = ("Creutz",),
    venue: str | None = "Physical Review",
    year: int | None = 2019,
) -> Work:
    """A work ``W<n>``; by default one author, one venue and one year.

    Authors are single words on purpose: the way a surname is taken from a full
    name is not pinned by these tests, so they only use names that are
    their own surname.
    """
    return Work(
        OpenAlexId(f"W{n}"), title=title, authors=authors, venue=venue, year=year
    )
