"""Tests of the GROBID extractor of ``tools/ablation/GrobidExtract.py`` (no network).

The GROBID functions live in ``citematch.linking.grobid``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from builders import entry_id
from citematch.core.contracts import BibEntry, ExtractStatus
from citematch.linking.grobid import (
    extract_entry_with_grobid,
    grobid_to_extraction,
)

ARTICLE = """<biblStruct xmlns="http://www.tei-c.org/ns/1.0">
  <analytic><title level="a" type="main">Quantum graphs: an introduction</title>
    <author><persName><forename type="first">Peter</forename>
      <surname>Kuchment</surname></persName></author></analytic>
  <monogr><title level="j">Waves Random Media</title>
    <imprint><date type="published" when="2004"/></imprint></monogr>
</biblStruct>"""

BOOK = """<biblStruct xmlns="http://www.tei-c.org/ns/1.0">
  <monogr><title level="m">Quantum Optics in Phase Space</title>
    <imprint><date>Wiley, 2001</date></imprint></monogr>
</biblStruct>"""


def _entry(raw: str = "x") -> BibEntry:
    return BibEntry(entry_id(1), raw, (), ())


JOURNAL_ONLY = """<biblStruct><monogr><title level="j">Phys. Rev. Lett</title>
  <imprint><date when="2003"/></imprint></monogr></biblStruct>"""
EMPTY = '<biblStruct xmlns="http://www.tei-c.org/ns/1.0"><monogr/></biblStruct>'
NO_NAMESPACE = ARTICLE.replace(' xmlns="http://www.tei-c.org/ns/1.0"', "")
QUANTUM = "Quantum graphs: an introduction"
GRAPHS = (QUANTUM, ("Peter Kuchment",), "Waves Random Media", 2004)


@pytest.mark.parametrize(
    ("tei", "status", "expected"),
    [
        # the analytic title, the journal as venue, the year from @when
        (ARTICLE, ExtractStatus.OK, GRAPHS),
        # the processCitation reply has no TEI namespace and is read alike
        (NO_NAMESPACE, ExtractStatus.OK, GRAPHS),
        # a journal title alone is no title (GROBID tags "Phys. Rev. Lett. 91,
        # 117901" references like this)
        (JOURNAL_ONLY, ExtractStatus.NO_RESULT, (None, None, "Phys. Rev. Lett", 2003)),
        # no analytic title: the monograph title, no venue, the year from text
        (BOOK, ExtractStatus.OK, ("Quantum Optics in Phase Space", None, None, 2001)),
        (EMPTY, ExtractStatus.NO_RESULT, (None, None, None, None)),
    ],
    ids=["article", "no_namespace", "journal_only", "book", "empty"],
)
def test_tei_reply_gives_a_citation_or_no_result(
    tei: str, status: ExtractStatus, expected: tuple[object, ...] | None
) -> None:
    # expects: the title, authors, venue and year that the TEI holds; a NO_RESULT
    # keeps the authors, venue and year like the LLM path
    extraction = grobid_to_extraction(_entry(), tei)
    assert extraction.status is status
    if expected is not None:
        assert (
            extraction.title, extraction.authors, extraction.venue, extraction.year
        ) == expected


def test_blank_raw_gives_no_result_without_a_request(tmp_path: Path) -> None:
    # expects: a blank raw string is NO_RESULT; the server is never asked
    blank = extract_entry_with_grobid(_entry("  "), "http://unused.invalid", tmp_path)
    assert blank.status is ExtractStatus.NO_RESULT


@pytest.mark.loopback
def test_cached_reply_is_used_and_failure_is_an_error(tmp_path: Path) -> None:
    # expects: a cached TEI answers without a server; an unreachable server gives ERROR
    raw = "P. Kuchment, Quantum graphs (2004)"
    key = hashlib.sha256(raw.encode()).hexdigest()
    (tmp_path / key[:2]).mkdir()
    (tmp_path / key[:2] / f"{key}.xml").write_text(ARTICLE, encoding="utf-8")
    cached = extract_entry_with_grobid(_entry(raw), "http://unused.invalid", tmp_path)
    assert cached.title == "Quantum graphs: an introduction"
    failed = extract_entry_with_grobid(_entry("other"), "http://127.0.0.1:9", tmp_path)
    assert failed.status is ExtractStatus.ERROR
