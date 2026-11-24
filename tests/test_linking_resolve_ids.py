"""Contract tests for ``linking/resolve_ids.py``.

Which spellings of a DOI or an arXiv id are recognised, in which order the
identifiers of an entry are trusted, how ambiguous identifiers are skipped, and
what a chunk of entries gives. Identifier masking is not tested here.
"""

from dataclasses import replace
from pathlib import Path

import builders as b
import pytest
from citematch.core.contracts import BibEntry, OpenAlexId, TantivyIndex, Work
from citematch.linking import resolve_ids
from citematch.linking.resolve_ids import resolve_batch, resolve_entry
from citematch.storage.index_store import find_by_work_id
from linking_helpers import make_index, titled_work


def _index(tmp_path: Path) -> TantivyIndex:
    return make_index(
        tmp_path,
        [
            titled_work(1, "Attention", arxiv_id="1706.03762"),
            titled_work(2, "Strings", arxiv_id="hep-th/9901001"),
            titled_work(3, "Abc", doi="10.1234/abc"),
        ],
    )


def _entry(
    raw: str = "", arxiv: tuple[str, ...] = (), links: tuple[str, ...] = ()
) -> BibEntry:
    return BibEntry(b.entry_id(1), raw, arxiv, links)


def _resolved_id(entry: BibEntry, index: TantivyIndex) -> str | None:
    resolved = resolve_entry(entry, index)
    return None if resolved is None else resolved.work.work_id


def test_contained_arxiv_id_resolves_to_the_indexed_record(tmp_path: Path) -> None:
    # expects: an arXiv id found by unarXive resolves the entry to the work that
    # equals the index's own record
    index = _index(tmp_path)
    resolved = resolve_entry(_entry(arxiv=("1706.03762",)), index)
    assert resolved is not None
    assert resolved.entry_id == b.entry_id(1)
    assert resolved.work == find_by_work_id(index, OpenAlexId("W1"))


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (_entry(raw="Vaswani. Attention. 1706.03762"), "W1"),
        (_entry(raw="Vaswani. Attention. arXiv:1706.03762v2"), "W1"),
        (_entry(raw="Vaswani. Attention. ARXIV:1706.03762V2"), "W1"),
        (_entry(raw="Green. Strings. hep-th/9901001"), "W2"),
        (_entry(raw="Green. Strings. arXiv:hep-th/9901001v3."), "W2"),
        (_entry(arxiv=("1706.03762",)), "W1"),
        (_entry(arxiv=("arXiv:1706.03762v2",)), "W1"),
        (_entry(arxiv=("https://arxiv.org/abs/1706.03762v2",)), "W1"),
        (_entry(arxiv=("https://arxiv.org/pdf/1706.03762v2.pdf",)), "W1"),
        (_entry(arxiv=("https://arxiv.org/pdf/1706.03762.pdf",)), "W1"),
        (_entry(arxiv=("hep-th/9901001",)), "W2"),
        (_entry(arxiv=("https://arxiv.org/abs/hep-th/9901001v1",)), "W2"),
        (_entry(arxiv=("HEP-TH/9901001",)), "W2"),
        (_entry(raw="Author. Title. doi:10.1234/abc,2020"), "W3"),
        (_entry(raw="Author. Title. 10.1234/abc, 2020."), "W3"),
        (_entry(raw="Author. Title. 10.1234/ABC;2020"), "W3"),
        (_entry(raw="Author. Title. (10.1234/abc)."), "W3"),
        (_entry(links=("https://doi.org/10.1234/ABC",)), "W3"),
        (_entry(links=("http://dx.doi.org/10.1234/abc",)), "W3"),
        (_entry(raw="Author. Title. https://doi.org/10.1234/abc"), "W3"),
    ],
    ids=[
        "raw-arxiv-bare",
        "raw-arxiv-prefixed-versioned",
        "raw-arxiv-upper-case-version",
        "raw-old-style",
        "raw-old-style-prefixed-versioned-dot",
        "contained-bare",
        "contained-prefixed-versioned",
        "contained-abs-url",
        "contained-pdf-url-versioned",
        "contained-pdf-url",
        "contained-old-style",
        "contained-old-style-url",
        "contained-old-style-upper-case",
        "raw-doi-before-comma",
        "raw-doi-before-comma-space",
        "raw-doi-upper-case-before-semicolon",
        "raw-doi-in-brackets",
        "link-doi-org",
        "link-dx-doi-org",
        "raw-doi-link",
    ],
)
def test_identifier_forms_resolve_to_the_one_indexed_work(
    tmp_path: Path, entry: BibEntry, expected: str
) -> None:
    # expects: arXiv ids and DOIs in any recognised spelling (prefix, URL,
    # version suffix in any letter case, .pdf, old-style category, trailing text
    # after a comma, semicolon, dot or closing bracket), from the contained
    # fields or the raw text, resolve to the one indexed work
    assert _resolved_id(entry, _index(tmp_path)) == expected


def test_unresolvable_entries_give_none_without_a_lookup_of_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: no identifier, empty raw text, ids the index does not know or
    # ids that normalise to nothing ("arXiv:", "v2", "https://doi.org/") all give
    # None, never an error, and an empty identifier never reaches the index
    index = _index(tmp_path)
    assert resolve_entry(_entry(), index) is None
    unknown = _entry(links=("https://doi.org/10.9999/unknown",))
    assert resolve_entry(unknown, index) is None
    assert resolve_entry(_entry(arxiv=("0000.00000",)), index) is None
    assert resolve_entry(_entry(links=("https://example.org/page",)), index) is None
    looked_up: list[str] = []

    def spy(index: TantivyIndex, identifier: str) -> tuple[Work, ...]:
        looked_up.append(identifier)
        return ()

    monkeypatch.setattr(resolve_ids, "find_all_by_identifier", spy)
    blank = _entry(
        arxiv=("arXiv:", "", "  ", "v2", ".pdf"), links=("https://doi.org/",)
    )
    assert resolve_entry(blank, index) is None
    assert looked_up == []


def test_repeated_identifier_is_looked_up_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: the same identifier in the contained ids and the raw text causes a
    # single lookup of each of its forms (the arXiv DataCite DOI first, then the
    # bare id)
    looked_up: list[str] = []

    def spy(index: TantivyIndex, identifier: str) -> tuple[Work, ...]:
        looked_up.append(identifier)
        return ()

    monkeypatch.setattr(resolve_ids, "find_all_by_identifier", spy)
    entry = _entry(raw="see 1706.03762", arxiv=("arXiv:1706.03762v2",))
    assert resolve_entry(entry, _index(tmp_path)) is None
    assert looked_up == ["10.48550/arxiv.1706.03762", "1706.03762"]


def test_trust_order_is_link_doi_contained_arxiv_raw_doi_raw_arxiv(
    tmp_path: Path,
) -> None:
    # expects: with all four kinds present the link DOI wins; removing winners
    # one by one gives contained arXiv, raw DOI, raw arXiv; a link DOI and a
    # contained arXiv id that the corpus does not know are passed over
    index = make_index(
        tmp_path,
        [
            titled_work(1, "Link doi", doi="10.1000/link"),
            titled_work(2, "Contained arxiv", arxiv_id="1801.00002"),
            titled_work(3, "Raw doi", doi="10.1000/raw"),
            titled_work(4, "Raw arxiv", arxiv_id="1801.00004"),
        ],
    )
    raw = "x 10.1000/raw y 1801.00004"
    full = _entry(raw, ("1801.00002",), ("https://doi.org/10.1000/link",))
    assert _resolved_id(full, index) == "W1"
    assert _resolved_id(_entry(raw, ("1801.00002",)), index) == "W2"
    assert _resolved_id(_entry(raw), index) == "W3"
    assert _resolved_id(_entry("y 1801.00004"), index) == "W4"
    unknown = _entry(raw, ("1999.99999",), ("https://doi.org/10.9999/unknown",))
    assert _resolved_id(unknown, index) == "W3"


def test_ambiguous_identifiers_are_skipped(tmp_path: Path) -> None:
    # expects: a DOI held by two works is skipped and the next identifier is
    # tried; when every identifier names more than one work the entry stays
    # unresolved (None), not the first of the twins
    index = make_index(
        tmp_path,
        [
            titled_work(1, "Twin one", doi="10.1000/twin", arxiv_id="1801.00001"),
            titled_work(2, "Twin two", doi="10.1000/twin", arxiv_id="1801.00001"),
            titled_work(3, "Unique", arxiv_id="1801.00003"),
        ],
    )
    link = ("https://doi.org/10.1000/twin",)
    assert _resolved_id(_entry(arxiv=("1801.00003",), links=link), index) == "W3"
    assert resolve_entry(_entry("10.1000/twin", ("1801.00001",), link), index) is None


def test_arxiv_id_of_two_records_resolves_through_its_datacite_doi(
    tmp_path: Path,
) -> None:
    # expects: an old-style arXiv id carried by the preprint and the journal
    # record is not ambiguous, because its DataCite DOI names the preprint
    index = make_index(
        tmp_path,
        [
            titled_work(
                7, "Noise", arxiv_id="quant-ph/0409127",
                doi="10.48550/arxiv.quant-ph/0409127",
            ),
            titled_work(8, "Noise", arxiv_id="quant-ph/0409127", doi="10.1103/x"),
        ],
    )  # fmt: skip
    entry = _entry("J. Roland and N. J. Cerf, preprint quant-ph/0409127 (2004).")
    assert _resolved_id(entry, index) == "W7"


def test_batch_returns_only_resolved_entries_and_nothing_when_disabled(
    tmp_path: Path,
) -> None:
    # expects: one ResolvedWork per resolved entry only, none for unresolved
    # ones; use_resolve_ids=False gives an empty result; an empty chunk too
    config = b.config(tmp_path)
    index = _index(tmp_path)
    entries = [
        BibEntry(b.entry_id(1), "", ("1706.03762",), ()),
        BibEntry(b.entry_id(2), "", (), ()),
        BibEntry(b.entry_id(3), "", (), ("https://doi.org/10.1234/abc",)),
    ]
    resolved = resolve_batch(config, entries, index)
    assert {r.entry_id: r.work.work_id for r in resolved} == {
        b.entry_id(1): "W1",
        b.entry_id(3): "W3",
    }
    disabled = replace(config, use_resolve_ids=False)
    assert list(resolve_batch(disabled, entries, index)) == []
    assert list(resolve_batch(config, [], index)) == []
