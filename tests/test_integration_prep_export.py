"""Contract tests for ``integration/prep.py`` and ``integration/export.py``.

The chunk layout is unarXive's own (paper per line, ``bib_entries`` keyed by
bib key), built by hand here. The textual forms of the ids values are those of
unarXive's own writer (the corpus stores bare values and
export converts them). Prep skips no entry, and every
fixture entry has reference text, so no test expects a skip. The raw
identifier masking is not touched.
"""

import copy
import dataclasses
import itertools
import json
from pathlib import Path
from typing import Any

import pytest
from citematch.core.contracts import (
    BibEntry,
    CheckError,
    ConfigError,
    CorpusHash,
    Decision,
    DecisionStatus,
    EntryId,
    KeyScheme,
    LinkRow,
    OpenAlexId,
    RecordFormatError,
    TantivyIndex,
    UnarxiveIds,
    Work,
    WorkKey,
    make_entry_id,
)
from citematch.integration import export, prep
from citematch.storage import index_store, jsonl

IDS_KEYS = {
    "open_alex_id",
    "sem_open_alex_id",
    "pubmed_id",
    "pmc_id",
    "doi",
    "arxiv_id",
}
KEY_A, KEY_B, KEY_C, KEY_D = (c * 40 for c in "abcd")


def _entry(raw: str, arxiv: list[str], urls: list[str | None]) -> dict[str, object]:
    return {
        "bib_entry_raw": raw,
        "contained_arXiv_ids": [
            {"id": i, "text": f"arXiv:{i}", "start": 0, "end": 5} for i in arxiv
        ],
        "contained_links": [
            {"url": u, "text": "link", "start": 1, "end": 4} for u in urls
        ],
        "other_field": {"kept": [1, 2]},
    }


def _papers() -> list[dict[str, Any]]:
    """Four papers: two entries, none, one entry, and an empty bib_entries dict."""
    return [
        {
            "paper_id": "1809.10617",
            "metadata": {"title": "Ünïcode title"},
            "bib_entries": {
                KEY_B: _entry(
                    "B. Beta. Listed first. 2019.",
                    ["1206.2606"],
                    [None, "http://x.org/a"],
                ),
                KEY_A: _entry("A. Alpha. Another one. 2020.", [], []),
            },
        },
        {"paper_id": "1809.10618", "abstract": "no references here"},
        {
            "paper_id": "astro-ph_0601001",
            "bib_entries": {
                KEY_C: _entry("C. Gamma. Old style id. 2006.", [], ["http://y.org"])
            },
        },
        {"paper_id": "1809.10619", "bib_entries": {}, "note": "empty references"},
    ]


def _write_chunk(path: Path, papers: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(p) + "\n" for p in papers), encoding="utf-8")
    return path


def _read_chunk(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _eid(paper: str, key: str) -> EntryId:
    return make_entry_id(paper, key)


def _rich_work() -> Work:
    return Work(
        OpenAlexId("W42"),
        title="Rich",
        year=2020,
        doi="10.1000/xyz",
        arxiv_id="1809.10617",
        pubmed_id="31415926",
        pmc_id="PMC271828",
    )


def _second_work() -> Work:
    return Work(
        OpenAlexId("W43"),
        title="Second",
        year=2021,
        doi="10.2000/second",
        pmc_id="PMC777",
    )


def _index(tmp_path: Path) -> TantivyIndex:
    works = [_rich_work(), _second_work()]
    return index_store.build_index(works, CorpusHash("h"), tmp_path / "idx")


def _ok(entry_id: EntryId, key: WorkKey) -> Decision:
    return Decision(entry_id, DecisionStatus.OK, work_id=key)


def test_prepare_chunk_flattens_unarxive_entries_in_file_order(tmp_path: Path) -> None:
    # expects: one BibEntry per bib entry in line then key order, id=make_entry_id, raw
    # kept, arXiv ids and non-None urls flattened, pass-through paper adds none; missing
    # optional fields read as empty; result survives a storage round trip
    chunk = _write_chunk(tmp_path / "2018" / "c.jsonl", _papers())
    entries = prep.prepare_chunk(chunk)
    assert list(entries) == [
        BibEntry(
            _eid("1809.10617", KEY_B),
            "B. Beta. Listed first. 2019.",
            ("1206.2606",),
            ("http://x.org/a",),
        ),
        BibEntry(_eid("1809.10617", KEY_A), "A. Alpha. Another one. 2020.", (), ()),
        BibEntry(
            _eid("astro-ph_0601001", KEY_C),
            "C. Gamma. Old style id. 2006.",
            (),
            ("http://y.org",),
        ),
    ]
    stored = tmp_path / "entries.jsonl"
    jsonl.write_bib_entries(stored, entries)
    assert list(jsonl.read_bib_entries(stored)) == list(entries)
    sparse = {
        "paper_id": "1809.10617",
        "bib_entries": {KEY_A: {}, KEY_B: {"bib_entry_raw": "B. Beta."}},
    }
    chunk = _write_chunk(tmp_path / "sparse.jsonl", [sparse])
    assert list(prep.prepare_chunk(chunk)) == [
        BibEntry(_eid("1809.10617", KEY_A), "", (), ()),
        BibEntry(_eid("1809.10617", KEY_B), "B. Beta.", (), ()),
    ]


@pytest.mark.parametrize(
    ("lines", "bad_line"),
    [
        (['{"paper_id": "1809.10617"}', "{not json"], 2),
        (['{"bib_entries": {}}'], 1),
        (
            [
                '{"paper_id": "1809.10617"}',
                '{"paper_id": "1809.10618", "bib_entries": ["x"]}',
            ],
            2,
        ),
        (['{"paper_id": "1809.10617"}', "[1, 2]"], 2),
        (
            [
                '{"paper_id": "1809.10617"}',
                '{"paper_id": "1809.10618"}',
                '{"paper_id": "1809.10617"}',
            ],
            3,
        ),
    ],
    ids=[
        "invalid-json",
        "missing-paper-id",
        "bib-entries-not-dict",
        "json-list-line",
        "repeated-paper-id",
    ],
)
def test_prepare_chunk_rejects_malformed_lines_with_line_number(
    tmp_path: Path, lines: list[str], bad_line: int
) -> None:
    # expects: RecordFormatError whose .line is the 1-based number of the offending line
    # and whose path is the chunk; a missing chunk gives ConfigError, not
    # FileNotFoundError
    chunk = tmp_path / "c.jsonl"
    chunk.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(RecordFormatError) as caught:
        prep.prepare_chunk(chunk)
    assert caught.value.line == bad_line
    assert caught.value.path == chunk
    with pytest.raises(ConfigError):
        prep.prepare_chunk(tmp_path / "missing.jsonl")


def test_build_links_maps_each_work_key_to_the_unarxive_ids(tmp_path: Path) -> None:
    # expects: one LinkRow per entry in entry order (results given shuffled, one
    # no-match entry before OK entries); OpenAlex key -> its own work's URLs and ids;
    # DOI crosslink -> only the doi, arXiv crosslink -> only the arxiv_id; non-OK result
    # -> all-empty UnarxiveIds; no entries give no rows
    ids = [
        _eid("p1", KEY_A),
        _eid("p1", KEY_B),
        _eid("p2", KEY_C),
        _eid("p2", KEY_D),
        _eid("p3", KEY_A),
        _eid("p3", KEY_B),
    ]
    entries = [BibEntry(i, "raw", (), ()) for i in ids]
    # ids[0] has a no-match result and sits before OK entries; results are shuffled.
    results = [
        Decision(ids[0], DecisionStatus.NO_MATCH),
        _ok(ids[4], WorkKey(KeyScheme.OPENALEX, "W43")),
        _ok(ids[2], WorkKey(KeyScheme.DOI, "10.5555/cross")),
        Decision(ids[3], DecisionStatus.NO_MATCH),
        _ok(ids[1], WorkKey(KeyScheme.OPENALEX, "W42")),
        _ok(ids[5], WorkKey(KeyScheme.ARXIV, "2101.00001")),
    ]
    rows = export.build_links(entries, results, _index(tmp_path))
    assert [r.entry_id for r in rows] == ids
    assert rows[0].ids == UnarxiveIds()
    first = rows[1].ids
    assert first.open_alex_id == "https://openalex.org/W42"
    assert first.sem_open_alex_id == "https://semopenalex.org/work/W42"
    assert first.doi == "10.1000/xyz"
    assert first.pubmed_id == "https://pubmed.ncbi.nlm.nih.gov/31415926"
    assert first.pmc_id == "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC271828"
    assert first.arxiv_id == "1809.10617"
    cross = rows[2].ids
    assert cross.doi == "10.5555/cross"
    assert dataclasses.replace(cross, doi="") == UnarxiveIds()
    assert rows[3].ids == UnarxiveIds()
    second = rows[4].ids
    assert second.open_alex_id == "https://openalex.org/W43"
    assert second.sem_open_alex_id == "https://semopenalex.org/work/W43"
    assert second.doi == "10.2000/second"
    assert second.pmc_id == "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC777"
    assert (second.pubmed_id, second.arxiv_id) == ("", "")
    assert rows[5].ids.arxiv_id == "2101.00001"
    assert dataclasses.replace(rows[5].ids, arxiv_id="") == UnarxiveIds()
    assert list(export.build_links([], [], _index(tmp_path))) == []


_INDEX_NUMBERS = itertools.count()


def _ids_of_work(tmp_path: Path, work: Work) -> UnarxiveIds:
    """Export the ids of one OK match to ``work``, which is put in a fresh index."""
    entry = BibEntry(_eid("p1", KEY_A), "raw", (), ())
    results = [_ok(entry.entry_id, WorkKey(KeyScheme.OPENALEX, work.work_id))]
    index = index_store.build_index(
        [work], CorpusHash("h"), tmp_path / f"idx{next(_INDEX_NUMBERS)}"
    )
    (row,) = export.build_links([entry], results, index)
    return row.ids


def test_ids_have_the_textual_forms_of_unarxive(tmp_path: Path) -> None:
    # expects: open_alex_id and sem_open_alex_id are URLs of the short id, bare PubMed
    # and PMC ids become URLs (a PubMed id already in URL form is not prefixed twice),
    # the arXiv id is bare (old style keeps the archive), a work without optional
    # identifiers gives "" for the rest
    plain = _ids_of_work(tmp_path, Work(OpenAlexId("W3003414507"), title="t"))
    assert plain.open_alex_id == "https://openalex.org/W3003414507"
    assert plain.sem_open_alex_id == "https://semopenalex.org/work/W3003414507"
    assert (plain.pubmed_id, plain.pmc_id, plain.doi, plain.arxiv_id) == (
        "",
        "",
        "",
        "",
    )
    pubmed = "https://pubmed.ncbi.nlm.nih.gov/10038437"
    for value in ("10038437", pubmed):
        ids = _ids_of_work(tmp_path, Work(OpenAlexId("W1"), title="t", pubmed_id=value))
        assert ids.pubmed_id == pubmed
    pmc = _ids_of_work(tmp_path, Work(OpenAlexId("W1"), title="t", pmc_id="PMC3167479"))
    assert pmc.pmc_id == "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3167479"
    for arxiv in ("quant-ph/0110004", "2101.00001"):
        ids = _ids_of_work(tmp_path, Work(OpenAlexId("W1"), title="t", arxiv_id=arxiv))
        assert ids.arxiv_id == arxiv


@pytest.mark.parametrize(
    ("doi", "expected"),
    [
        ("10.1/x", "10.1/x"),
        ("HTTPS://DOI.ORG/10.1/x", "10.1/x"),
        ("https://doi.org/10.1/x", "10.1/x"),
        ("http://Doi.Org/10.1/x", "10.1/x"),
        ("dx.doi.org/10.1/x", "dx.doi.org/10.1/x"),
    ],
)
def test_build_links_strips_only_the_doi_org_prefix(
    tmp_path: Path, doi: str, expected: str
) -> None:
    # expects: ids.doi has the doi.org prefix removed, whatever its case or scheme, for
    # an OpenAlex work's DOI and for a DOI crosslink; a "dx.doi.org/" prefix is kept
    work = Work(OpenAlexId("W50"), title="Prefixed", year=2020, doi=doi)
    index = index_store.build_index([work], CorpusHash("h"), tmp_path / "idx")
    entries = [
        BibEntry(_eid("p1", KEY_A), "raw", (), ()),
        BibEntry(_eid("p1", KEY_B), "raw", (), ()),
    ]
    results = [
        _ok(entries[0].entry_id, WorkKey(KeyScheme.OPENALEX, "W50")),
        _ok(entries[1].entry_id, WorkKey(KeyScheme.DOI, doi)),
    ]
    rows = export.build_links(entries, results, index)
    assert [r.ids.doi for r in rows] == [expected, expected]


def test_build_links_rejects_an_openalex_key_missing_from_the_index(
    tmp_path: Path,
) -> None:
    # expects: CheckError when an OK result names an OpenAlex work that the index does
    # not contain
    entry = BibEntry(_eid("p1", KEY_A), "raw", (), ())
    results = [_ok(entry.entry_id, WorkKey(KeyScheme.OPENALEX, "W999"))]
    with pytest.raises(CheckError):
        export.build_links([entry], results, _index(tmp_path))


def _two_entries() -> list[BibEntry]:
    return [BibEntry(_eid("p1", k), "raw", (), ()) for k in (KEY_A, KEY_B)]


@pytest.mark.parametrize("case", ["missing", "unknown", "duplicate"])
def test_build_links_rejects_decisions_that_do_not_match_the_entries(
    tmp_path: Path, case: str
) -> None:
    # expects: CheckError naming the problem for an entry without a decision row, a
    # decision row for an unknown entry, and two rows for one entry
    entries = _two_entries()
    first = Decision(entries[0].entry_id, DecisionStatus.NO_MATCH)
    second = Decision(entries[1].entry_id, DecisionStatus.NO_MATCH)
    results = {
        "missing": [first],
        "unknown": [
            first,
            second,
            Decision(_eid("p9", KEY_A), DecisionStatus.NO_MATCH),
        ],
        "duplicate": [first, second, first],
    }[case]
    message = {
        "missing": "no decision",
        "unknown": "unknown entry",
        "duplicate": "two decisions",
    }[case]
    with pytest.raises(CheckError, match=message):
        export.build_links(entries, results, _index(tmp_path))


def test_write_chunk_changes_nothing_but_ids_and_fills_all_six_keys(
    tmp_path: Path,
) -> None:
    # expects: output minus bib_entries[*].ids equals the input; same paper and key
    # order; every entry has exactly the six ids keys, each from its own LinkRow (rows
    # given in reverse file order), "" where no row; a stale ids dict is replaced
    # entirely; pass-through and empty-bib_entries papers identical; parent dir created
    # and holds only the output; non-ASCII text is written as \\uXXXX escapes (astral
    # characters as surrogate pairs) and parses back equal
    papers = _papers()
    papers[0]["metadata"] = {"title": "Ünïcode 中文 \U0001f600"}
    papers[0]["bib_entries"][KEY_B]["ids"] = {"open_alex_id": "stale", "extra_key": "x"}
    chunk = _write_chunk(tmp_path / "in" / "2018" / "c.jsonl", papers)
    before = chunk.read_bytes()
    row_c = UnarxiveIds(open_alex_id="https://openalex.org/W43", doi="10.2000/second")
    row_a = UnarxiveIds(open_alex_id="https://openalex.org/W42", pmc_id="PMC1")
    # Rows for KEY_C then KEY_A (reverse file order); KEY_B has no row.
    links = [
        LinkRow(_eid("astro-ph_0601001", KEY_C), row_c),
        LinkRow(_eid("1809.10617", KEY_A), row_a),
    ]
    out = tmp_path / "out" / "2018" / "c.jsonl"
    export.write_chunk(chunk, links, out)

    raw = out.read_bytes()
    assert raw.isascii()
    assert b"\\u00dc" in raw
    assert b"\\ud83d\\ude00" in raw
    got = _read_chunk(out)
    assert chunk.read_bytes() == before
    assert list(out.parent.iterdir()) == [out]
    assert [p["paper_id"] for p in got] == [p["paper_id"] for p in papers]
    expected = {link.entry_id: dataclasses.asdict(link.ids) for link in links}
    stripped: list[dict[str, Any]] = []
    for paper in got:
        entries = paper.get("bib_entries")
        if entries is None:
            stripped.append(paper)
            continue
        for key, entry in entries.items():
            assert set(entry["ids"]) == IDS_KEYS
            assert entry["ids"] == expected.get(
                _eid(paper["paper_id"], key), dict.fromkeys(IDS_KEYS, "")
            )
        stripped.append(
            {
                **paper,
                "bib_entries": {
                    k: {f: v for f, v in e.items() if f != "ids"}
                    for k, e in entries.items()
                },
            }
        )
    expected_input = copy.deepcopy(papers)
    del expected_input[0]["bib_entries"][KEY_B]["ids"]
    for paper in expected_input:
        for entry in paper.get("bib_entries", {}).values():
            entry.pop("ids", None)
    assert stripped == expected_input
    assert list(got[0]["bib_entries"]) == [KEY_B, KEY_A]
    assert got[1] == papers[1]
    assert got[3] == papers[3]


@pytest.mark.parametrize(
    ("links", "error", "line"),
    [
        ([LinkRow(_eid("no-such-paper", KEY_A), UnarxiveIds())], RecordFormatError, 0),
        ([LinkRow(_eid("1809.10617", KEY_D), UnarxiveIds())], RecordFormatError, 1),
        (
            [LinkRow(_eid("astro-ph_0601001", KEY_D), UnarxiveIds())],
            RecordFormatError,
            3,
        ),
        ([LinkRow(_eid("1809.10617", KEY_A), UnarxiveIds())] * 2, CheckError, None),
    ],
    ids=[
        "unknown-paper",
        "unknown-key-first-paper",
        "unknown-key-third-paper",
        "two-rows-for-one-entry",
    ],
)
def test_write_chunk_rejects_links_that_do_not_fit_the_chunk(
    tmp_path: Path, links: list[LinkRow], error: type[Exception], line: int | None
) -> None:
    # expects: RecordFormatError for a link naming a paper (line 0) or bib key (line of
    # that paper) absent from the chunk, with path == the chunk; CheckError for two rows
    # of one entry; no output file is left behind
    chunk = _write_chunk(tmp_path / "c.jsonl", _papers())
    out = tmp_path / "out" / "c.jsonl"
    with pytest.raises(error) as caught:
        export.write_chunk(chunk, links, out)
    if line is not None:
        assert isinstance(caught.value, RecordFormatError)
        assert caught.value.line == line
        assert caught.value.path == chunk
    assert not out.exists()
    assert not out.parent.exists() or list(out.parent.iterdir()) == []


def test_write_chunk_rejects_unusable_input_without_output(tmp_path: Path) -> None:
    # expects: a NaN number on line 2 gives RecordFormatError with path == chunk and
    # line == 2; a missing input chunk gives ConfigError; neither leaves an output or
    # temp file
    chunk = tmp_path / "c.jsonl"
    chunk.write_text(
        '{"paper_id": "p1"}\n{"paper_id": "p2", "x": NaN}\n', encoding="utf-8"
    )
    out = tmp_path / "out" / "c.jsonl"
    with pytest.raises(RecordFormatError) as caught:
        export.write_chunk(chunk, [], out)
    assert caught.value.path == chunk
    assert caught.value.line == 2
    assert list(out.parent.iterdir()) == []
    with pytest.raises(ConfigError):
        export.write_chunk(tmp_path / "missing.jsonl", [], out)
    assert list(out.parent.iterdir()) == []


@pytest.mark.parametrize(
    "bad",
    [
        LinkRow(_eid("no-such-paper", KEY_A), UnarxiveIds()),
        LinkRow(_eid("1809.10619", KEY_D), UnarxiveIds()),
    ],
    ids=["unknown-paper", "unused-row-found-after-streaming-all-papers"],
)
def test_write_chunk_failure_leaves_an_existing_output_untouched(
    tmp_path: Path, bad: LinkRow
) -> None:
    # expects: when write_chunk raises, also late after all papers were streamed, an
    # already existing output file is byte-identical and no other file appears next to
    # it
    chunk = _write_chunk(tmp_path / "c.jsonl", _papers())
    out = tmp_path / "out" / "c.jsonl"
    out.parent.mkdir()
    out.write_bytes(b"previous output\n")
    good = LinkRow(_eid("1809.10617", KEY_A), UnarxiveIds(doi="10.1/x"))
    with pytest.raises(RecordFormatError):
        export.write_chunk(chunk, [good, bad], out)
    assert out.read_bytes() == b"previous output\n"
    assert list(out.parent.iterdir()) == [out]


def test_prep_match_export_pipeline_fills_ids_for_the_entries_prep_produced(
    tmp_path: Path,
) -> None:
    # expects: prepare_chunk -> build_links -> write_chunk gives, per bib key, the ids
    # dict equal to asdict of that entry's LinkRow, with the last entry linked and
    # others empty
    chunk = _write_chunk(tmp_path / "in" / "c.jsonl", _papers())
    entries = prep.prepare_chunk(chunk)
    hit = entries[2].entry_id  # last entry of the chunk, not the first
    results = [
        _ok(e.entry_id, WorkKey(KeyScheme.OPENALEX, "W42"))
        if e.entry_id == hit
        else Decision(e.entry_id, DecisionStatus.NO_MATCH)
        for e in entries
    ]
    rows = export.build_links(entries, results, _index(tmp_path))
    out = tmp_path / "out" / "c.jsonl"
    export.write_chunk(chunk, rows, out)

    by_entry = {r.entry_id: dataclasses.asdict(r.ids) for r in rows}
    got: dict[EntryId, dict[str, str]] = {}
    for paper in _read_chunk(out):
        for key, entry in paper.get("bib_entries", {}).items():
            got[_eid(paper["paper_id"], key)] = entry["ids"]
    assert got == by_entry
    assert got[hit]["open_alex_id"] == "https://openalex.org/W42"
    assert all(v == "" for e, ids in got.items() if e != hit for v in ids.values())
