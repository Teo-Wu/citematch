"""Contract tests for ``storage/index_store.py``.

The identifier lookups use the exact stored strings in their plainest form (a
lower-case bare DOI and a bare arXiv id without version).
"""

import json
from pathlib import Path

import pytest
import tantivy
from builders import work
from citematch.core.constants import CORPUS_HASH_FILE
from citematch.core.contracts import (
    Candidate,
    CheckError,
    CorpusHash,
    OpenAlexId,
    TantivyIndex,
    Work,
)
from citematch.core.text import tokenise
from citematch.storage import index_store

HASH = CorpusHash("hash-one")


def _works() -> list[Work]:
    # Five works share the word "graph"; only W1 also has "quantum".
    titles = [
        "quantum graph theory",
        "graph",
        "graph methods",
        "graph tools",
        "graph notes",
    ]
    return [work(i + 1, title=t) for i, t in enumerate(titles)]


def _rich_work() -> Work:
    return Work(
        OpenAlexId("W42"),
        title="A title",
        authors=("A. B", "C. D"),
        venue="Journal",
        year=2001,
        doi="10.1000/xyz",
        arxiv_id="1809.10617",
        cited_by_count=7,
    )


def _search(handle: TantivyIndex, query: str, limit: int) -> tuple[Candidate, ...]:
    """Search the folded titles for the words of ``query``."""
    return index_store.search_title_tokens(handle, tokenise(query), limit)


def _ids(hits: tuple[Candidate, ...]) -> set[str]:
    return {h.work.work_id for h in hits}


def test_built_index_finds_works_by_id_and_loads_back_equal(tmp_path: Path) -> None:
    # expects: find_by_work_id returns a Work equal to the indexed one and None for
    # an unknown id; load_index returns a handle with the stored hash that answers
    # like the built one; the schema names an analyzer for each text field
    assert index_store.IDENTIFIER_FIELDS
    assert all(
        d.tokenizer in index_store.ANALYZER_PIPELINES
        for d in index_store.get_field_definitions()
        if d.kind == "text"
    )
    stored = _rich_work()
    built = index_store.build_index([stored, *_works()], HASH, tmp_path / "idx")
    assert built.corpus_hash == HASH
    assert index_store.find_by_work_id(built, OpenAlexId("W42")) == stored
    assert index_store.find_by_work_id(built, OpenAlexId("W999")) is None
    loaded = index_store.load_index(built.path, HASH)
    assert (loaded.path, loaded.corpus_hash) == (built.path, HASH)
    assert index_store.find_by_work_id(loaded, OpenAlexId("W42")) == stored
    assert [h.work for h in _search(loaded, "quantum", 3)] == [_works()[0]]


def test_build_rejects_duplicate_work_ids(tmp_path: Path) -> None:
    # expects: build_index with two works of the same work_id raises CheckError
    with pytest.raises(CheckError):
        index_store.build_index(
            [work(1), work(2), work(1, title="other")], HASH, tmp_path / "idx"
        )


_OLD_TAG = (
    "v4: stamp keyed by corpus_hash; title+authors+venue default analysis; doi and "
    "arxiv id lower-cased; title_tokens whitespace over tokenise(); metadata fields "
    "author_surnames, venue_tokens, year, present_fields"
)


@pytest.mark.parametrize(
    ("stamp", "message"),
    [
        (None, ""),
        ({"corpus_hash": HASH, "schema_tag": "v1: old layout"}, "rebuild"),
        ({"corpus_hash": HASH}, ""),
        ({"corpus_hash": HASH, "schema_tag": _OLD_TAG}, "rebuild"),
        ({"corpus_hash": "hash-two"}, ""),
    ],
    ids=["no_stamp", "old_layout", "no_schema_tag", "previous_tag", "other_corpus"],
)
def test_load_refuses_a_missing_or_stale_stamp(
    tmp_path: Path, stamp: dict[str, str] | None, message: str
) -> None:
    # expects: load_index raises CheckError when the stamp file is gone (a rebuild
    # that crashed), carries another or no schema tag, or names another corpus
    # hash; an outdated schema tag tells the user to rebuild
    built = index_store.build_index(_works(), HASH, tmp_path / "idx")
    stamp_file = built.path / CORPUS_HASH_FILE
    if stamp is None:
        stamp_file.unlink()
    else:
        stamp_file.write_text(json.dumps(stamp), encoding="utf-8")
    with pytest.raises(CheckError, match=message or None):
        index_store.load_index(built.path, HASH)


def test_find_all_by_identifier_returns_the_stored_work_in_numeric_id_order(
    tmp_path: Path,
) -> None:
    # expects: the exact stored DOI and the bare arXiv id each return the stored
    # Work; an old-style arXiv id and a DOI are found in any letter case; works
    # sharing a DOI come back together in numeric id order (W2 before W10);
    # an identifier not in the corpus gives ()
    stored = Work(
        OpenAlexId("W42"), title="x", doi="10.1000/xyz", arxiv_id="1809.10617"
    )
    old = Work(OpenAlexId("W1"), title="x", arxiv_id="HEP-TH/9901001", doi="10.1/ABC")
    shared = [
        Work(OpenAlexId(f"W{n}"), title="s", doi="10.1000/Shared") for n in (2, 10, 3)
    ]
    handle = index_store.build_index([stored, old, *shared], HASH, tmp_path / "idx")
    assert index_store.find_all_by_identifier(handle, "10.1000/xyz") == (stored,)
    assert index_store.find_all_by_identifier(handle, "1809.10617") == (stored,)
    assert index_store.find_all_by_identifier(handle, "hep-th/9901001") == (old,)
    assert index_store.find_all_by_identifier(handle, "10.1/AbC") == (old,)
    found = index_store.find_all_by_identifier(handle, "10.1000/shared")
    assert [w.work_id for w in found] == ["W2", "W3", "W10"]
    assert index_store.find_all_by_identifier(handle, "10.9999/not-in-corpus") == ()


def test_search_returns_scored_hits_best_first_within_limit(tmp_path: Path) -> None:
    # expects: exactly `limit` hits when more match, scores not increasing, each
    # hit a full Work, the work matching more terms first; tied hits are cut at
    # the limit; no match and no tokens give (); a limit below 1 is a ValueError
    handle = index_store.build_index(_works(), HASH, tmp_path / "idx")
    hits = _search(handle, "quantum graph", 3)
    assert len(hits) == 3
    scores = [h.score for h in hits]
    assert all(s is not None for s in scores)
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]
    assert hits[0].work == _works()[0]
    assert _search(handle, "zzzunmatchedzzz", 5) == ()
    assert index_store.search_title_tokens(handle, [], 3) == ()
    for limit in (0, -1):
        with pytest.raises(ValueError):
            _search(handle, "graph", limit)
    twins = [work(n, title="identical title") for n in (1, 2, 3)]
    tied = index_store.build_index(twins, HASH, tmp_path / "tied")
    assert len(_search(tied, "identical title", 2)) == 2


def test_search_matches_the_folded_title_words_only(tmp_path: Path) -> None:
    # expects: a colon title is found by the words around the colon, also when the
    # query holds the colon; "-deep", "work_id:W1" and "NOT" are plain words, not
    # query syntax; accents and case are folded; a word only in authors or venue
    # gives no hit
    assert tokenise("Évolution, des  Étoiles!") == [
        "evolution",
        "des",
        "etoiles",
    ]
    corpus = [
        work(1, title="Deep learning: a survey"),
        work(2, title="work id W1 report"),
        work(3, title="not a drill"),
        work(4, title="deep nets"),
        work(5, title="Évolution"),
        Work(OpenAlexId("W6"), title="Alpha", authors=("Zebra",), venue="Narwhal"),
        work(7, title="Zebra crossing"),
    ]
    handle = index_store.build_index(corpus, HASH, tmp_path / "idx")
    for query in ("deep survey", "Deep learning: a survey", "learning: survey"):
        assert "W1" in _ids(_search(handle, query, 5))
    for query, expected in [("-deep", "W4"), ("work_id:W1", "W2"), ("NOT", "W3")]:
        assert expected in _ids(_search(handle, query, 5))
    assert _ids(index_store.search_title_tokens(handle, ["evolution"], 3)) == {"W5"}
    assert index_store.search_title_tokens(handle, ["narwhal"], 5) == ()
    hits = index_store.search_title_tokens(handle, ["zebra"], 5)
    assert _ids(hits) == {"W7"}
    assert hits[0].score is not None


def test_find_by_title_key_matches_the_whole_normalised_title(tmp_path: Path) -> None:
    # expects: every work whose normalised title equals the key comes back, in
    # numeric id order (W2 before W10); other titles, a part of a title, works
    # without a title, the empty key and an unknown key give no hit
    works = [
        work(10, title="Deep Learning: A Survey"),
        work(2, title="deep learning -- a survey!"),
        work(3, title="Deep learning, a survey of surveys"),
        work(4, title="Deep Learning: A Survey"),
        work(5, title=None),
        work(6, title="!!!"),
        work(7, title=""),
        work(8, title="graph"),
    ]
    handle = index_store.build_index(works, HASH, tmp_path / "idx")
    found = index_store.find_by_title_key(handle, "deep learning a survey")
    assert [w.work_id for w in found] == ["W2", "W4", "W10"]
    assert found[0] == works[1]
    assert index_store.find_by_title_key(handle, "graph") == (works[7],)
    assert index_store.find_by_title_key(handle, "deep learning") == ()
    assert index_store.find_by_title_key(handle, "") == ()
    assert index_store.find_by_title_key(handle, "no such title") == ()


def test_find_by_title_key_cuts_at_the_cap_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # expects: with more works than the cap, the cap many are returned (still in
    # numeric id order) and a warning is logged that names the key and the cap
    monkeypatch.setattr(index_store, "MAX_TITLE_KEY_HITS", 2)
    works = [work(n, title="same title") for n in (1, 2, 3)]
    handle = index_store.build_index(works, HASH, tmp_path / "idx")
    with caplog.at_level("WARNING"):
        found = index_store.find_by_title_key(handle, "same title")
    assert len(found) == 2
    ids = [w.work_id for w in found]
    assert ids == sorted(ids, key=lambda i: int(i[1:]))
    assert "same title" in caplog.text


def test_biblio_fields_are_indexed_raw_and_stored_with_the_work(
    tmp_path: Path,
) -> None:
    # expects: volume, first_page, last_page and issn_l of a work are in the
    # field mapping, searchable as whole strings in the built index and part of
    # the stored work; a work without them has none of the keys
    full = Work(
        OpenAlexId("W5"),
        title="Stabilizer codes",
        volume="54",
        first_page="1862(R)",
        last_page="1868",
        issn_l="2469-9926",
    )
    plain = work(6, title="Other")
    assert all(name not in index_store.get_index_fields(plain) for name in
               index_store.BIBLIO_FIELDS)
    assert index_store.get_index_fields(full)["first_page"] == ["1862"]
    handle = index_store.build_index([full, plain], HASH, tmp_path / "idx")
    opened = index_store._open(handle)
    searcher = opened.searcher()
    for name, value in (("volume", "54"), ("first_page", "1862"),
                        ("last_page", "1868"), ("issn_l", "2469-9926")):
        query = tantivy.Query.term_query(opened.schema, name, value)
        assert len(searcher.search(query, 10).hits) == 1
    assert index_store.find_by_work_id(handle, OpenAlexId("W5")) == full
