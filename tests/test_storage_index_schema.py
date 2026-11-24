"""Contract tests for the index fields and the schema of ``storage/index_store.py``.

The function is the single source of the text logic of the index: it returns
exactly the values the Tantivy document of a work receives, as plain JSON, so
that another tool can load them without repeating that logic. The tests keep a
frozen copy of the earlier document builder and require equal documents.
``describe_schema`` lets another tool rebuild the exact Tantivy schema; it is
built from the same field definitions as ``build_index``.
"""

import json
from pathlib import Path

import pytest
import tantivy
from citematch.core.constants import RECORD_FIELD, SCHEMA_FILE, SCHEMA_TAG
from citematch.core.contracts import CorpusHash, OpenAlexId, Work
from citematch.core.text import normalise_title
from citematch.storage import index_store
from citematch.storage.records import work_to_dict
from metadata_helpers import meta_work

WORKS = [
    meta_work(1, "Lattice quantum chromodynamics"),
    meta_work(2, None, authors=None, venue=None, year=None),
    meta_work(3, "Über die Größe: Ångström-Effekte", ("Müller", "Łukasiewicz")),
    meta_work(4, "!!!", authors=("",), venue="---"),
    meta_work(5, "Many authors", tuple(f"Author{i} Name{i}" for i in range(60))),
    Work(
        OpenAlexId("W6"),
        title="Full record",
        authors=("Ada Lovelace",),
        venue="Annals",
        year=1843,
        doi="10.1000/ABC",
        arxiv_id="Hep-Th/9901001",
        pubmed_id="1",
        pmc_id="PMC2",
        cited_by_count=7,
    ),
]


def _legacy_document(work: Work) -> tantivy.Document:
    """The document as the builder made it before the fields were extracted."""
    index_words = index_store.tokenise_for_index
    document = tantivy.Document()
    document.add_text("work_id", work.work_id)
    if work.title is not None:
        document.add_text("title_tokens", " ".join(index_words(work.title)))
        if key := normalise_title(work.title):
            document.add_text("title_key", key)
    if work.doi is not None:
        document.add_text("doi", work.doi.lower())
    if work.arxiv_id is not None:
        document.add_text("arxiv_id", work.arxiv_id.lower())
    if work.year is not None:
        document.add_integer("year", work.year)
    record = json.dumps(work_to_dict(work), ensure_ascii=False)
    document.add_bytes(RECORD_FIELD, record.encode("utf-8"))
    return document


@pytest.mark.parametrize("work", WORKS, ids=lambda w: w.work_id)
def test_fields_match_the_document_and_the_work_record(work: Work) -> None:
    # expects: the mapping survives a JSON round trip and holds only lists of str
    # or int; the document built from it equals the earlier builder's document;
    # the record field is the one JSON text of the work
    fields = index_store.get_index_fields(work)
    assert json.loads(json.dumps(fields, ensure_ascii=False)) == fields
    assert all(isinstance(x, (str, int)) for v in fields.values() for x in v)
    assert index_store._to_document(work).to_dict() == _legacy_document(work).to_dict()
    record = fields[RECORD_FIELD]
    assert len(record) == 1 and isinstance(record[0], str)
    assert json.loads(record[0]) == json.loads(json.dumps(work_to_dict(work)))


def test_year_stays_an_integer_and_missing_values_are_absent() -> None:
    # expects: year is an int; a work without title and year has no such keys
    assert index_store.get_index_fields(WORKS[0])["year"] == [2019]
    bare = index_store.get_index_fields(WORKS[1])
    assert "title_tokens" not in bare and "year" not in bare
    assert bare["work_id"] == ["W2"]


_TYPES = {"text": "text", "integer": "i64", "bytes": "bytes"}


def _built_fields(tmp_path: Path) -> list[dict[str, object]]:
    index_store.build_index([meta_work(1, "a b")], CorpusHash("h"), tmp_path / "i")
    meta = json.loads((tmp_path / "i" / "meta.json").read_text(encoding="utf-8"))
    fields: list[dict[str, object]] = meta["schema"]
    return fields


def test_fields_equal_built_schema(tmp_path: Path) -> None:
    # expects: the described fields equal the built Tantivy schema in names,
    # order, type, stored, fast, indexed, tokenizer and index option
    described = index_store.describe_schema()["fields"]
    built = _built_fields(tmp_path)
    assert isinstance(described, list)
    assert [d["name"] for d in described] == [b["name"] for b in built]
    for d, b in zip(described, built, strict=True):
        options = b["options"]
        assert isinstance(options, dict)
        assert _TYPES[d["type"]] == b["type"]
        assert d["stored"] == options["stored"]
        assert d["fast"] == options["fast"]
        if d["type"] == "text":
            assert d["tokenizer"] == options["indexing"]["tokenizer"]
            assert d["index_option"] == options["indexing"]["record"]
            assert d["indexed"] is True
        else:
            assert d["indexed"] == options["indexed"]
            assert d["tokenizer"] is None
            assert d["index_option"] is None


def test_description_names_analyzers_and_round_trips_through_json(
    tmp_path: Path,
) -> None:
    # expects: every tokenizer a field names has a described analyzer pipeline
    # and the schema tag is included; schema.json holds exactly the description
    description = index_store.describe_schema()
    analyzers = description["analyzers"]
    assert isinstance(analyzers, dict)
    for field in description["fields"]:  # type: ignore[attr-defined]
        if field["tokenizer"] is not None:
            assert field["tokenizer"] in analyzers
    assert description["schema_tag"] == SCHEMA_TAG
    path = index_store.write_schema_description(tmp_path)
    assert path == tmp_path / SCHEMA_FILE
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == index_store.describe_schema()
    assert json.loads(json.dumps(loaded)) == loaded
