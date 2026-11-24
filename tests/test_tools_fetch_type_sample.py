"""Tests for ``tools/dataset/FetchTypeSample.py`` with a fake OpenAlex API."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import pytest
from citematch.core.contracts import CheckError, CorpusHash, OpenAlexId, Work
from citematch.storage import index_store
from golden import load_script

TYPES = (
    "article|review|letter",
    "preprint",
    "book|book-chapter",
    "dissertation",
    "report|standard",
    "dataset|software",
)


def _field(field_id: str) -> dict[str, object]:
    field_url = f"https://openalex.org/fields/{field_id}"
    return {"field": {"id": field_url, "display_name": "F"}}


class FakeApi:
    """Answer field lookups and seeded samples without any network access."""

    def __init__(self) -> None:
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        filters = dict(part.split(":", 1) for part in query["filter"].split(","))
        if "openalex_id" in filters:
            ids = filters["openalex_id"].split("|")
            # Three quarters of the gold works are physics, one quarter is
            # computer science.
            found: list[dict[str, object]] = [
                {
                    "id": f"https://openalex.org/{i}",
                    "primary_topic": _field("17" if int(i[2:]) % 4 == 0 else "31"),
                }
                for i in ids
            ]
            return json.dumps({"results": found}).encode()
        type_index = TYPES.index(filters["type"])
        field_id = filters["primary_topic.field.id"]
        source_type = filters.get("primary_location.source.type", "repository")
        start = (int(query["page"]) - 1) * int(query["per_page"])
        count = max(0, min(int(query["per_page"]), int(query["sample"]) - start))
        results: list[dict[str, object]] = []
        for i in range(start, start + count):
            work_id = f"W{type_index}{query['seed']}{field_id}{i:05d}"
            work_type = filters["type"].split("|")[0]
            # Every third preprint carries a journal DOI, i.e. has a twin.
            doi = (
                "https://doi.org/10.1000/x"
                if work_type == "preprint" and i % 3 == 0
                else None
            )
            results.append(
                {
                    "id": f"https://openalex.org/{work_id}",
                    "doi": doi,
                    "type": work_type,
                    "cited_by_count": 1,
                    "primary_location": {"source": {"type": source_type}},
                    "locations": [{"source": {"type": source_type}}],
                    "primary_topic": _field(field_id),
                }
            )
        return json.dumps({"results": results}).encode()


def _labels(tmp_path: Path) -> Path:
    path = tmp_path / "labels.jsonl"
    rows = [
        {"entry_id": f"e{n}", "work_id": {"scheme": "openalex", "value": f"W9{n}"}}
        for n in range(120)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _is_present(work_id: OpenAlexId) -> bool:
    # Articles are all present; works of other types only one in ten.
    return work_id.startswith("W0") or int(work_id[-5:]) % 10 == 0


def test_run_samples_every_class_with_field_mix_and_extra_rounds(
    tmp_path: Path,
) -> None:
    # expects: classes are split by the silver field mix, preprints with a twin
    # are dropped, and only classes short of twice the target get extra seeds.
    tool = load_script("tools", "dataset/FetchTypeSample")
    out = tmp_path / "out"
    counts = tool.run([_labels(tmp_path)], out, FakeApi(), _is_present)
    mix = json.loads((out / "field_mix.json").read_text(encoding="utf-8"))
    assert mix["fields"]["31"]["share"] == 0.75
    journal = counts[tool.SampleClass.JOURNAL]
    assert journal.seeds == (42,)
    assert journal.present == journal.fetched == 4 * 1042
    thesis = counts[tool.SampleClass.THESIS]
    assert thesis.seeds == (42, 43, 44, 45)
    assert thesis.shortfall > 0
    preprint = counts[tool.SampleClass.ARXIV_PREPRINT]
    assert preprint.twin_dropped > 0
    assert preprint.eligible + preprint.twin_dropped == preprint.fetched
    rows = (out / "selected" / "conference.jsonl").read_text(encoding="utf-8")
    assert all(
        json.loads(line)["source_type"] == "conference" for line in rows.splitlines()
    )


def test_second_run_replays_the_cache_offline(tmp_path: Path) -> None:
    # expects: a second run reads every response from the cache, sends no
    # request and writes byte-identical outputs.
    tool = load_script("tools", "dataset/FetchTypeSample")
    labels = _labels(tmp_path)
    out = tmp_path / "out"
    tool.run([labels], out, FakeApi(), _is_present)
    first = (out / "selected" / "report.jsonl").read_bytes()
    tool.run([labels], out, tool.refuse_fetch, _is_present)
    assert (out / "selected" / "report.jsonl").read_bytes() == first
    with pytest.raises(CheckError):
        tool.run([labels], tmp_path / "empty", tool.refuse_fetch, _is_present)


def test_fetcher_keeps_the_key_out_of_urls_and_repr(tmp_path: Path) -> None:
    # expects: the request list holds no key and the fetcher redacts it.
    tool = load_script("tools", "dataset/FetchTypeSample")
    out = tmp_path / "out"
    tool.run([_labels(tmp_path)], out, FakeApi(), _is_present)
    assert "api_key" not in (out / "requests.jsonl").read_text(encoding="utf-8")
    assert "secret-value" not in repr(tool.UrllibFetcher("secret-value"))


def test_presence_check_reads_the_local_index(tmp_path: Path) -> None:
    # expects: the presence check finds an indexed work and misses another.
    tool = load_script("tools", "dataset/FetchTypeSample")
    index_dir = tmp_path / "index"
    index_store.build_index(
        [Work(OpenAlexId("W1"), title="A title")], CorpusHash("h1"), index_dir
    )
    is_present = tool.open_presence_check(index_dir)
    assert is_present(OpenAlexId("W1"))
    assert not is_present(OpenAlexId("W2"))
