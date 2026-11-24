"""Smoke tests of the tool ``tools/openalex-subset/BuildOpenAlexSubset.py``.

The tool is loaded by path because nothing may import a tool by name. The
tests check that it still runs on a tiny fake corpus; OpenAlex access is
replaced by a fake client and a scripted transport, so there is no network.
"""

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from builders import entry_id
from citematch.core.contracts import (
    ConfigError,
    Extraction,
    GoldLabel,
    KeyScheme,
    OpenAlexId,
    VersionClass,
    Work,
    WorkKey,
)
from golden import load_script

tool = load_script("tools", "openalex-subset/BuildOpenAlexSubset")

GOLD = Work(OpenAlexId("W1"), "Deep nets", ("Ann Lee",), "V", 2020,
            "10.1/gold", "arXiv:1809.10617v2")
VERSION = Work(OpenAlexId("W2"), "Deep nets journal", ("Ann Lee",), "J", 2021,
               "https://doi.org/10.1/JOURNAL")
SEARCH_HIT = Work(OpenAlexId("W3"), "Deep nets survey", ("Bo Kim",), None, 2018)
SAME_AUTHOR = Work(OpenAlexId("W4"), "Other topic", ("Ann Lee",), None, 2021,
                   "https://doi.org/10.1/OTHER")
FILLERS = [
    Work(OpenAlexId(f"W{n}"), f"Filler {n}", ("Zed Nye",), None, 2019)
    for n in range(10, 60)
]


class FakeClient:
    """An in-memory OpenAlex: counts one call per method call, no network."""

    def __init__(self) -> None:
        self.works = [GOLD, VERSION, SEARCH_HIT, SAME_AUTHOR, *FILLERS]
        self.author_ids: dict[str, str] = {"W1": "A1", "W2": "A1", "W4": "A1"}
        self.author_queries: list[object] = []
        self.author_years: list[tuple[int, int] | None] = []
        self.title_queries: list[str] = []
        self._calls = 0

    @property
    def api_calls(self) -> int:
        return self._calls

    def get_works(self, keys: Sequence[WorkKey]) -> Sequence[Work]:
        self._calls += 1
        found = []
        for work in self.works:
            doi = (work.doi or "").removeprefix("https://doi.org/").lower() or None
            for key in keys:
                if (
                    (key.scheme == KeyScheme.OPENALEX and key.value == work.work_id)
                    or (key.scheme == KeyScheme.DOI and key.value.lower() == doi)
                    or (key.scheme == KeyScheme.ARXIV and key.value == work.arxiv_id)
                ):
                    found.append(work)
                    break
        return found

    def get_first_author_id(self, work: Work) -> str | None:
        return self.author_ids.get(work.work_id)

    def search_title(self, title: str, limit: int) -> Sequence[Work]:
        self._calls += 1
        self.title_queries.append(title)
        words = set(title.lower().split())
        scored = [
            (len(words & set((w.title or "").lower().split())), w) for w in self.works
        ]
        hits = [w for score, w in sorted(scored, key=lambda p: -p[0]) if score > 0]
        return hits[:limit]

    def search_first_author(
        self, author: object, years: tuple[int, int] | None, limit: int
    ) -> Sequence[Work]:
        self._calls += 1
        self.author_queries.append(author)
        self.author_years.append(years)
        ref_id = author.author_id
        name = author.name
        hits = [
            w
            for w in self.works
            if (
                w.work_id in self.author_ids
                and self.author_ids[w.work_id] == ref_id
            )
            or (ref_id is None and w.authors and w.authors[0] == name)
        ]
        hits = [
            w
            for w in hits
            if years is None or (w.year is not None and years[0] <= w.year <= years[1])
        ]
        return hits[:limit]

    def sample_random(self, seed: int, count: int) -> Sequence[Work]:
        self._calls += 1
        return random.Random(seed).sample(self.works, min(count, len(self.works)))


def _inputs() -> tuple[
    list[GoldLabel], list[VersionClass], list[Extraction]
]:
    gold_key = WorkKey(KeyScheme.OPENALEX, "W1")
    labels = [
        GoldLabel(entry_id(0), gold_key),
        GoldLabel(entry_id(1), WorkKey(KeyScheme.DOI, "10.9/unknown")),
    ]
    classes = [VersionClass(gold_key, (WorkKey(KeyScheme.DOI, "10.1/journal"),))]
    extractions = [Extraction(entry_id(0), title="Deep nets", year=2020)]
    return labels, classes, extractions


def _build(
    tmp_path: Path, name: str = "out", client: FakeClient | None = None, **config: float
) -> tuple[object, FakeClient, Path, Path]:
    client = client or FakeClient()
    out = tmp_path / name
    out.mkdir()
    openalex, manifest = out / "works.jsonl", out / "manifest.json"
    labels, classes, extractions = _inputs()
    subset_config = tool.OpenAlexSubsetConfig(random_ratio=1.0, **config)
    artifacts = tool.build_openalex_subset(
        labels, classes, extractions, client, subset_config, openalex, manifest
    )
    return artifacts, client, openalex, manifest


def _manifest(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_build_is_deterministic(tmp_path: Path) -> None:
    # expects: byte-identical works file; manifest equal except api_calls
    _, _, snap_a, man_a = _build(tmp_path, "a")
    _, _, snap_b, man_b = _build(tmp_path, "b")
    assert snap_a.read_bytes() == snap_b.read_bytes()
    first, second = _manifest(man_a), _manifest(man_b)
    first.pop("api_calls")
    second.pop("api_calls")
    assert first == second


def test_config_rejects_invalid_values() -> None:
    # expects: ConfigError for sizes below their minimum
    with pytest.raises(ConfigError):
        tool.OpenAlexSubsetConfig(search_top=0)
    with pytest.raises(ConfigError):
        tool.OpenAlexSubsetConfig(random_ratio=-1.0)
    with pytest.raises(ConfigError):
        tool.OpenAlexSubsetConfig(max_api_calls=0)


# ---- HttpOpenAlexClient with a fake transport (no network) ----

SECRET = "sekrit-key-123"
RECORD = {
    "id": "https://openalex.org/W7",
    "title": "A title",
    "publication_year": 2020,
    "doi": "https://doi.org/10.48550/arXiv.1809.10617",
    "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/55"},
    "authorships": [
        {"author": {"id": "https://openalex.org/A9", "display_name": "Ann Lee"}}
    ],
    "primary_location": {"source": {"display_name": "Venue"}},
    "cited_by_count": 3,
}


Answer = tuple[int, dict[str, str]] | tuple[int, dict[str, str], bytes] | Exception


class Transport:
    """A scripted transport: answers from a list, records every URL.

    An item is ``(status, headers)``, ``(status, headers, body)`` or an
    exception to raise; once the list is empty it answers 200 with RECORD.
    """

    def __init__(self, *answers: Answer) -> None:
        self.answers = list(answers)
        self.urls: list[str] = []

    def __call__(self, url: str) -> Any:
        self.urls.append(url)
        answer = self.answers.pop(0) if self.answers else (200, {})
        if isinstance(answer, Exception):
            raise answer
        status, headers = answer[0], answer[1]
        if len(answer) == 3:
            return tool.HttpResponse(status, headers, answer[2])
        body = json.dumps({"results": [RECORD]}).encode() if status == 200 else b""
        return tool.HttpResponse(status, headers, body)


def _http(
    tmp_path: Path, transport: Transport, sleeps: list[float] | None = None
) -> Any:
    waits = sleeps if sleeps is not None else []
    return tool.HttpOpenAlexClient(
        tmp_path / "cache",
        max_retries=2,
        fetch=transport,
        sleep=waits.append,
        environ={"OPENALEX_API_KEY": SECRET, "OPENALEX_MAILTO": "a@b.c"},
    )


def test_http_client_parses_a_record_and_remembers_the_author(tmp_path: Path) -> None:
    # expects: short ids, arXiv id from DOI, bare pubmed id, author id
    client = _http(tmp_path, Transport())
    [work] = client.search_title("A title", 5)
    assert work.work_id == "W7" and work.year == 2020 and work.venue == "Venue"
    assert work.arxiv_id == "1809.10617" and work.pubmed_id == "55"
    assert client.get_first_author_id(work) == "A9"
