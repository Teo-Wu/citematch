"""Helpers for the linking contract tests: a tiny real index and a network guard."""

import socket
from pathlib import Path

import pytest
from citematch.core.contracts import (
    Candidate,
    CorpusHash,
    OpenAlexId,
    TantivyIndex,
    Work,
)
from citematch.storage.index_store import build_index

CORPUS_HASH = CorpusHash("corpus-hash-for-tests")


def titled_work(
    n: int,
    title: str | None,
    doi: str | None = None,
    arxiv_id: str | None = None,
) -> Work:
    """A work with id ``W<n>``, a title, year 2020 and optional identifiers."""
    return Work(
        OpenAlexId(f"W{n}"), title=title, year=2020, doi=doi, arxiv_id=arxiv_id
    )


def make_index(tmp_path: Path, works: list[Work]) -> TantivyIndex:
    """Build a real Tantivy index of ``works`` below ``tmp_path``."""
    return build_index(works, CORPUS_HASH, tmp_path / "index")


def forbid_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any network use fail loudly and hide the API keys from the test."""

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)
    monkeypatch.delenv("SCADS_API_KEY", raising=False)
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)


def work_ids(candidates: tuple[Candidate, ...]) -> list[str]:
    """The work ids of the candidates, in order."""
    return [candidate.work.work_id for candidate in candidates]
