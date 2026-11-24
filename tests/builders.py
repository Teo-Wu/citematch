"""Small builders for the records that the contract tests need."""

from pathlib import Path

from citematch.core.config import ExtractParams, PipelineConfig
from citematch.core.contracts import (
    BibEntry,
    EntryId,
    Extraction,
    LogLevel,
    OpenAlexId,
    Work,
)

BIB_KEY = "0123456789abcdef0123456789abcdef01234567"


def entry_id(n: int) -> EntryId:
    """An entry id of the form ``paper#key``, built without ``make_entry_id``.

    ``n`` must be a single digit so that the paper id keeps the same length.
    """
    assert 0 <= n < 10
    return EntryId(f"1809.1061{n}#{BIB_KEY}")


def bib(n: int, raw: str = "A. Author. A title. 2020.") -> BibEntry:
    """A bibliography entry with the given number and no contained ids or links."""
    return BibEntry(entry_id(n), raw, (), ())


def extraction(n: int, title: str | None = "A title") -> Extraction:
    """A successful extraction for entry ``n``; ``title=None`` means no title."""
    return Extraction(entry_id(n), title=title, year=2020)


def work(n: int, title: str | None = "A title") -> Work:
    """A work with the short id ``W<n>`` and just a title and a year."""
    return Work(OpenAlexId(f"W{n}"), title=title, year=2020)


def config(
    tmp_path: Path,
    max_error_ratio: float = 0.5,
    log_level: LogLevel = LogLevel.DEBUG,
) -> PipelineConfig:
    """A valid pipeline config; only error ratio and log level vary."""
    return PipelineConfig(
        extract=ExtractParams(1, "model", tmp_path / "cache"),
        top_k=5,
        use_resolve_ids=True,
        max_error_ratio=max_error_ratio,
        log_level=log_level,
    )
