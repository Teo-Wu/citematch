"""Work-key helpers that the by-hand tools share."""

from __future__ import annotations

from collections.abc import Iterable

from citematch.core.contracts import KeyScheme, OpenAlexId, WorkKey


def collect_openalex_ids(keys: Iterable[WorkKey]) -> list[OpenAlexId]:
    """Return the distinct OpenAlex ids among ``keys``, in first-seen order.

    Keys of other schemes have no record in the index and are skipped.
    """
    seen: dict[OpenAlexId, None] = {}
    for key in keys:
        if key.scheme is KeyScheme.OPENALEX:
            seen.setdefault(OpenAlexId(key.value), None)
    return list(seen)
