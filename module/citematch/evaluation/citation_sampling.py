"""Sample entries of citing papers and build the blinded hand-check sheet.

Hand tools only. The choices are keyed by a seed and the entry ids, so they
do not depend on the order of the input. ``get_entry_weight`` gives the
Horvitz-Thompson weight of an entry: the number of references of its paper
divided by the number of its entries that were looked at.

The module follows the import rules for package code: it imports ``core``
only.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from citematch.core.contracts import ConfigError, EntryId, InvariantError


@dataclass(frozen=True)
class SampledEntry:
    """One reference string of a sampled paper.

    Attributes
    ----------
    entry_id:
        The identifier of the entry (see ``EntryId``).
    paper_id:
        The identifier of the citing paper; the unit of the bootstrap.
    raw:
        The raw reference string.
    discipline:
        The discipline of the citing paper, or ``None`` if its metadata has
        none.
    weight:
        The Horvitz-Thompson weight: references of the paper divided by the
        number of its entries that were looked at.
    """

    entry_id: EntryId
    paper_id: str
    raw: str
    discipline: str | None
    weight: float


def _keyed_rank(seed: int, name: str) -> bytes:
    """Return a seeded pseudo-random rank of ``name``, independent of order."""
    key = seed.to_bytes(8, "big", signed=True)
    return hashlib.blake2b(name.encode(), key=key, digest_size=16).digest()


def select_refs_per_paper(
    entry_ids: Sequence[EntryId], limit: int, seed: int
) -> list[EntryId]:
    """Choose at most ``limit`` of the entries of one paper, reproducibly.

    The choice depends on the seed and the entry ids only, not on their
    order. The result keeps the order of ``entry_ids``.
    """
    if limit < 1:
        raise ConfigError("the number of entries per paper must be at least 1")
    ranked = sorted(entry_ids, key=lambda e: _keyed_rank(seed, e))
    chosen = set(ranked[:limit])
    return [e for e in entry_ids if e in chosen]


def get_entry_weight(n_refs: int, n_used: int) -> float:
    """Return the Horvitz-Thompson weight of an entry of one paper.

    Parameters
    ----------
    n_refs:
        The number of references of the paper.
    n_used:
        The number of its entries that were looked at.

    Raises
    ------
    InvariantError:
        If ``n_used`` is not between 1 and ``n_refs``.
    """
    if not 1 <= n_used <= n_refs:
        raise InvariantError(f"cannot use {n_used} of {n_refs} references")
    return n_refs / n_used


def select_stratified_subsample(
    strata: Mapping[EntryId, str], per_stratum: int, seed: int
) -> list[EntryId]:
    """Choose at most ``per_stratum`` entries from each stratum, reproducibly.

    Parameters
    ----------
    strata:
        The stratum (the predicted class) of each entry.
    per_stratum:
        The number of entries to draw from each stratum; a smaller stratum is
        taken whole.
    seed:
        The seed of the keyed ranking, so that the draw does not depend on
        the order of ``strata``.

    Returns
    -------
    list[EntryId]
        The chosen entries, sorted by entry id.
    """
    if per_stratum < 1:
        raise ConfigError("the subsample size per stratum must be at least 1")
    groups: dict[str, list[EntryId]] = defaultdict(list)
    for entry_id, stratum in strata.items():
        groups[stratum].append(entry_id)
    chosen: list[EntryId] = []
    for stratum in sorted(groups):
        ranked = sorted(groups[stratum], key=lambda e: _keyed_rank(seed, e))
        chosen.extend(ranked[:per_stratum])
    return sorted(chosen)


@dataclass(frozen=True)
class SheetRow:
    """One row of the blinded hand-check sheet and its key.

    Attributes
    ----------
    item:
        The number of the row on the sheet; the order is pseudo-random.
    entry_id:
        The entry the row stands for. It is kept in the key, never on the
        sheet.
    raw:
        The raw reference string shown to the person who checks.
    """

    item: int
    entry_id: EntryId
    raw: str


def build_handcheck_rows(entries: Iterable[SampledEntry], seed: int) -> list[SheetRow]:
    """Number the entries in a pseudo-random order for a blinded sheet.

    The sheet shows the raw string only. The predicted class, the model
    answer and the paper are left out, so that the person who checks is not
    steered. The order does not reveal the stratum either.
    """
    ordered = sorted(entries, key=lambda e: _keyed_rank(seed, e.entry_id))
    return [
        SheetRow(item=i, entry_id=e.entry_id, raw=e.raw)
        for i, e in enumerate(ordered, start=1)
    ]
