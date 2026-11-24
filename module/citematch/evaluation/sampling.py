"""Deterministic paper sampling and the paper-level development/test split.

Every random choice is a keyed hash of the seed, the purpose of the choice and
the identifier of the item (a paper id). There is no random number generator
with a state, so the outcome for a paper never depends on the order in which
chunks are read or on how many worker processes share the work.

The sampler works in two passes over unarXive-style JSONL chunks, each of
which can run in a separate process. The scan pass reads one chunk and keeps
only the lowest-keyed candidate papers per split; candidates of different
chunks merge by keeping the lowest keys again, so the merged result equals
the result of one scan over all chunks. The write pass copies the selected
paper lines of one chunk, unchanged and in their original order, into one
output chunk per split.

The module depends only on the core and storage packages.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import heapq
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path

from citematch.core.constants import (
    SAMPLE_DEV_SHARE,
    SAMPLE_PURPOSE_SAMPLE,
    SAMPLE_PURPOSE_SPLIT,
)
from citematch.core.contracts import (
    CheckError,
    ConfigError,
    RecordFormatError,
    split_entry_id,
)
from citematch.core.keyed_hash import get_key, get_unit
from citematch.storage.jsonl import open_atomic_text, read_labels
from citematch.storage.records import loads_fast

# A chunk named like ``arXiv_src_2401_001.jsonl`` carries its year and month
# in the name; the first two digits are the two-digit year.
_CHUNK_NAME_YEAR = re.compile(r"^arXiv_src_(\d{2})\d{2}_\d+$")

# The first two-digit year of a chunk name that belongs to the 1900s.
_FIRST_YEAR_IN_1900S = 90


class Split(enum.StrEnum):
    """The two parts of the paper-level split."""

    DEV = "dev"
    TEST = "test"


@dataclasses.dataclass(frozen=True, order=True)
class Candidate:
    """A paper that may enter the sample, ordered by its sampling key.

    Attributes
    ----------
    key:
        The 64-bit sampling key of the paper; lower keys are chosen first.
    paper_id:
        The ``paper_id`` of the paper. It breaks ties between equal keys.
    """

    key: int
    paper_id: str


@dataclasses.dataclass(frozen=True)
class ChunkScan:
    """The outcome of scanning one input chunk.

    Attributes
    ----------
    sha256:
        The hash of the bytes of the chunk, as a hexadecimal text.
    paper_count:
        The number of papers in the chunk.
    excluded_count:
        The number of papers that were left out because they are on the
        exclusion list.
    no_entries_count:
        The number of papers without bib entries, which are never sampled so
        that they do not use up sample slots.
    candidates:
        For each split, the lowest-keyed candidates of the chunk in
        ascending order, at most the quota of that split.
    """

    sha256: str
    paper_count: int
    excluded_count: int
    no_entries_count: int
    candidates: Mapping[Split, tuple[Candidate, ...]]


def get_split(seed: int, paper_id: str, dev_share: float = SAMPLE_DEV_SHARE) -> Split:
    """Return the split a paper belongs to.

    The decision depends on the seed and the paper id only, so a paper stays
    in its split however many papers are sampled and which chunks are read.
    """
    if get_unit(seed, SAMPLE_PURPOSE_SPLIT, paper_id) < dev_share:
        return Split.DEV
    return Split.TEST


def get_quotas(
    paper_count: int, dev_share: float = SAMPLE_DEV_SHARE
) -> dict[Split, int]:
    """Divide the number of papers to sample between the two splits.

    The development quota is the rounded share; the test split gets the rest,
    so the quotas always add up to ``paper_count``.

    Raises
    ------
    ConfigError:
        If the paper count is negative or the share is outside ``[0, 1]``.
    """
    if paper_count < 0 or not 0.0 <= dev_share <= 1.0:
        raise ConfigError(f"invalid sample size {paper_count} or share {dev_share}")
    dev = round(paper_count * dev_share)
    return {Split.DEV: dev, Split.TEST: paper_count - dev}


def get_chunk_year(path: Path) -> str:
    """Return the year directory under which a chunk is written.

    The name of the parent directory is used if it is a four-digit year, as
    in the layout ``<in_dir>/<year>/<chunk>.jsonl``. Otherwise the year is
    read from a chunk name such as ``arXiv_src_2401_001.jsonl``.

    Raises
    ------
    ConfigError:
        If neither the directory nor the file name gives a year.
    """
    if re.fullmatch(r"\d{4}", path.parent.name):
        return path.parent.name
    match = _CHUNK_NAME_YEAR.match(path.stem)
    if match is None:
        raise ConfigError(
            f"cannot tell the year of {path}: put it in a <year>/ directory "
            "or name it arXiv_src_<YYMM>_<NNN>.jsonl"
        )
    short = int(match.group(1))
    return str((1900 if short >= _FIRST_YEAR_IN_1900S else 2000) + short)


def read_excluded_papers(label_files: Iterable[Path]) -> frozenset[str]:
    """Return the ids of all papers that have a gold label in any file.

    Papers of the existing development and test sets must not be sampled
    again, so the new sets stay disjoint from them.
    """
    papers: set[str] = set()
    for path in label_files:
        for label in read_labels(path):
            papers.add(split_entry_id(label.entry_id)[0])
    return frozenset(papers)


def _read_paper(path: Path, line_no: int, line: bytes) -> tuple[str, bool]:
    """Return the paper id of a chunk line and whether it has bib entries.

    A paper has bib entries if its ``bib_entries`` value is a non-empty
    dictionary. Raises a format error for a line without a paper id.
    """
    try:
        record = loads_fast(line)
    except ValueError as error:
        raise RecordFormatError(path, line_no, f"invalid JSON: {error}") from error
    paper_id = record.get("paper_id") if isinstance(record, dict) else None
    if not isinstance(paper_id, str) or not paper_id:
        raise RecordFormatError(path, line_no, "missing or empty paper_id")
    entries = record.get("bib_entries") if isinstance(record, dict) else None
    return paper_id, bool(entries)


def scan_chunk(
    path: Path,
    seed: int,
    quotas: Mapping[Split, int],
    excluded: Collection[str],
    dev_share: float = SAMPLE_DEV_SHARE,
) -> ChunkScan:
    """Read one chunk and return its lowest-keyed candidates per split.

    Parameters
    ----------
    path:
        The input chunk, one paper per JSON line.
    seed:
        The seed of all keyed choices.
    quotas:
        How many papers each split needs; no more candidates are kept.
    excluded:
        Paper ids that must not be sampled.
    dev_share:
        The share of papers that fall into the development split.

    Raises
    ------
    RecordFormatError:
        If a line is not a JSON object with a ``paper_id``, or the chunk
        holds the same paper twice.
    """
    digest = hashlib.sha256()
    seen: set[str] = set()
    excluded_count = 0
    no_entries_count = 0
    pools: dict[Split, list[Candidate]] = {split: [] for split in Split}
    with path.open("rb") as stream:
        for line_no, line in enumerate(stream, start=1):
            digest.update(line)
            if not line.strip():
                continue
            paper_id, has_entries = _read_paper(path, line_no, line)
            if paper_id in seen:
                raise RecordFormatError(path, line_no, f"repeated paper {paper_id}")
            seen.add(paper_id)
            if not has_entries:
                no_entries_count += 1
                continue
            if paper_id in excluded:
                excluded_count += 1
                continue
            split = get_split(seed, paper_id, dev_share)
            key = get_key(seed, SAMPLE_PURPOSE_SAMPLE, paper_id)
            pools[split].append(Candidate(key, paper_id))
    return ChunkScan(
        sha256=digest.hexdigest(),
        paper_count=len(seen),
        excluded_count=excluded_count,
        no_entries_count=no_entries_count,
        candidates={
            split: tuple(heapq.nsmallest(quotas[split], pool))
            for split, pool in pools.items()
        },
    )


def merge_candidates(
    scans: Iterable[Mapping[Split, Sequence[Candidate]]],
    quotas: Mapping[Split, int],
) -> dict[Split, tuple[Candidate, ...]]:
    """Merge the candidates of several chunks into the final selection.

    For each split the lowest-keyed candidates win, up to the quota. The
    result does not depend on the order of the scans.

    Raises
    ------
    CheckError:
        If the same paper id occurs in two chunks, which would make the
        selection ambiguous.
    """
    merged: dict[Split, list[Candidate]] = {split: [] for split in Split}
    for scan in scans:
        for split, candidates in scan.items():
            merged[split].extend(candidates)
    result: dict[Split, tuple[Candidate, ...]] = {}
    for split, pool in merged.items():
        chosen = heapq.nsmallest(quotas[split], pool)
        ids = [candidate.paper_id for candidate in chosen]
        if len(set(ids)) != len(ids):
            raise CheckError(f"a paper occurs in more than one chunk ({split})")
        result[split] = tuple(chosen)
    return result


def write_selection(
    path: Path, out_dir: Path, selected: Mapping[Split, frozenset[str]]
) -> dict[Split, str]:
    """Copy the selected papers of one chunk into one file per split.

    The lines are copied byte for byte, in the order of the input chunk, to
    ``<out_dir>/<split>/<year>/<chunk>.jsonl``. A file is written for every
    split, even if it stays empty, so the layout is the same for every run.
    Each file replaces its predecessor atomically.

    Returns
    -------
    dict[Split, str]:
        The SHA-256 hash of each written file, as a hexadecimal text.
    """
    year = get_chunk_year(path)
    lines: dict[Split, list[str]] = {split: [] for split in Split}
    with path.open("r", encoding="utf-8", newline="") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            paper_id, _ = _read_paper(path, line_no, line.encode("utf-8"))
            for split, ids in selected.items():
                if paper_id in ids:
                    lines[split].append(line if line.endswith("\n") else line + "\n")
    hashes: dict[Split, str] = {}
    for split, split_lines in lines.items():
        target = out_dir / split.value / year / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(split_lines)
        with open_atomic_text(target) as out:
            out.write(text)
        hashes[split] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return hashes
