"""Build the masked silver set from sampled papers, by hand.

A silver set is a benchmark whose labels were not checked by a person.
Here the label of a bibliography entry is the work that the ``resolve_ids``
step of the pipeline found from an identifier (a DOI or an arXiv id) that
sits in the entry. The entry is then handed to the pipeline with every trace
of that identifier removed, so the pipeline has to find the work from the
rest of the text. This tool builds such a set. It is not part of the
pipeline, and the Snakefile does not call it.

Input: the output directory of ``SamplePapers.py`` (``<split>/<year>/
<chunk>.jsonl`` for the splits ``dev`` and ``test``, which fixes the split of
every paper) and the ``resolved.jsonl`` files that the ``resolve_ids`` step
wrote for the same chunks. Optionally a search index, with which the final
leakage check runs the real ``resolve_ids`` function.

What the tool does, in this order:

1. Label check. An entry counts as labelled if ``resolved.jsonl`` names
   exactly one work for it. An entry that is named twice is ambiguous and is
   dropped. The label source records which identifier of the entry named the
   work (see ``get_label_source``); an entry none of whose identifiers
   matches the work is dropped. An entry may carry several distinct
   identifiers. Each one that is not a DOI or arXiv id of the gold record
   itself must, with ``--index``, name only records of the version class of
   the gold work (see 7); an entry with an identifier of another record is
   dropped as ``ids_different_works``, and one with an identifier that the
   index does not hold, or any further identifier without ``--index``, as
   ``ids_unresolved``. A label never depends on which identifier comes first.
   This also drops a preprint and journal pair whose OpenAlex records share
   no identifier, because the tool cannot verify that the two are one work
   (201 entries of the silver set of 2026-11-04), so the set holds slightly
   fewer entries of that citation form than the sample.
2. Masking. The raw string is masked with the rule of
   ``citematch.evaluation.masking`` and then scrubbed of the residue that
   the rule leaves on purpose (``arXiv:``, ``doi:``, ``e-print``, category
   tags). The structured fields ``contained_arXiv_ids`` and
   ``contained_links`` are written empty, as in the dev207 layout, because
   ``resolve_ids`` reads identifiers from them before it reads the text. An
   entry that is empty after masking, or still shows residue, is dropped.
3. Strata and quotas. Every entry is labelled with the rule axes of
   ``citematch.evaluation.citation_type_rules`` on its original string. The
   stratum is the form and the discipline of the citing paper, and with
   ``--by-target`` also the rule-based target type. Each stratum of each
   split keeps at most ``--per-stratum`` entries, the ones with the lowest
   keyed hash of the seed and the entry id, so the choice does not depend on
   the order of the inputs. There is no resampling and no weighting.
   With ``--by-era`` the era of the citing paper (early up to
   ``SILVER_ERA_LAST_EARLY_YEAR``, recent after it) is a further part of
   the stratum, so the quota applies per era. The era is always written as
   an axis of ``strata.jsonl``, and ``silver_meta.jsonl`` carries the year,
   era, roles, design weights, parse and source of the citing paper where
   the sample records them.
4. Version-aware gold. The gold label is the OpenAlex id of the resolved
   work. All identifiers found in the original string (contained or raw) are
   written to ``silver_meta.jsonl``; after the label check they all name the
   gold work or a record of its version class.
5. Natural negatives. Unlabelled entries without any identifier that carry a
   cue of a work that is probably not in OpenAlex (in preparation, submitted,
   unpublished, private communication) are written as a separate part
   without labels and without masking, because they hold no identifier. Their
   strata rows are marked ``verification: unverified``. Verified negatives
   come from the judges: ``--verified-negatives`` takes the output of
   ``HandStratum.py merge`` and adds its ``ABSENT`` items (class N2) as
   ``negatives/in/<year>/verified.jsonl`` with ``verification: judged``.
   A judged negative that still shows residue is left out and counted as
   ``judged_negative_residue``.
6. Leakage check. The written input files are read back, and no identifier
   may be found in them, neither by the identifier patterns of
   ``resolve_ids`` nor, with ``--index``, by ``resolve_entry`` itself.

7. Version classes. ``version_classes.jsonl`` holds one class per gold work.
   With ``--index`` its members are the other OpenAlex records that carry a
   DOI or arXiv id of the gold record itself (the shared-identifier rule of
   ``BuildIdentityBuckets.py``), so the scoring tools count a correct twin as
   correct. Identifiers of the citing strings never enter a class, because a
   class is shared by every entry that cites the work. Without ``--index`` a
   class holds the gold work alone.

Output below ``--out``: ``<split>/in/<year>/<split>.jsonl`` and
``<split>/gold/labels.jsonl`` in the layout of ``BuildBenchmarkInput.py``
(which is loaded by its path and not changed), ``strata.jsonl`` (the format
of ``EvaluateStrata.py``), ``silver_meta.jsonl``,
``version_classes.jsonl``,
``negatives/in/<year>/<split>.jsonl`` with ``negatives/cues.jsonl``, and
``manifest.json``. The manifest is written last, and the tool refuses to run
into a directory that already holds one.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import cast

from citematch.core.constants import (
    ARXIV_DOI_ID_PREFIX,
    ARXIV_HINT,
    DOI_HINT,
    SILVER_DANGLING_BRACKET,
    SILVER_DEFAULT_PER_STRATUM,
    SILVER_DEFAULT_SEED,
    SILVER_ERA_EARLY,
    SILVER_ERA_LAST_EARLY_YEAR,
    SILVER_ERA_RECENT,
    SILVER_JUDGED,
    SILVER_MANIFEST_NAME,
    SILVER_NEGATIVE_CUES,
    SILVER_PURPOSE_QUOTA,
    SILVER_REJECT_AMBIGUOUS_LABEL,
    SILVER_REJECT_EMPTY_AFTER_MASKING,
    SILVER_REJECT_IDS_DIFFERENT_WORKS,
    SILVER_REJECT_IDS_UNRESOLVED,
    SILVER_REJECT_JUDGED_NEGATIVE_RESIDUE,
    SILVER_REJECT_LABEL_NOT_IN_STRING,
    SILVER_REJECT_RESIDUE,
    SILVER_RESIDUE_PATTERNS,
    SILVER_SOURCE_CONTAINED_ARXIV,
    SILVER_SOURCE_CONTAINED_DOI,
    SILVER_SOURCE_RAW_ARXIV,
    SILVER_SOURCE_RAW_DOI,
    SILVER_STRATUM_SEPARATOR,
    SILVER_UNVERIFIED,
    SILVER_VERIFICATION_AXIS,
    STRATA_NEGATIVE_CLASS,
    UNKNOWN_DISCIPLINE,
)
from citematch.core.contracts import (
    BibEntry,
    CheckError,
    CitematchError,
    ConfigError,
    CorpusHash,
    EntryId,
    KeyScheme,
    OpenAlexId,
    RecordFormatError,
    TantivyIndex,
    VersionClass,
    Work,
    WorkKey,
    split_entry_id,
)
from citematch.core.keyed_hash import get_key
from citematch.core.text import normalise_arxiv_id, normalise_doi
from citematch.evaluation.benchmark_input import (
    GoldEntry,
    build_papers,
    write_benchmark,
)
from citematch.evaluation.citation_type_rules import RuleLabel, classify_entry
from citematch.evaluation.masking import mask_like_silver
from citematch.evaluation.sampling import Split
from citematch.integration.prep import prepare_chunk
from citematch.linking.resolve_ids import resolve_entry
from citematch.storage.fingerprint import get_code_state, get_sha256
from citematch.storage.index_store import find_all_by_identifier, load_index
from citematch.storage.jsonl import (
    open_atomic_text,
    read_resolved,
    write_version_classes,
)
from citematch.storage.records import loads_strict

ROOT = Path(__file__).parents[2]


@dataclasses.dataclass(frozen=True)
class PaperFields:
    """The sample fields of a citing paper that the silver set carries along.

    Attributes
    ----------
    roles:
        The sample roles of the paper (``M``, ``pool``), empty if none.
    weights:
        The design weight of the paper per role, empty if none.
    parse:
        The parse the paper text comes from, or ``None``.
    source:
        The file set the paper was read from, or ``None``.
    """

    roles: tuple[str, ...] = ()
    weights: Mapping[str, float] = dataclasses.field(default_factory=dict)
    parse: str | None = None
    source: str | None = None


def get_era(year: int) -> str:
    """Return the era of a citing paper: early up to the boundary year."""
    if year <= SILVER_ERA_LAST_EARLY_YEAR:
        return SILVER_ERA_EARLY
    return SILVER_ERA_RECENT


@dataclasses.dataclass(frozen=True)
class SourceEntry:
    """One bibliography entry of a sampled paper.

    Attributes
    ----------
    entry:
        The entry as the pipeline reads it, with its contained identifiers.
    split:
        The split of the citing paper, given by the sample.
    year:
        The year directory of the chunk, which is the year of the paper.
    bib_key:
        The key of the entry in the bibliography of its paper.
    discipline:
        The discipline of the citing paper.
    paper:
        The sample fields of the citing paper.
    """

    entry: BibEntry
    split: Split
    year: int
    bib_key: str
    discipline: str
    paper: PaperFields = dataclasses.field(default_factory=PaperFields)

    @property
    def era(self) -> str:
        """The era of the citing paper."""
        return get_era(self.year)


@dataclasses.dataclass(frozen=True)
class FoundIds:
    """The identifiers found in the original entry, in order of trust.

    Attributes
    ----------
    ordered:
        Pairs of the source name and the normalised identifier, in the order
        in which ``resolve_ids`` tries them, without repeats.
    """

    ordered: tuple[tuple[str, str], ...]

    @property
    def dois(self) -> tuple[str, ...]:
        """All distinct DOIs, in order of trust."""
        return _distinct(v for s, v in self.ordered if s.endswith("doi"))

    @property
    def arxiv_ids(self) -> tuple[str, ...]:
        """All distinct arXiv ids, in order of trust."""
        return _distinct(v for s, v in self.ordered if s.endswith("arxiv"))


@dataclasses.dataclass(frozen=True)
class SilverEntry:
    """A labelled entry that passed the label check and the masking.

    Attributes
    ----------
    source:
        The original entry with its split, year and discipline.
    work:
        The work that ``resolve_ids`` named.
    label_source:
        Which kind of identifier named the work (``SOURCE_*``).
    found:
        All identifiers found in the original string.
    masked:
        The masked raw string.
    rule_label:
        The rule axes of the original string.
    stratum:
        The stratum that the quota applies to.
    """

    source: SourceEntry
    work: Work
    label_source: str
    found: FoundIds
    masked: str
    rule_label: RuleLabel
    stratum: str


def _distinct(values: Iterable[str]) -> tuple[str, ...]:
    """Return the distinct values in order of first appearance."""
    return tuple(dict.fromkeys(values))


# ------------------------------------------------------------------ reading


def _read_disciplines(chunk: Path) -> dict[str, str]:
    """Read the discipline of every paper of a chunk.

    A paper without a discipline in its metadata gets ``UNKNOWN_DISCIPLINE``.

    Raises
    ------
    RecordFormatError:
        If a line is not a JSON object.
    """
    disciplines: dict[str, str] = {}
    with chunk.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            paper = loads_strict(line)
            if not isinstance(paper, dict):
                raise RecordFormatError(chunk, line_no, "line is not a JSON object")
            metadata = paper.get("metadata")
            value = metadata.get("discipline") if isinstance(metadata, dict) else None
            paper_id = paper.get("paper_id")
            if isinstance(paper_id, str):
                disciplines[paper_id] = (
                    value if isinstance(value, str) and value else UNKNOWN_DISCIPLINE
                )
    return disciplines


def _read_paper_fields(chunk: Path) -> dict[str, PaperFields]:
    """Read the roles, design weights, parse and source of every paper.

    A field that is missing or has the wrong type is left empty.
    """
    fields: dict[str, PaperFields] = {}
    with chunk.open(encoding="utf-8") as stream:
        for line in stream:
            paper = loads_strict(line) if line.strip() else None
            if not isinstance(paper, dict) or not isinstance(
                paper.get("paper_id"), str
            ):
                continue
            roles = paper.get("roles")
            weights = paper.get("weights")
            parse, source = paper.get("parse"), paper.get("source")
            fields[paper["paper_id"]] = PaperFields(
                tuple(r for r in roles if isinstance(r, str))
                if isinstance(roles, list)
                else (),
                {
                    str(k): float(v)
                    for k, v in weights.items()
                    if isinstance(v, int | float)
                }
                if isinstance(weights, dict)
                else {},
                parse if isinstance(parse, str) else None,
                source if isinstance(source, str) else None,
            )
    return fields


def find_sample_chunks(sample_dir: Path) -> list[tuple[Split, Path]]:
    """Return the chunks of a sample as pairs of split and path, in sorted order.

    Raises
    ------
    ConfigError:
        If a split directory is missing or a year directory is not a year.
    """
    chunks: list[tuple[Split, Path]] = []
    for split in Split:
        split_dir = sample_dir / split.value
        if not split_dir.is_dir():
            raise ConfigError(f"{sample_dir} has no directory {split.value}/")
        for chunk in sorted(split_dir.glob("*/*.jsonl")):
            if not re.fullmatch(r"\d{4}", chunk.parent.name):
                raise ConfigError(f"{chunk.parent} is not a four-digit year")
            chunks.append((split, chunk))
    return chunks


def read_sample(chunks: Sequence[tuple[Split, Path]]) -> list[SourceEntry]:
    """Read the entries of all chunks of a sample, in file order."""
    sources: list[SourceEntry] = []
    for split, chunk in chunks:
        disciplines = _read_disciplines(chunk)
        papers = _read_paper_fields(chunk)
        for entry in prepare_chunk(chunk):
            paper_id, bib_key = split_entry_id(entry.entry_id)
            sources.append(
                SourceEntry(
                    entry,
                    split,
                    int(chunk.parent.name),
                    bib_key,
                    disciplines.get(paper_id, UNKNOWN_DISCIPLINE),
                    papers.get(paper_id, PaperFields()),
                )
            )
    return sources


def read_label_works(
    paths: Sequence[Path],
) -> tuple[dict[EntryId, Work], frozenset[EntryId]]:
    """Read the resolved works and keep the entries that name exactly one work.

    Returns
    -------
    tuple[dict[EntryId, Work], frozenset[EntryId]]:
        The work of every entry that appears once, and the entries that
        appear more than once, whatever the works are; those are ambiguous.
    """
    seen: dict[EntryId, Work] = {}
    ambiguous: set[EntryId] = set()
    for path in paths:
        for resolved in read_resolved(path):
            if resolved.entry_id in seen:
                ambiguous.add(resolved.entry_id)
            seen[resolved.entry_id] = resolved.work
    return (
        {e: w for e, w in seen.items() if e not in ambiguous},
        frozenset(ambiguous),
    )


# ------------------------------------------------------------- identifiers


def find_ids(entry: BibEntry) -> FoundIds:
    """Return the identifiers of an entry in the order of ``resolve_ids``.

    The order is the DOIs of the contained links, the contained arXiv ids,
    the DOIs of the raw text and the arXiv ids of the raw text.
    """
    found: list[tuple[str, str]] = [
        (SILVER_SOURCE_CONTAINED_DOI, normalise_doi(match.group(0)))
        for link in entry.contained_links
        for match in DOI_HINT.finditer(link)
    ]
    found += [
        (SILVER_SOURCE_CONTAINED_ARXIV, normalise_arxiv_id(item))
        for item in entry.contained_arxiv_ids
    ]
    found += [
        (SILVER_SOURCE_RAW_DOI, normalise_doi(m.group(0)))
        for m in DOI_HINT.finditer(entry.raw)
    ]
    found += [
        (SILVER_SOURCE_RAW_ARXIV, normalise_arxiv_id(m.group(0)))
        for m in ARXIV_HINT.finditer(entry.raw)
    ]
    return FoundIds(tuple(dict.fromkeys(p for p in found if p[1])))


def get_label_source(found: FoundIds, work: Work) -> str | None:
    """Return the source of the first identifier that names ``work``.

    An identifier names the work if it equals the DOI of the work, the arXiv
    id of the work, or the DataCite DOI of an arXiv id that the work carries.

    Returns
    -------
    str | None:
        One of the ``SOURCE_*`` names, or ``None`` if no identifier of the
        entry names the work.
    """
    work_dois: set[str] = set()
    if work.doi:
        work_dois.add(normalise_doi(work.doi))
    work_arxiv = normalise_arxiv_id(work.arxiv_id) if work.arxiv_id else ""
    if work_arxiv:
        work_dois.add(ARXIV_DOI_ID_PREFIX + work_arxiv)
    for source, value in found.ordered:
        if source.endswith("doi") and value in work_dois:
            return source
        if source.endswith("arxiv") and (
            value == work_arxiv or ARXIV_DOI_ID_PREFIX + value in work_dois
        ):
            return source
    return None


def _get_canonical_id(value: str) -> str:
    """Return a normalised identifier with an arXiv DOI read as its arXiv id."""
    if value.startswith(ARXIV_DOI_ID_PREFIX):
        return normalise_arxiv_id(value[len(ARXIV_DOI_ID_PREFIX) :])
    return value


def get_own_ids(work: Work) -> frozenset[str]:
    """Return the canonical DOI and arXiv id of a work's own record.

    A DOI of the form ``10.48550/arxiv.X`` is read as the arXiv id ``X``.
    """
    values = [
        normalise_doi(work.doi) if work.doi else "",
        normalise_arxiv_id(work.arxiv_id) if work.arxiv_id else "",
    ]
    return frozenset(_get_canonical_id(v) for v in values if v)


def find_records(index: TantivyIndex, value: str) -> frozenset[OpenAlexId]:
    """Return the ids of all index records that carry a canonical identifier.

    An arXiv id is looked up as an arXiv id and as its arXiv DOI, because a
    record may carry either.
    """
    lookups = [value]
    if not value.startswith("10."):
        lookups.append(ARXIV_DOI_ID_PREFIX + value)
    return frozenset(
        w.work_id for lookup in lookups for w in find_all_by_identifier(index, lookup)
    )


def get_class_records(work: Work, index: TantivyIndex) -> frozenset[OpenAlexId]:
    """Return the gold work and the index records that share an own id with it.

    Only the identifiers of the gold record itself are used, never those of
    a citing string.
    """
    records = {work.work_id}
    for value in get_own_ids(work):
        records |= find_records(index, value)
    return frozenset(records)


def check_found_ids(
    found: FoundIds,
    work: Work,
    index: TantivyIndex | None,
    classes: dict[OpenAlexId, frozenset[OpenAlexId]],
) -> str | None:
    """Return why the identifiers of an entry do not all name the gold work.

    Every identifier of the entry that is not an own id of the gold record
    must name only records of the version class of the gold work.

    Parameters
    ----------
    found:
        The identifiers found in the original entry.
    work:
        The gold work that ``resolve_ids`` named.
    index:
        The search index, or ``None``; without it a further identifier
        cannot be checked.
    classes:
        A cache of the class records per gold work, filled on use.

    Returns
    -------
    str | None:
        ``SILVER_REJECT_IDS_UNRESOLVED`` if a further identifier cannot be
        found (or there is no index), ``SILVER_REJECT_IDS_DIFFERENT_WORKS``
        if one names a record outside the class, and ``None`` otherwise.
    """
    extra = {_get_canonical_id(v) for _, v in found.ordered} - get_own_ids(work)
    if not extra:
        return None
    if index is None:
        return SILVER_REJECT_IDS_UNRESOLVED
    hits = [find_records(index, value) for value in sorted(extra)]
    if not all(hits):
        return SILVER_REJECT_IDS_UNRESOLVED
    if work.work_id not in classes:
        classes[work.work_id] = get_class_records(work, index)
    members = classes[work.work_id]
    if any(not records <= members for records in hits):
        return SILVER_REJECT_IDS_DIFFERENT_WORKS
    return None


# ----------------------------------------------------------------- masking


def mask_entry(raw: str) -> str:
    """Return the masked raw string of an entry: the masking rule, then the scrub."""
    return mask_like_silver(raw)


def _is_balanced(text: str) -> bool:
    """Return whether every bracket of ``text`` is closed by its own kind."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for char in text:
        if char in "([{":
            stack.append(char)
        elif char in pairs and (not stack or stack.pop() != pairs[char]):
            return False
    return not stack


def find_residue(original: str, masked: str) -> tuple[str, ...]:
    """Return the names of the residue that a masked string still shows.

    A bracket counts as dangling only if the masking made it so: the
    original string was balanced, the masked one is not.
    """
    names = [n for n, pattern in SILVER_RESIDUE_PATTERNS if pattern.search(masked)]
    if _is_balanced(original) and not _is_balanced(masked):
        names.append(SILVER_DANGLING_BRACKET)
    return tuple(names)


def get_cues(raw: str) -> tuple[str, ...]:
    """Return the names of the negative cues that the string shows."""
    return tuple(name for name, pattern in SILVER_NEGATIVE_CUES if pattern.search(raw))


# ----------------------------------------------------------------- strata


def get_stratum(
    rule_label: RuleLabel, discipline: str, by_target: bool, era: str | None = None
) -> str:
    """Return the stratum name: form, discipline, optionally target and era."""
    parts = [rule_label.form.value, discipline]
    if by_target:
        parts.append(rule_label.target.value)
    if era is not None:
        parts.append(era)
    return SILVER_STRATUM_SEPARATOR.join(parts)


def select_quota(
    candidates: Sequence[SilverEntry], per_stratum: int, seed: int
) -> list[SilverEntry]:
    """Keep at most ``per_stratum`` entries of each stratum.

    The kept entries of a stratum are the ones with the lowest keyed hash of
    the seed and the entry id. The result does not depend on the order of
    ``candidates`` except that it keeps that order.

    Raises
    ------
    ConfigError:
        If ``per_stratum`` is below 1.
    """
    if per_stratum < 1:
        raise ConfigError("the quota per stratum must be at least 1")
    groups: dict[str, list[SilverEntry]] = defaultdict(list)
    for candidate in candidates:
        groups[candidate.stratum].append(candidate)
    chosen: set[EntryId] = set()
    for members in groups.values():
        ranked = sorted(
            members,
            key=lambda c: (
                get_key(seed, SILVER_PURPOSE_QUOTA, c.source.entry.entry_id),
                c.source.entry.entry_id,
            ),
        )
        chosen.update(c.source.entry.entry_id for c in ranked[:per_stratum])
    return [c for c in candidates if c.source.entry.entry_id in chosen]


# ----------------------------------------------------------------- building


@dataclasses.dataclass
class Candidates:
    """What the label check and the masking made of all entries.

    Attributes
    ----------
    silver:
        The labelled entries that can enter the quota draw.
    negatives:
        The unlabelled entries with a negative cue, with their cues.
    rejected:
        The number of dropped entries per reason.
    unlabelled:
        The number of entries that have no label and no negative cue.
    """

    silver: list[SilverEntry]
    negatives: list[tuple[SourceEntry, str, tuple[str, ...]]]
    rejected: dict[str, int]
    unlabelled: int


def classify_sources(
    sources: Sequence[SourceEntry],
    works: Mapping[EntryId, Work],
    ambiguous: frozenset[EntryId],
    by_target: bool,
    by_era: bool = False,
    index: TantivyIndex | None = None,
) -> Candidates:
    """Run the label check and the masking over all entries.

    With ``by_era`` the era of the citing paper is part of the stratum. The
    ``index`` checks the further identifiers of an entry (see
    ``check_found_ids``); without it an entry with such an identifier is
    dropped.

    Raises
    ------
    CheckError:
        If a resolved entry is not part of the sample, which means the
        resolved files belong to other chunks.
    """
    known = {s.entry.entry_id for s in sources}
    stray = sorted((set(works) | ambiguous) - known)
    if stray:
        raise CheckError(
            f"{len(stray)} resolved entries are not in the sample: {stray[:3]}"
        )
    result = Candidates([], [], defaultdict(int), 0)
    classes: dict[OpenAlexId, frozenset[OpenAlexId]] = {}
    for source in sources:
        entry = source.entry
        masked = mask_entry(entry.raw)
        residue = find_residue(entry.raw, masked) if masked else ()
        if entry.entry_id in ambiguous:
            result.rejected[SILVER_REJECT_AMBIGUOUS_LABEL] += 1
        elif entry.entry_id in works:
            work = works[entry.entry_id]
            checks = _Checks(masked, residue, by_target, by_era, index, classes)
            _add_labelled(result, source, work, checks)
        else:
            _add_unlabelled(result, source)
    return result


@dataclasses.dataclass(frozen=True)
class _Checks:
    """What the label check of one entry needs besides the entry and its work.

    Attributes
    ----------
    masked:
        The masked raw string.
    residue:
        The names of the residue that the masked string still shows.
    by_target, by_era:
        Whether the target type and the era are parts of the stratum.
    index:
        The search index that checks further identifiers, or ``None``.
    classes:
        The cache of class records per gold work of ``check_found_ids``.
    """

    masked: str
    residue: tuple[str, ...]
    by_target: bool
    by_era: bool
    index: TantivyIndex | None
    classes: dict[OpenAlexId, frozenset[OpenAlexId]]


def _add_labelled(
    result: Candidates, source: SourceEntry, work: Work, checks: _Checks
) -> None:
    """Add one labelled entry to the candidates or count why it is dropped."""
    found = find_ids(source.entry)
    label_source = get_label_source(found, work)
    masked, residue = checks.masked, checks.residue
    id_reason = (
        None
        if label_source is None
        else check_found_ids(found, work, checks.index, checks.classes)
    )
    if label_source is None:
        result.rejected[SILVER_REJECT_LABEL_NOT_IN_STRING] += 1
    elif id_reason is not None:
        result.rejected[id_reason] += 1
    elif not masked:
        result.rejected[SILVER_REJECT_EMPTY_AFTER_MASKING] += 1
    elif residue:
        result.rejected[SILVER_REJECT_RESIDUE] += 1
    else:
        rule_label = classify_entry(source.entry.raw)
        stratum = get_stratum(
            rule_label,
            source.discipline,
            checks.by_target,
            source.era if checks.by_era else None,
        )
        result.silver.append(
            SilverEntry(source, work, label_source, found, masked, rule_label, stratum)
        )


def _add_unlabelled(result: Candidates, source: SourceEntry) -> None:
    """Add an unlabelled entry to the negatives if it shows a cue and no id.

    The entry is written as it is, not masked: it holds no identifier.
    """
    raw = source.entry.raw
    cues = get_cues(raw)
    if (
        not cues
        or find_ids(source.entry).ordered
        or not raw.strip()
        or find_residue(raw, raw)
    ):
        result.unlabelled += 1
    else:
        result.negatives.append((source, raw, cues))


def _write_json_lines(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write one JSON object per line, atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_atomic_text(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_silver_split(
    out: Path, split: Split, selected: Sequence[SilverEntry]
) -> None:
    """Write the input chunks and the gold labels of one split.

    The layout is the one of ``BuildBenchmarkInput.py``, written by
    ``citematch.evaluation.benchmark_input``, below ``<out>/<split>/``.
    """
    gold = [
        GoldEntry(
            split_entry_id(s.source.entry.entry_id)[0],
            s.source.year,
            s.source.bib_key,
            s.work.work_id,
        )
        for s in selected
    ]
    masked = {s.source.entry.entry_id: s.masked for s in selected}
    by_year = build_papers(gold, masked)
    write_benchmark(out / split.value, split.value, gold, by_year)


def write_negatives(
    out: Path, negatives: Sequence[tuple[SourceEntry, str, tuple[str, ...]]]
) -> None:
    """Write the natural negatives: masked input chunks and the cue list.

    The input chunks have the layout of the silver input, and there is no
    gold file, because the entries are unlabelled.
    """
    root = out / "negatives"
    for split in Split:
        part = [n for n in negatives if n[0].split is split]
        gold = [
            GoldEntry(
                split_entry_id(s.entry.entry_id)[0], s.year, s.bib_key, ""
            )
            for s, _, _ in part
        ]
        masked = {s.entry.entry_id: text for s, text, _ in part}
        for year, papers in sorted(build_papers(gold, masked).items()):
            _write_json_lines(root / "in" / str(year) / f"{split.value}.jsonl", papers)
    _write_json_lines(
        root / "cues.jsonl",
        [
            {
                "entry_id": s.entry.entry_id,
                "split": s.split.value,
                "discipline": s.discipline,
                "year": s.year,
                "era": s.era,
                "cues": list(cues),
            }
            for s, _, cues in negatives
        ],
    )


def get_strata_row(silver: SilverEntry) -> dict[str, object]:
    """Return the line of ``strata.jsonl`` for one selected entry.

    The format is the one that ``EvaluateStrata.py`` reads: the class is the
    rule-based target type, which the real distribution of
    ``ClassifyEntries.py`` also gives, and the axes are the other rule axes.
    """
    label = silver.rule_label
    return {
        "entry_id": silver.source.entry.entry_id,
        "class": label.target.value,
        "axes": {
            "form": label.form.value,
            "identifier": label.identifier.value,
            "discipline": silver.source.discipline,
            "rule_target": label.target.value,
            "era": silver.source.era,
        },
    }


def get_negative_row(
    entry_id: str, verification: str = SILVER_UNVERIFIED
) -> dict[str, object]:
    """Return the ``strata.jsonl`` line of a natural negative: class ``N2``.

    The only axis is the verification, which is not an axis of the real
    distribution, so the negatives do not enter the comparison of the set with
    it. A negative that only shows a cue is ``unverified``; one that the three
    judges found absent is ``judged``.
    """
    return {
        "entry_id": entry_id,
        "class": STRATA_NEGATIVE_CLASS,
        "axes": {SILVER_VERIFICATION_AXIS: verification},
    }


def read_verified_negatives(
    directory: Path,
) -> tuple[list[tuple[int, dict[str, object]]], int]:
    """Read the judge-verified negatives of a ``HandStratum.py merge`` output.

    A negative that still shows residue is left out and counted.

    Returns
    -------
    tuple[list[tuple[int, dict[str, object]]], int]:
        The papers (year and chunk line), each holding only its negative
        entries, and the number of negatives left out for residue.

    Raises
    ------
    CheckError:
        If the directory has no ``strata.jsonl`` of that tool.
    """
    strata = directory / "strata.jsonl"
    if not strata.is_file():
        raise CheckError(f"{directory} holds no strata.jsonl of HandStratum merge")
    negative_ids = {
        row["entry_id"]
        for row in map(json.loads, strata.read_text("utf-8").splitlines())
        if row["class"] == STRATA_NEGATIVE_CLASS
    }
    papers: list[tuple[int, dict[str, object]]] = []
    dropped = 0
    for chunk in sorted(directory.glob("in/*/*.jsonl")):
        year = int(chunk.parent.name)
        for line in chunk.read_text("utf-8").splitlines():
            paper = json.loads(line)
            judged = {
                key: entry
                for key, entry in paper["bib_entries"].items()
                if f"{paper['paper_id']}#{key}" in negative_ids
            }
            bib = {
                key: entry
                for key, entry in judged.items()
                if not find_residue(entry["bib_entry_raw"], entry["bib_entry_raw"])
            }
            dropped += len(judged) - len(bib)
            if bib:
                papers.append((year, {**paper, "bib_entries": bib}))
    return papers, dropped


def get_meta_row(silver: SilverEntry) -> dict[str, object]:
    """Return the line of ``silver_meta.jsonl`` for one selected entry.

    It holds what the quota and the version-aware gold need: the split, the
    stratum, the label source, the gold work and every identifier found in
    the original string; and the sample fields of the citing paper (year,
    era, roles, design weights, parse, source) for weighting and tables.
    """
    return {
        "entry_id": silver.source.entry.entry_id,
        "split": silver.source.split.value,
        "stratum": silver.stratum,
        "label_source": silver.label_source,
        "label_work": silver.work.work_id,
        "found_dois": list(silver.found.dois),
        "found_arxiv_ids": list(silver.found.arxiv_ids),
        "year": silver.source.year,
        "era": silver.source.era,
        "roles": list(silver.source.paper.roles),
        "design_weights": dict(silver.source.paper.weights),
        "parse": silver.source.paper.parse,
        "source": silver.source.paper.source,
    }


# --------------------------------------------------------- version classes


def get_version_classes(
    selected: Sequence[SilverEntry], index: TantivyIndex | None
) -> list[VersionClass]:
    """Return one version class per gold work, with its versions from the index.

    The members of a class are the other OpenAlex records that carry a DOI
    or an arXiv id of the gold record itself (a DOI of the form
    ``10.48550/arxiv.X`` also counts as the arXiv id ``X``), as in the
    shared-identifier rule of ``BuildIdentityBuckets.py``. This links a
    preprint to a journal record that carries its arXiv id, so a correct
    twin scores correct, as in dev207. The identifiers of the citing strings
    are not used: a class is shared by every entry that cites the work, and
    one entry's identifiers must not widen it for the others. Without an
    index every class holds the gold work alone.
    """
    works = {silver.work.work_id: silver.work for silver in selected}
    classes: list[VersionClass] = []
    for work_id, work in sorted(works.items()):
        twins = (
            get_class_records(work, index) - {work_id} if index is not None else set()
        )
        classes.append(
            VersionClass(
                WorkKey(KeyScheme.OPENALEX, work_id),
                tuple(WorkKey(KeyScheme.OPENALEX, w) for w in sorted(twins)),
            )
        )
    return classes


# ---------------------------------------------------------------- leakage


def check_leakage(entries: Sequence[BibEntry], index: TantivyIndex | None) -> None:
    """Fail if any identifier can still be found in the given entries.

    The entries are checked with the identifier patterns of ``resolve_ids``
    (the residue patterns include them) and, if an index is given, with
    ``resolve_entry`` itself, which must resolve none of them.

    Raises
    ------
    CheckError:
        If an entry still shows residue or resolves; all of them are listed.
    """
    leaking: list[str] = []
    for entry in entries:
        residue = find_residue(entry.raw, entry.raw)
        resolved = index is not None and resolve_entry(entry, index) is not None
        if entry.contained_arxiv_ids or entry.contained_links or residue or resolved:
            leaking.append(entry.entry_id)
    if leaking:
        raise CheckError(
            f"{len(leaking)} masked entries leak an identifier: {leaking[:5]}"
        )


def read_output_entries(out: Path) -> list[BibEntry]:
    """Read back every written input chunk once, as the pipeline would read it.

    The pattern ``*/in/*/*.jsonl`` also matches ``negatives/in/...``, so the
    chunks are collected as a set and no entry is counted twice.
    """
    chunks = {
        *out.glob("*/in/*/*.jsonl"),
        *out.glob("negatives/in/*/*.jsonl"),
    }
    return [entry for chunk in sorted(chunks) for entry in prepare_chunk(chunk)]


# ----------------------------------------------------------------- manifest


def build_silver_set(
    sample_dir: Path,
    resolved_paths: Sequence[Path],
    out: Path,
    seed: int,
    per_stratum: int,
    by_target: bool,
    index: TantivyIndex | None,
    verified_negatives: Path | None = None,
    by_era: bool = False,
) -> dict[str, object]:
    """Build the silver set and return its manifest, which is written last.

    ``verified_negatives`` is the output directory of ``HandStratum.py
    merge``; its judge-verified negatives are added to the natural negatives
    and replace a cue-based negative of the same entry.

    Raises
    ------
    CheckError:
        If the output directory already holds a manifest, if the resolved
        files do not belong to the sample, or if the leakage check fails.
    """
    if (out / SILVER_MANIFEST_NAME).exists():
        raise CheckError(f"{out} already holds a finished silver set")
    chunks = find_sample_chunks(sample_dir)
    sources = read_sample(chunks)
    works, ambiguous = read_label_works(resolved_paths)
    candidates = classify_sources(sources, works, ambiguous, by_target, by_era, index)
    selected = select_quota(candidates.silver, per_stratum, seed)
    verified, judged_residue = (
        read_verified_negatives(verified_negatives) if verified_negatives else ([], 0)
    )
    if judged_residue:
        candidates.rejected[SILVER_REJECT_JUDGED_NEGATIVE_RESIDUE] += judged_residue
    verified_ids = {
        f"{paper['paper_id']}#{key}"
        for _, paper in verified
        for key in cast(dict[str, object], paper["bib_entries"])
    }
    negatives = [
        n for n in candidates.negatives if n[0].entry.entry_id not in verified_ids
    ]
    for split in Split:
        write_silver_split(out, split, [s for s in selected if s.source.split is split])
    _write_json_lines(
        out / "strata.jsonl",
        [
            *(get_strata_row(s) for s in selected),
            *(get_negative_row(n[0].entry.entry_id) for n in negatives),
            *(get_negative_row(i, SILVER_JUDGED) for i in sorted(verified_ids)),
        ],
    )
    _write_json_lines(out / "silver_meta.jsonl", [get_meta_row(s) for s in selected])
    write_negatives(out, negatives)
    classes = get_version_classes(selected, index)
    write_version_classes(out / "version_classes.jsonl", classes)
    for year in sorted({y for y, _ in verified}):
        _write_json_lines(
            out / "negatives" / "in" / str(year) / "verified.jsonl",
            [paper for y, paper in verified if y == year],
        )
    outputs = read_output_entries(out)
    check_leakage(outputs, index)
    manifest: dict[str, object] = {
        "seed": seed,
        "per_stratum": per_stratum,
        "by_target": by_target,
        "by_era": by_era,
        **get_code_state(ROOT),
        "inputs": {
            str(p): get_sha256(p) for _, p in chunks
        }
        | {str(p): get_sha256(p) for p in resolved_paths},
        "entries": len(sources),
        "labelled_kept": len(candidates.silver),
        "unlabelled_without_cue": candidates.unlabelled,
        "rejected": dict(sorted(candidates.rejected.items())),
        "selected": {
            split.value: sum(1 for s in selected if s.source.split is split)
            for split in Split
        },
        "selected_by_class_era": {
            split.value: _count(
                f"{s.rule_label.target.value}{SILVER_STRATUM_SEPARATOR}{s.source.era}"
                for s in selected
                if s.source.split is split
            )
            for split in Split
        },
        "strata": _count_strata(candidates.silver, selected),
        "label_sources": _count(s.label_source for s in selected),
        "negatives": {
            "entries": len(negatives),
            "cues": _count(c for _, _, cues in negatives for c in cues),
            "absence_from_openalex_verified": False,
            "verified_by_judges": len(verified_ids),
        },
        "version_classes": {
            "works": len(classes),
            "with_versions": sum(1 for c in classes if c.members),
            "from_index": index is not None,
        },
        "leakage_check": {
            "entries_checked": len(outputs),
            "resolve_ids_with_index": index is not None,
        },
        "outputs": {
            str(p.relative_to(out)): get_sha256(p)
            for p in sorted(out.rglob("*.jsonl"))
        },
    }
    return manifest


def _count(values: Iterable[str]) -> dict[str, int]:
    """Count the values and return the counts sorted by name."""
    counts: dict[str, int] = defaultdict(int)
    for value in values:
        counts[value] += 1
    return dict(sorted(counts.items()))


def _count_strata(
    available: Sequence[SilverEntry], selected: Sequence[SilverEntry]
) -> dict[str, dict[str, dict[str, int]]]:
    """Return the available and the selected entries per split and stratum."""
    table: dict[str, dict[str, dict[str, int]]] = {}
    for split in Split:
        rows: dict[str, dict[str, int]] = {}
        for entry in available:
            if entry.source.split is split:
                rows.setdefault(entry.stratum, {"available": 0, "selected": 0})[
                    "available"
                ] += 1
        for entry in selected:
            if entry.source.split is split:
                rows[entry.stratum]["selected"] += 1
        table[split.value] = dict(sorted(rows.items()))
    return table


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildSilverSet")
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--resolved", type=Path, nargs="+", required=True)
    parser.add_argument("--out", "--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SILVER_DEFAULT_SEED)
    parser.add_argument("--per-stratum", type=int, default=SILVER_DEFAULT_PER_STRATUM)
    parser.add_argument("--by-target", action="store_true")
    parser.add_argument(
        "--by-era", action="store_true", help="the era is part of the stratum"
    )
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--corpus-hash", default=None)
    parser.add_argument(
        "--verified-negatives",
        type=Path,
        default=None,
        help="output directory of HandStratum.py merge; its ABSENT items (class "
        "N2) are added as judge-verified negatives",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, build the silver set and write the manifest."""
    args = build_parser().parse_args(argv)
    if (args.index is None) != (args.corpus_hash is None):
        print("error: --index and --corpus-hash go together", file=sys.stderr)
        return 1
    try:
        index = (
            None
            if args.index is None
            else load_index(args.index, CorpusHash(args.corpus_hash))
        )
        manifest = build_silver_set(
            args.sample,
            args.resolved,
            args.out,
            args.seed,
            args.per_stratum,
            args.by_target,
            index,
            args.verified_negatives,
            args.by_era,
        )
    except CitematchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    manifest_path = args.out / SILVER_MANIFEST_NAME
    with open_atomic_text(manifest_path) as stream:
        stream.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"selected: {manifest['selected']}, rejected: {manifest['rejected']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
