"""The scoring rule that every evaluation tool shares.

The rule decides whether a work key denotes the gold work of an entry. A key
is judged by its identity bucket (a key without a bucket is its own
identity). An identity bucket holds the records of one version of a work, so a
key is strictly right if it has the identity of the gold work. It is right
version-aware if it also lies in the version group of the gold work (the
optional groups that join a preprint with its journal records by a shared
arXiv id) or in the version group of a member of the gold work's version
class. The module also holds the Wilson interval, the scoring of all
entries and the gold ranks of the retrieval candidates, so that the metrics,
the recall figures, the paired statistics and the plots cannot drift apart.
"""

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from citematch.core.constants import (
    BUCKETS_FORMAT,
    BUCKETS_META_SUFFIX,
    RECALL_CUTOFFS,
    WILSON_Z,
)
from citematch.core.contracts import (
    BibEntry,
    BucketId,
    Candidate,
    Decision,
    DecisionStatus,
    EntryId,
    GoldLabel,
    IdentityBucket,
    InvariantError,
    KeyScheme,
    OpenAlexId,
    RetrievalResult,
    VersionClass,
    WorkKey,
)
from citematch.storage.fingerprint import get_sha256
from citematch.storage.jsonl import read_identity_buckets

ALIAS_OLD_COLUMN = "old_id"
ALIAS_NEW_COLUMN = "recommended_new_ids"


@dataclass(frozen=True)
class Interval:
    """A proportion together with its Wilson confidence interval.

    Attributes
    ----------
    value:
        The observed proportion.
    low, high:
        The lower and upper bound of the interval.
    """

    value: float
    low: float
    high: float


@dataclass(frozen=True)
class EvalRow:
    """The scoring of one entry.

    Attributes
    ----------
    entry_id:
        The entry that was scored.
    is_version_correct, is_strict_correct:
        Whether the prediction is correct under each rule. An entry
        without a result is wrong under both.
    status:
        The status of the decision, or ``None`` if the entry has no
        decision.
    """

    entry_id: EntryId
    is_version_correct: bool = False
    is_strict_correct: bool = False
    status: DecisionStatus | None = None


@dataclass(frozen=True)
class RankRow:
    """The gold ranks of one entry; ``None`` means not in the candidates."""

    entry_id: EntryId
    n_candidates: int
    rank_strict: int | None
    rank_version: int | None


def read_alias_map(path: Path) -> dict[WorkKey, tuple[WorkKey, ...]]:
    """Read an alias map from a tab-separated file with a header row.

    The columns ``old_id`` and ``recommended_new_ids`` are used and any other
    column is ignored. The new ids are a comma-separated list of OpenAlex ids;
    a row with an empty list maps nothing and is skipped.

    Raises
    ------
    InvariantError:
        If a column is missing or an old id appears in two rows.
    """
    aliases: dict[WorkKey, tuple[WorkKey, ...]] = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        for row in reader:
            if ALIAS_OLD_COLUMN not in row or ALIAS_NEW_COLUMN not in row:
                raise InvariantError(f"{path} lacks the alias map columns")
            new_ids = [i.strip() for i in row[ALIAS_NEW_COLUMN].split(",") if i.strip()]
            if not new_ids:
                continue
            old = WorkKey(KeyScheme.OPENALEX, OpenAlexId(row[ALIAS_OLD_COLUMN]))
            if old in aliases:
                raise InvariantError(f"alias map names {old.value} twice")
            aliases[old] = tuple(
                WorkKey(KeyScheme.OPENALEX, OpenAlexId(i)) for i in new_ids
            )
    return aliases


def wilson(hits: int, n: int) -> Interval | None:
    """Return the Wilson score interval of ``hits`` in ``n``, or ``None`` if empty.

    The interval is the score interval at 95 percent. It is not clamped to the
    range from 0 to 1, as in the evaluation of the original matching.
    """
    if n == 0:
        return None
    p = hits / n
    z2 = WILSON_Z**2
    denominator = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denominator
    half = WILSON_Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denominator
    return Interval(p, centre - half, centre + half)


@dataclass(frozen=True)
class ScoringBuckets:
    """The identity buckets and version groups that a scoring tool uses.

    Attributes
    ----------
    buckets:
        The identity buckets.
    version_groups:
        The version groups, empty if none were given.
    version_groups_sha256:
        The SHA-256 of the version groups file, or ``None`` without one.
    """

    buckets: Sequence[IdentityBucket]
    version_groups: Sequence[IdentityBucket]
    version_groups_sha256: str | None


def get_bucket_meta_path(buckets_path: Path) -> Path:
    """Return the path of the sidecar file that marks a buckets file."""
    return buckets_path.with_name(buckets_path.name + BUCKETS_META_SUFFIX)


def write_bucket_meta(buckets_path: Path, version_groups_path: Path) -> None:
    """Write the sidecar file that ties a buckets file to its version groups.

    The sidecar names the format ``BUCKETS_FORMAT`` and holds the SHA-256
    of both files, so that ``read_scoring_buckets`` refuses the buckets
    without these version groups. Both files must be written before.
    """
    meta = {
        "format": BUCKETS_FORMAT,
        "buckets_sha256": get_sha256(buckets_path),
        "version_groups_sha256": get_sha256(version_groups_path),
    }
    text = json.dumps(meta, indent=2, sort_keys=True) + "\n"
    get_bucket_meta_path(buckets_path).write_text(text, encoding="utf-8")


def read_scoring_buckets(
    buckets_path: Path, version_groups_path: Path | None
) -> ScoringBuckets:
    """Read the identity buckets and the version groups for scoring.

    A buckets file without a sidecar is of the old format (the transitive
    closure over DOIs and arXiv ids) and is read as before, with or
    without version groups. A buckets file with a sidecar was built by the
    same-version rule of ``BuildIdentityBuckets.py``; without its version
    groups the version-aware figure would silently be too low, so the
    groups are then required and must be the file that the sidecar names
    by its hash.

    Parameters
    ----------
    buckets_path:
        The identity buckets.
    version_groups_path:
        The version groups, or ``None``.

    Returns
    -------
    ScoringBuckets:
        The buckets, the version groups and the hash of the groups file.

    Raises
    ------
    InvariantError:
        If the sidecar has an unknown format, does not match the buckets
        file, or the version groups are missing or do not match it.
    """
    groups_sha = (
        get_sha256(version_groups_path) if version_groups_path else None
    )
    meta_path = get_bucket_meta_path(buckets_path)
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict) or meta.get("format") != BUCKETS_FORMAT:
            raise InvariantError(f"{meta_path} has an unknown buckets format")
        if meta.get("buckets_sha256") != get_sha256(buckets_path):
            raise InvariantError(f"{meta_path} does not match {buckets_path}")
        if groups_sha is None:
            raise InvariantError(
                f"{buckets_path} uses the same-version rule and needs its "
                "version groups (--version-groups)"
            )
        if meta.get("version_groups_sha256") != groups_sha:
            raise InvariantError(
                f"{version_groups_path} are not the version groups of "
                f"{buckets_path}"
            )
    groups = read_identity_buckets(version_groups_path) if version_groups_path else ()
    return ScoringBuckets(read_identity_buckets(buckets_path), groups, groups_sha)


class Judge:
    """Decide whether a work key denotes the gold work of an entry.

    Parameters
    ----------
    labels:
        The gold work of each entry.
    classes:
        The version classes used for version-aware scoring.
    buckets:
        The identity buckets. A key and a gold work that lie in the same
        bucket denote the same work, even if their keys differ.
    aliases:
        Optional map from an old work key to the keys that replaced it (see
        ``read_alias_map``). A prediction equal to a mapped key counts as the
        old key, strictly and version-aware, for a gold work and for a
        member of a version class. Without a map the rule is unchanged.
    version_groups:
        Optional version groups, in the format of the buckets
        (``BuildIdentityBuckets.py --out-version-groups``). Each group joins
        whole identity buckets. A prediction in the version group of the
        gold work or of a member of its version class is right
        version-aware. Without groups every bucket is its own version group
        and the rule is unchanged.

    Raises
    ------
    InvariantError:
        If an entry has two labels, a key lies in two different buckets or
        in two different version groups, or a version group holds only part
        of an identity bucket.
    """

    def __init__(  # noqa: C901 (one flat validation pass over the labels)
        self,
        labels: Sequence[GoldLabel],
        classes: Sequence[VersionClass],
        buckets: Sequence[IdentityBucket],
        aliases: Mapping[WorkKey, Sequence[WorkKey]] | None = None,
        version_groups: Sequence[IdentityBucket] = (),
    ) -> None:
        self.aliases = aliases or {}
        self.gold: dict[EntryId, WorkKey] = {}
        for label in labels:
            if label.entry_id in self.gold:
                raise InvariantError(f"entry {label.entry_id} has more than one label")
            self.gold[label.entry_id] = label.work_id
        self.bucket_of: dict[WorkKey, BucketId] = {}
        for bucket in buckets:
            for key in bucket.members:
                if self.bucket_of.setdefault(key, bucket.bucket_id) != bucket.bucket_id:
                    raise InvariantError(f"key {key} lies in more than one bucket")
        self.group_of: dict[WorkKey, BucketId] = {}
        for group in version_groups:
            for key in group.members:
                if self.group_of.setdefault(key, group.bucket_id) != group.bucket_id:
                    raise InvariantError(
                        f"key {key} lies in more than one version group"
                    )
        for bucket in buckets:
            if len({self.group_of.get(key) for key in bucket.members}) > 1:
                raise InvariantError(
                    f"bucket {bucket.bucket_id} is split across version groups"
                )
        self.members: dict[object, set[object]] = {}
        for version_class in classes:
            accepted = self.members.setdefault(self.identity(version_class.gold), set())
            for member in version_class.members:
                accepted.update(self.accepted_versions(member))

    def identity(self, key: WorkKey) -> object:
        """Return the bucket of a key, or the key itself if it has none."""
        return self.bucket_of.get(key, key)

    def version(self, key: WorkKey) -> object:
        """Return the version group of a key, or its identity if it has none."""
        group = self.group_of.get(key)
        return self.identity(key) if group is None else ("version", group)

    def accepted(self, key: WorkKey) -> set[object]:
        """Return the identities that count as ``key``: itself and its aliases."""
        return {self.identity(a) for a in (key, *self.aliases.get(key, ()))}

    def accepted_versions(self, key: WorkKey) -> set[object]:
        """Return the version groups of ``key`` and of its aliases."""
        return {self.version(a) for a in (key, *self.aliases.get(key, ()))}

    def n_mapped_gold(self) -> tuple[int, int]:
        """Return the number of entries and of distinct gold ids that are mapped."""
        mapped = [key for key in self.gold.values() if key in self.aliases]
        return len(mapped), len(set(mapped))

    def judge(self, entry_id: EntryId, key: WorkKey) -> tuple[bool, bool]:
        """Return (strict, version-aware) correctness of ``key`` for the entry."""
        gold = self.gold[entry_id]
        strict = self.identity(key) in self.accepted(gold)
        version = self.version(key)
        return strict, (
            strict
            or version in self.accepted_versions(gold)
            or version in self.members.get(self.identity(gold), set())
        )

    def judge_candidate(
        self, entry_id: EntryId, candidate: Candidate
    ) -> tuple[bool, bool]:
        """Return (strict, version-aware) correctness of a retrieval candidate."""
        key = WorkKey(KeyScheme.OPENALEX, OpenAlexId(candidate.work.work_id))
        return self.judge(entry_id, key)


def build_judge(
    labels: Sequence[GoldLabel],
    classes: Sequence[VersionClass],
    scoring: ScoringBuckets | None,
    aliases: Mapping[WorkKey, Sequence[WorkKey]] | None = None,
) -> Judge:
    """Build the scoring rule from the inputs that every scoring tool reads.

    Parameters
    ----------
    labels:
        The gold work of each entry.
    classes:
        The version classes.
    scoring:
        The identity buckets and version groups (``read_scoring_buckets``);
        ``None`` makes every key its own identity.
    aliases:
        The alias map (``read_alias_map``), or ``None`` for none.

    Returns
    -------
    Judge:
        The judge over these inputs.
    """
    if scoring is None:
        return Judge(labels, classes, (), aliases)
    return Judge(labels, classes, scoring.buckets, aliases, scoring.version_groups)


def score(
    entries: Sequence[BibEntry],
    results: Sequence[Decision],
    judge: Judge,
) -> Sequence[EvalRow]:
    """Score every input entry.

    Parameters
    ----------
    entries:
        All input entries; one row is produced for each.
    results:
        The decisions. An entry with no decision counts as wrong.
    judge:
        The scoring rule with the gold labels of the entries.

    Raises
    ------
    InvariantError:
        If an entry id appears twice in ``entries`` (for example across
        chunks), an entry has no gold label, a label names an entry that is
        not in ``entries``, a result names an entry that is not in
        ``entries``, or the same entry has two decisions.
    """
    entry_ids = [entry.entry_id for entry in entries]
    known = set(entry_ids)
    if len(known) != len(entry_ids):
        raise InvariantError("an entry id appears more than once in the entries")
    for entry_id in judge.gold:
        if entry_id not in known:
            raise InvariantError(f"label for unknown entry {entry_id}")
    for entry_id in entry_ids:
        if entry_id not in judge.gold:
            raise InvariantError(f"entry {entry_id} has no gold label")
    by_entry: dict[EntryId, Decision] = {}
    for item in results:
        if item.entry_id not in known:
            raise InvariantError(f"decision for unknown entry {item.entry_id}")
        if item.entry_id in by_entry:
            raise InvariantError(f"entry {item.entry_id} has two decisions")
        by_entry[item.entry_id] = item

    rows: list[EvalRow] = []
    for entry_id in entry_ids:
        result = by_entry.get(entry_id)
        if result is None:
            rows.append(EvalRow(entry_id))
        elif result.work_id is None:
            rows.append(EvalRow(entry_id, status=result.status))
        else:
            strict, version = judge.judge(entry_id, result.work_id)
            rows.append(EvalRow(entry_id, version, strict, result.status))
    return rows


def rank_entries(
    entry_ids: Sequence[EntryId],
    retrievals: Sequence[RetrievalResult],
    judge: Judge,
) -> list[RankRow]:
    """Return the gold ranks of every entry, in the order of ``entry_ids``.

    The rank is the 1-based position of the first candidate in file order
    that is right under each rule.

    Raises
    ------
    InvariantError:
        If an entry has no gold label, or a retrieval names an unknown entry
        or appears twice.
    """
    known = set(entry_ids)
    for entry_id in entry_ids:
        if entry_id not in judge.gold:
            raise InvariantError(f"entry {entry_id} has no gold label")
    by_entry: dict[EntryId, RetrievalResult] = {}
    for retrieval in retrievals:
        if retrieval.entry_id not in known:
            raise InvariantError(f"retrieval for unknown entry {retrieval.entry_id}")
        if by_entry.setdefault(retrieval.entry_id, retrieval) is not retrieval:
            raise InvariantError(f"entry {retrieval.entry_id} has two retrievals")
    rows = []
    for entry_id in entry_ids:
        found = by_entry.get(entry_id)
        candidates = () if found is None else found.candidates
        rank_strict: int | None = None
        rank_version: int | None = None
        for position, candidate in enumerate(candidates, start=1):
            strict, version = judge.judge_candidate(entry_id, candidate)
            if strict and rank_strict is None:
                rank_strict = position
            if version and rank_version is None:
                rank_version = position
        rows.append(RankRow(entry_id, len(candidates), rank_strict, rank_version))
    return rows


def recall_counts(rows: Sequence[RankRow]) -> dict[str, tuple[int, int]]:
    """Count the entries found at every cutoff, strict and version-aware.

    Returns
    -------
    dict[str, tuple[int, int]]:
        For the name of each cutoff (``"all"`` for the cutoff ``None``), the
        number of rows whose strict rank and whose version-aware rank is at
        most the cutoff, in this order.
    """
    counts: dict[str, tuple[int, int]] = {}
    for cutoff in RECALL_CUTOFFS:

        def found(rank: int | None, cutoff: int | None = cutoff) -> bool:
            return rank is not None and (cutoff is None or rank <= cutoff)

        counts["all" if cutoff is None else str(cutoff)] = (
            sum(found(r.rank_strict) for r in rows),
            sum(found(r.rank_version) for r in rows),
        )
    return counts


def recall_table(rows: Sequence[RankRow]) -> dict[str, dict[str, Interval | None]]:
    """Return recall at every cutoff and at "all", strict and version-aware.

    Returns
    -------
    dict[str, dict[str, Interval | None]]:
        For each cutoff name, the Wilson interval under ``"version_aware"``
        and under ``"strict"``; ``None`` if there are no rows.
    """
    n = len(rows)
    return {
        name: {"version_aware": wilson(version, n), "strict": wilson(strict, n)}
        for name, (strict, version) in recall_counts(rows).items()
    }
