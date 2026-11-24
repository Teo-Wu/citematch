"""Build the identity buckets and version groups of a corpus.

This script is a by-hand tool for the development benchmark and is not a
Snakemake rule. It implements the unification technique in two layers.

Identity buckets (strict, the same version). Two records denote the same
version of a work and join one bucket if they share a normalised DOI, or if
they share a normalised arXiv id and neither carries a DOI other than an
arXiv DOI. A DOI of the form ``10.48550/arxiv.X`` (DataCite arXiv DOI, any
case) counts as an arXiv DOI. So two OpenAlex records of the same arXiv
preprint join one bucket, while a journal record that carries the arXiv id
of its preprint stays apart from it. A work carries a non-arXiv DOI if any
of its identifier records (corpus or gold source) has one. The relation is
closed transitively (union-find). Normalised title and year are not a
signal. A record without a DOI therefore joins by its arXiv id alone, also
when it is not a preprint: a proceedings record without a DOI that has an
arXiv location (and so an arXiv id) lands in the bucket of the preprint.
This is accepted by design: without a DOI the arXiv id is the only
identifier that can tell such a record apart. DOIs are normalised to the
bare lower-case form and arXiv ids lose their prefix and version suffix,
with the functions of ``citematch.core.text``.

Version groups (``--out-version-groups``, required). A version group joins
whole identity buckets that share a normalised arXiv id across the
preprint and journal split, also transitively. Version-aware scoring accepts
a prediction in the version group of the gold work, besides the members of
its version class.

Input: the corpus, and optionally the gold labels and the
version classes. Every OpenAlex id found in any of the three gets
exactly one bucket. Keys of the labels and classes that are not in the
corpus have no DOI or arXiv id to link them and stay singletons. Keys of
other schemes are skipped.

Gold identifiers (optional, ``--gold-source``). The gold source file
lists, per gold entry, the OpenAlex id of the gold work and its own DOI
(``gold_openalex_id``, ``gold_doi``). Both are an extra identifier
source for those gold keys only: the gold work is linked like a corpus
work by its DOI and arXiv id. An arXiv DOI ``10.48550/arxiv.X`` means the
arXiv id ``X`` and is also kept as a DOI. A gold preprint thus joins the
other records of the same preprint in its bucket, and the journal record
that carries the same arXiv id in its version group. The rule depends only
on gold labels, never on predictions, and it adds no work to the corpus or
to retrieval: ids of the gold source only become bucket members like the
ids of the labels.

Different-work blocking (optional, ``--verdicts``). The version-class
source file holds adjudicated verdicts ``{"gold", "verdicts": [{"candidate",
"verdict"}]}``. Every ``different_work`` verdict separates its gold key
from its candidate key, in the buckets and in the version groups. A union
that would put two separated keys into one group (also transitively,
through the groups it joins) is not applied; it is recorded as a blocked
link and reported. Verdicts other than ``different_work`` have no effect,
and keys of other schemes are skipped. Links are applied in the order of
the numeric W-id of the work that carries them, corpus works before gold
identifiers of the same id, so the result is deterministic.

Output: JSONL files written with the storage bucket writer. The bucket id
is the member with the smallest numeric W-id, the members of a bucket are
sorted by the same order, and the buckets are sorted by bucket id, so the
same input always gives the same file. The version groups use the same
format and order; only groups of two or more buckets are written, and every
other bucket is its own version group. Next to the buckets a sidecar file
(the buckets file name plus ``BUCKETS_META_SUFFIX``) names the format and
holds the SHA-256 of the buckets and of the version groups; the scoring tools
read it through ``read_scoring_buckets`` and refuse the buckets without the
matching version groups. A summary (buckets, merged groups,
largest group, merges by DOI and by arXiv id, version groups, blocked links
with the separating verdict) is printed.
Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from citematch.core.contracts import (
    BucketId,
    GoldLabel,
    IdentityBucket,
    KeyScheme,
    VersionClass,
    Work,
    WorkKey,
)
from citematch.core.text import normalise_arxiv_id, normalise_doi
from citematch.evaluation.keys import collect_openalex_ids
from citematch.evaluation.scoring import write_bucket_meta
from citematch.storage.jsonl import (
    read_labels,
    read_version_classes,
    write_identity_buckets,
)
from citematch.storage.openalex import read_openalex

ARXIV_DOI_PREFIX = "10.48550/arxiv."
DIFFERENT_WORK = "different_work"


@dataclass(frozen=True)
class IdentityRecord:
    """One work id with the identifiers that may link it to others."""

    work_id: str
    doi: str
    arxiv_id: str


@dataclass(frozen=True)
class BlockedLink:
    """A union that was not applied because a verdict separates its sides.

    ``scheme`` and ``value`` name the shared identifier, ``first`` the
    work that held it first and ``second`` the work that tried to join
    it. ``separated`` is the pair of keys of the different-work verdict.
    """

    scheme: KeyScheme
    value: str
    first: str
    second: str
    separated: tuple[str, str]


@dataclass(frozen=True)
class BucketSummary:
    """Counts describing a bucket build."""

    buckets: int
    merged_groups: int
    largest_group: int
    merges_by_doi: int
    merges_by_arxiv: int
    blocked: tuple[BlockedLink, ...] = ()
    version_groups: int = 0
    version_merges: int = 0


def work_id_order(work_id: str) -> int:
    """Return the numeric part of an OpenAlex id, ``W12`` giving 12."""
    return int(work_id[1:])


def collect_all_openalex_ids(
    works: Sequence[Work],
    labels: Sequence[GoldLabel],
    classes: Sequence[VersionClass],
    gold_identifiers: Sequence[IdentityRecord] = (),
) -> list[str]:
    """Return the distinct OpenAlex ids of corpus, labels, classes and gold source."""
    ids: set[str] = {work.work_id for work in works}
    ids.update(record.work_id for record in gold_identifiers)
    keys: list[WorkKey] = [label.work_id for label in labels]
    for version_class in classes:
        keys.append(version_class.gold)
        keys.extend(version_class.members)
    ids.update(collect_openalex_ids(keys))
    return sorted(ids, key=work_id_order)


def read_gold_identifiers(path: Path) -> list[IdentityRecord]:
    """Read the gold works' own identifiers from the gold source file.

    Rows without a gold OpenAlex id are skipped. A DOI ``10.48550/arxiv.X``
    yields the arXiv id ``X`` besides the DOI itself.

    Raises
    ------
    ValueError:
        Is raised if a line is not a JSON object.
    """
    records: list[IdentityRecord] = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: not a JSON object")
            work_id = row.get("gold_openalex_id")
            if not isinstance(work_id, str) or not work_id:
                continue
            raw_doi = row.get("gold_doi")
            doi = normalise_doi(raw_doi) if isinstance(raw_doi, str) else ""
            is_arxiv_doi = doi.startswith(ARXIV_DOI_PREFIX)
            arxiv_id = doi[len(ARXIV_DOI_PREFIX) :] if is_arxiv_doi else ""
            records.append(IdentityRecord(work_id, doi, arxiv_id))
    return records


def read_different_work_pairs(path: Path) -> set[frozenset[str]]:
    """Read the pairs of OpenAlex ids that a ``different_work`` verdict separates."""
    pairs: set[frozenset[str]] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            gold = str(row["gold"])
            for verdict in row.get("verdicts", []):
                if verdict["verdict"] != DIFFERENT_WORK:
                    continue
                candidate = str(verdict["candidate"])
                if gold.startswith("openalex:") and candidate.startswith("openalex:"):
                    pairs.add(frozenset((gold[9:], candidate[9:])))
    return pairs


class UnionFind:
    """Groups of work ids, joined only if no separated pair would meet.

    Parameters
    ----------
    ids:
        Every work id; each starts as its own group.
    separated:
        Pairs of ids that must never share a group.
    """

    def __init__(
        self, ids: Sequence[str], separated: Collection[frozenset[str]]
    ) -> None:
        self.parent = {i: i for i in ids}
        self.members = {i: {i} for i in ids}
        self.partners: dict[str, set[str]] = defaultdict(set)
        for pair in separated:
            for one, other in (tuple(pair), tuple(pair)[::-1]):
                self.partners[one].add(other)

    def find(self, item: str) -> str:
        """Return the root of ``item``, compressing the path on the way."""
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, first: str, second: str) -> bool | tuple[str, str]:
        """Join the groups of ``first`` and ``second``.

        Returns
        -------
        bool | tuple[str, str]:
            ``True`` if two groups were joined, ``False`` if both already
            share a group, and the separated pair if a verdict blocks the
            union.
        """
        root_a, root_b = self.find(first), self.find(second)
        if root_a == root_b:
            return False
        clash = self.find_clash(self.members[root_a], self.members[root_b])
        if clash is not None:
            return clash
        self.parent[root_b] = root_a
        self.members[root_a] |= self.members.pop(root_b)
        return True

    def find_clash(self, left: set[str], right: set[str]) -> tuple[str, str] | None:
        """Return a separated pair with one id in each group, or ``None``."""
        for one in sorted(left, key=work_id_order):
            hits = self.partners.get(one, set()) & right
            if hits:
                return one, min(hits, key=work_id_order)
        return None

    def groups(self, ids: Sequence[str]) -> list[list[str]]:
        """Return the groups of ``ids``, each sorted, sorted by first member."""
        grouped: dict[str, list[str]] = defaultdict(list)
        for i in ids:
            grouped[self.find(i)].append(i)
        ordered = [sorted(g, key=work_id_order) for g in grouped.values()]
        return sorted(ordered, key=lambda g: work_id_order(g[0]))


def to_bucket(group: Sequence[str]) -> IdentityBucket:
    """Return a sorted group of work ids as a bucket named by its first id."""
    return IdentityBucket(
        BucketId(group[0]), tuple(WorkKey(KeyScheme.OPENALEX, m) for m in group)
    )


def normalised_records(
    works: Sequence[Work], gold_identifiers: Sequence[IdentityRecord]
) -> list[IdentityRecord]:
    """Return the identifier records with normalised ids, in link order."""
    records = [IdentityRecord(w.work_id, w.doi or "", w.arxiv_id or "") for w in works]
    records.extend(gold_identifiers)
    records.sort(key=lambda r: work_id_order(r.work_id))
    return [
        IdentityRecord(
            r.work_id,
            normalise_doi(r.doi) if r.doi else "",
            normalise_arxiv_id(r.arxiv_id) if r.arxiv_id else "",
        )
        for r in records
    ]


def carries_other_doi(records: Sequence[IdentityRecord]) -> set[str]:
    """Return the work ids that carry a DOI other than an arXiv DOI."""
    return {
        r.work_id
        for r in records
        if r.doi and not r.doi.startswith(ARXIV_DOI_PREFIX)
    }


def build_identity_buckets(
    ids: Sequence[str],
    works: Sequence[Work],
    gold_identifiers: Sequence[IdentityRecord] = (),
    separated: Collection[frozenset[str]] = (),
) -> tuple[list[IdentityBucket], BucketSummary]:
    """Group ``ids`` into buckets of the same version and summarise the result.

    Two ids join if they share a DOI, or an arXiv id while neither carries
    a non-arXiv DOI.

    Parameters
    ----------
    ids:
        Every OpenAlex id that must land in a bucket.
    works:
        The corpus works that carry the DOIs and arXiv ids.
    gold_identifiers:
        Extra identifiers of gold works, linked like those of ``works``.
    separated:
        Pairs of ids that must never share a bucket (different-work
        verdicts). A union that would join two groups holding such a pair
        is not applied and is reported in the summary.

    Returns
    -------
    tuple[list[IdentityBucket], BucketSummary]:
        The buckets sorted by bucket id, and the counts. A merge is one
        union that joined two groups that were separate before, counted
        for the scheme of the id that caused it.
    """
    records = normalised_records(works, gold_identifiers)
    journal = carries_other_doi(records)
    groups = UnionFind(ids, separated)
    by_scheme: dict[KeyScheme, dict[str, str]] = {
        KeyScheme.DOI: {},
        KeyScheme.ARXIV: {},
    }
    merges = {KeyScheme.DOI: 0, KeyScheme.ARXIV: 0}
    blocked: list[BlockedLink] = []
    for record in records:
        arxiv_id = "" if record.work_id in journal else record.arxiv_id
        for scheme, value in ((KeyScheme.DOI, record.doi), (KeyScheme.ARXIV, arxiv_id)):
            if not value:
                continue
            first = by_scheme[scheme].setdefault(value, record.work_id)
            outcome = groups.union(first, record.work_id)
            if isinstance(outcome, tuple):
                link = BlockedLink(scheme, value, first, record.work_id, outcome)
                blocked.append(link)
            elif outcome is True:
                merges[scheme] += 1
    buckets = [to_bucket(g) for g in groups.groups(ids)]
    sizes = [len(b.members) for b in buckets]
    summary = BucketSummary(
        buckets=len(buckets),
        merged_groups=sum(1 for s in sizes if s > 1),
        largest_group=max(sizes, default=0),
        merges_by_doi=merges[KeyScheme.DOI],
        merges_by_arxiv=merges[KeyScheme.ARXIV],
        blocked=tuple(blocked),
    )
    return buckets, summary


def build_version_groups(
    buckets: Sequence[IdentityBucket],
    works: Sequence[Work],
    gold_identifiers: Sequence[IdentityRecord] = (),
    separated: Collection[frozenset[str]] = (),
) -> tuple[list[IdentityBucket], int, tuple[BlockedLink, ...]]:
    """Join whole buckets that share an arXiv id into version groups.

    Parameters
    ----------
    buckets:
        The identity buckets of ``build_identity_buckets``.
    works, gold_identifiers, separated:
        As for ``build_identity_buckets``.

    Returns
    -------
    tuple[list[IdentityBucket], int, tuple[BlockedLink, ...]]:
        The version groups of two or more buckets, sorted by group id, the
        number of merges, and the links that a verdict blocked.
    """
    ids = [m.value for b in buckets for m in b.members]
    known = set(ids)
    groups = UnionFind(ids, separated)
    for bucket in buckets:
        for member in bucket.members[1:]:
            groups.union(bucket.bucket_id, member.value)
    first_holder: dict[str, str] = {}
    merges = 0
    blocked: list[BlockedLink] = []
    for record in normalised_records(works, gold_identifiers):
        if not record.arxiv_id or record.work_id not in known:
            continue
        first = first_holder.setdefault(record.arxiv_id, record.work_id)
        outcome = groups.union(first, record.work_id)
        if isinstance(outcome, tuple):
            link = BlockedLink(
                KeyScheme.ARXIV, record.arxiv_id, first, record.work_id, outcome
            )
            blocked.append(link)
        elif outcome:
            merges += 1
    bucket_ids = {b.bucket_id for b in buckets}
    joined = [
        g for g in groups.groups(ids) if sum(1 for i in g if i in bucket_ids) > 1
    ]
    return [to_bucket(g) for g in joined], merges, tuple(blocked)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildIdentityBuckets")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--labels", type=Path, default=None)
    parser.add_argument("--classes", type=Path, default=None)
    parser.add_argument("--gold-source", type=Path, default=None)
    parser.add_argument("--verdicts", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--out-version-groups", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, build the buckets, write them and print the summary.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code.
    """
    args = build_parser().parse_args(argv)
    works = list(read_openalex(args.corpus))
    labels = read_labels(args.labels) if args.labels else []
    classes = read_version_classes(args.classes) if args.classes else []
    gold_ids = read_gold_identifiers(args.gold_source) if args.gold_source else []
    separated = read_different_work_pairs(args.verdicts) if args.verdicts else set()
    ids = collect_all_openalex_ids(works, labels, classes, gold_ids)
    buckets, summary = build_identity_buckets(ids, works, gold_ids, separated)
    write_identity_buckets(args.out, buckets)
    groups, merges, blocked = build_version_groups(buckets, works, gold_ids, separated)
    write_identity_buckets(args.out_version_groups, groups)
    write_bucket_meta(args.out, args.out_version_groups)
    summary = replace(
        summary,
        blocked=summary.blocked + blocked,
        version_groups=len(groups),
        version_merges=merges,
    )
    print(f"buckets: {summary.buckets}")
    print(f"merged groups: {summary.merged_groups}")
    print(f"largest group: {summary.largest_group}")
    print(f"merges via DOI: {summary.merges_by_doi}")
    print(f"merges via arXiv: {summary.merges_by_arxiv}")
    print(f"version groups: {summary.version_groups}")
    print(f"version merges via arXiv: {summary.version_merges}")
    print(f"blocked links: {len(summary.blocked)}")
    for link in summary.blocked:
        print(
            f"  blocked {link.scheme.value} {link.value}: {link.first} + "
            f"{link.second} (different_work: {link.separated[0]} / {link.separated[1]})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
