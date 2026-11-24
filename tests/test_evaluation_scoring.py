"""Contract tests of the shared scoring rule in ``citematch.evaluation.scoring``."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from builders import bib, entry_id
from citematch.core.contracts import (
    BibEntry,
    BucketId,
    Decision,
    DecisionStatus,
    EntryId,
    ErrorInfo,
    ErrorKind,
    GoldLabel,
    IdentityBucket,
    InvariantError,
    KeyScheme,
    VersionClass,
    WorkKey,
)
from citematch.evaluation.scoring import (
    Judge,
    get_bucket_meta_path,
    read_alias_map,
    read_scoring_buckets,
    score,
    wilson,
    write_bucket_meta,
)
from citematch.storage.jsonl import write_identity_buckets


def oa(n: int) -> WorkKey:
    return WorkKey(KeyScheme.OPENALEX, f"W{n}")


def doi(n: int) -> WorkKey:
    return WorkKey(KeyScheme.DOI, f"10.1/{n}")


def ok(n: int, key: WorkKey) -> Decision:
    return Decision(entry_id(n), DecisionStatus.OK, key)


def failed(n: int, status: DecisionStatus) -> Decision:
    info = ErrorInfo(ErrorKind.PERMANENT, "X", "boom")
    error = info if status is DecisionStatus.ERROR else None
    return Decision(entry_id(n), status, None, error=error)


def bucket(name: str, *keys: WorkKey) -> IdentityBucket:
    return IdentityBucket(BucketId(name), tuple(keys))


def flags(rows: Sequence[Any]) -> dict[EntryId, tuple[bool, bool]]:
    return {r.entry_id: (r.is_version_correct, r.is_strict_correct) for r in rows}


def _interval(hits: int, n: int) -> tuple[float, float]:
    interval = wilson(hits, n)
    assert interval is not None
    return interval.low, interval.high


def test_wilson_matches_known_values_for_half_of_ten() -> None:
    # expects: 5 of 10 gives the textbook interval, symmetric around 0.5
    low, high = _interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)
    assert low + high == pytest.approx(1.0)


def test_wilson_of_zero_hits_has_lower_bound_zero() -> None:
    # expects: 0 of 10 gives [0, z^2 / (n + z^2)] = [0, 0.2775]
    low, high = _interval(0, 10)
    assert low == pytest.approx(0.0, abs=1e-12)
    assert high == pytest.approx(0.27753, abs=1e-5)


def test_wilson_of_all_hits_has_upper_bound_one() -> None:
    # expects: 10 of 10 gives [0.7225, 1]
    low, high = _interval(10, 10)
    assert low == pytest.approx(0.72247, abs=1e-5)
    assert high == pytest.approx(1.0, abs=1e-12)


def test_wilson_interval_narrows_with_more_data() -> None:
    # expects: the same proportion on ten times the entries gives a narrower interval
    small = _interval(8, 10)
    large = _interval(80, 100)
    assert large[1] - large[0] < small[1] - small[0]


def test_wilson_of_no_entries_is_none() -> None:
    # expects: an empty denominator gives no interval
    assert wilson(0, 0) is None


def test_score_rejects_a_broken_benchmark_with_invariant_error() -> None:
    # expects: a repeated label, a label for an unknown entry, a missing label, a
    # duplicate entry id, an unknown-entry decision or a repeated decision raise
    # InvariantError
    entries = [bib(0), bib(1)]
    labels = [GoldLabel(entry_id(n), oa(n)) for n in range(2)]

    def run(
        results: list[Decision],
        labels: list[GoldLabel] = labels,
        entries: list[BibEntry] = entries,
    ) -> None:
        score(entries, results, Judge(labels, [], []))

    with pytest.raises(InvariantError):
        run([], labels=[*labels, GoldLabel(entry_id(0), oa(5))])
    with pytest.raises(InvariantError):
        run([], labels=labels[:1])
    with pytest.raises(InvariantError):
        run([], labels=[*labels, GoldLabel(entry_id(7), oa(7))])
    with pytest.raises(InvariantError):
        run([], entries=[*entries, bib(1)])
    with pytest.raises(InvariantError):
        run([ok(7, oa(0))])
    with pytest.raises(InvariantError):
        run([ok(0, oa(0)), ok(0, oa(1))])


def test_key_without_bucket_is_its_own_singleton() -> None:
    # expects: with no buckets an equal key matches and a different key does not, even
    # if both are version-class members
    entries = [bib(0), bib(1)]
    labels = [GoldLabel(entry_id(0), oa(0)), GoldLabel(entry_id(1), oa(1))]
    classes = [VersionClass(oa(1), (oa(11),))]
    results = [ok(0, oa(0)), ok(1, doi(1))]
    rows = score(entries, results, Judge(labels, classes, []))
    assert flags(rows) == {entry_id(0): (True, True), entry_id(1): (False, False)}


def test_member_key_without_bucket_is_a_version_hit_but_not_strict() -> None:
    # expects: with no buckets, a prediction equal to a version-class member key is
    # version-aware correct and strict wrong
    entries = [bib(0)]
    labels = [GoldLabel(entry_id(0), oa(0))]
    classes = [VersionClass(oa(0), (oa(10),))]
    rows = score(entries, [ok(0, oa(10))], Judge(labels, classes, []))
    assert flags(rows) == {entry_id(0): (True, False)}


def test_score_rejects_a_key_in_two_buckets() -> None:
    # expects: a key that lies in two different buckets raises InvariantError
    entries = [bib(0)]
    labels = [GoldLabel(entry_id(0), oa(0))]
    buckets = [bucket("b1", oa(0), doi(0)), bucket("b2", doi(0))]
    with pytest.raises(InvariantError):
        score(entries, [], Judge(labels, [], buckets))




def test_version_group_is_version_aware_but_not_strict() -> None:
    # expects: a journal record in the version group of a preprint gold work is
    # version-aware correct and strict wrong, a second record of the preprint is correct
    # under both, the version group of a class member counts too, and without groups the
    # journal record is wrong under both
    entries = [bib(0), bib(1), bib(2)]
    labels = [GoldLabel(entry_id(n), oa(n)) for n in range(3)]
    buckets = [bucket("W0", oa(0), oa(5)), bucket("W1", oa(1)), bucket("W6", oa(6))]
    classes = [VersionClass(oa(2), (oa(1),))]
    groups = [
        bucket("W0", oa(0), oa(5), oa(9)),
        bucket("W1", oa(1), oa(7)),
    ]
    results = [ok(0, oa(9)), ok(1, oa(5)), ok(2, oa(7))]
    rows = score(entries, results, Judge(labels, classes, buckets, None, groups))
    assert flags(rows) == {
        entry_id(0): (True, False),
        entry_id(1): (False, False),
        entry_id(2): (True, False),
    }
    rows = score(entries, [ok(0, oa(5))], Judge(labels, [], buckets, None, groups))
    assert flags(rows)[entry_id(0)] == (True, True)
    plain = score(entries, results, Judge(labels, classes, buckets))
    assert flags(plain)[entry_id(0)] == (False, False)
    assert flags(plain)[entry_id(2)] == (False, False)


def test_score_rejects_a_key_in_two_version_groups() -> None:
    # expects: a key that lies in two different version groups raises InvariantError
    labels = [GoldLabel(entry_id(0), oa(0))]
    groups = [bucket("W0", oa(0), oa(1)), bucket("W2", oa(2), oa(1))]
    with pytest.raises(InvariantError):
        Judge(labels, [], [], None, groups)


def test_judge_rejects_a_version_group_that_splits_a_bucket() -> None:
    # expects: a version group that holds only part of an identity bucket raises
    # InvariantError, a group of whole buckets is accepted
    labels = [GoldLabel(entry_id(0), oa(0))]
    buckets = [bucket("W0", oa(0), oa(1)), bucket("W2", oa(2))]
    with pytest.raises(InvariantError, match="split"):
        Judge(labels, [], buckets, None, [bucket("W0", oa(0), oa(2))])
    Judge(labels, [], buckets, None, [bucket("W0", oa(0), oa(1), oa(2))])


def _bucket_files(tmp_path: Path) -> tuple[Path, Path]:
    buckets_path = tmp_path / "buckets.jsonl"
    groups_path = tmp_path / "version-groups.jsonl"
    write_identity_buckets(buckets_path, [bucket("W0", oa(0)), bucket("W1", oa(1))])
    write_identity_buckets(groups_path, [bucket("W0", oa(0), oa(1))])
    return buckets_path, groups_path


def test_old_format_buckets_are_read_with_or_without_groups(tmp_path: Path) -> None:
    # expects: buckets without a sidecar are read as before, and the hash of
    # the groups is reported only when groups are given
    buckets_path, groups_path = _bucket_files(tmp_path)
    plain = read_scoring_buckets(buckets_path, None)
    assert len(plain.buckets) == 2 and plain.version_groups == ()
    assert plain.version_groups_sha256 is None
    grouped = read_scoring_buckets(buckets_path, groups_path)
    assert len(grouped.version_groups) == 1
    assert grouped.version_groups_sha256 is not None


def test_marked_buckets_require_their_own_version_groups(tmp_path: Path) -> None:
    # expects: buckets with a sidecar fail without groups, with other groups or
    # after the buckets changed, and pass with the groups the sidecar names
    buckets_path, groups_path = _bucket_files(tmp_path)
    write_bucket_meta(buckets_path, groups_path)
    assert get_bucket_meta_path(buckets_path).exists()
    got = read_scoring_buckets(buckets_path, groups_path)
    assert len(got.version_groups) == 1 and got.version_groups_sha256
    with pytest.raises(InvariantError, match="needs its version groups"):
        read_scoring_buckets(buckets_path, None)
    other = tmp_path / "other-groups.jsonl"
    write_identity_buckets(other, [])
    with pytest.raises(InvariantError, match="are not the version groups"):
        read_scoring_buckets(buckets_path, other)
    write_identity_buckets(buckets_path, [bucket("W0", oa(0), oa(1))])
    with pytest.raises(InvariantError, match="does not match"):
        read_scoring_buckets(buckets_path, groups_path)


def test_alias_counts_as_gold_strict_and_as_member_version_aware() -> None:
    # expects: with an alias map a prediction equal to the new id of the gold id is
    # strict correct, and the new id of a version-class member is version-aware correct
    # only
    entries = [bib(0), bib(1)]
    labels = [GoldLabel(entry_id(0), oa(0)), GoldLabel(entry_id(1), oa(1))]
    classes = [VersionClass(oa(1), (oa(11),))]
    aliases = {oa(0): (oa(100),), oa(11): (oa(110),)}
    results = [ok(0, oa(100)), ok(1, oa(110))]
    rows = score(entries, results, Judge(labels, classes, [], aliases))
    assert flags(rows) == {entry_id(0): (True, True), entry_id(1): (True, False)}
    plain = score(entries, results, Judge(labels, classes, []))
    assert flags(plain) == {entry_id(0): (False, False), entry_id(1): (False, False)}
    assert Judge(labels, classes, [], aliases).n_mapped_gold() == (1, 1)


def test_read_alias_map_skips_rows_without_new_ids(tmp_path: Path) -> None:
    # expects: the reader maps comma-separated new ids, skips an empty row and rejects a
    # repeated old id
    path = tmp_path / "map.tsv"
    path.write_text(
        "old_id\tclass\trecommended_new_ids\nW1\tx\tW2,W3\nW4\ty\t\n", "utf-8"
    )
    assert read_alias_map(path) == {oa(1): (oa(2), oa(3))}
    path.write_text("old_id\trecommended_new_ids\nW1\tW2\nW1\tW3\n", "utf-8")
    with pytest.raises(InvariantError):
        read_alias_map(path)
