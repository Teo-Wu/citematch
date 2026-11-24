"""Near-neighbour closeness of target works and their version sets.

The synthetic reference set draws its target works so that the hardest
distractor in the corpus is spread evenly: a target whose nearest other work
has a very different title is easy, one whose nearest other work has almost
the same title (and perhaps the same first author) is hard. This module holds
the pure rules of that measurement; the tool that drives it over the index is
``tools/dataset/SampleSyntheticTargets.py``.

The version set of a target is the set of corpus records that denote the
same work, and that therefore are neither a distractor nor, when the target is
hidden from the corpus, allowed to stay visible. It holds the identifier twins
(records sharing a normalised DOI or a normalised arXiv id, the same-version
and the version layer of the identity buckets, and records whose DOI extends a
member DOI with a suffix, such as a supplement) and the duplicate records (an
overlapping or unknown author set, years at most a few apart and a nearly
identical title). The relation is closed transitively over the records seen.

Every random choice is a keyed BLAKE2b hash of the seed, the purpose and the
item, so a choice never depends on the order in which items are processed.

The module depends only on the core and storage packages.


Two rules decide whether two records are the same work, on purpose, because
they serve two jobs and the first is frozen (``SameWorkRule``):

``EXACT`` finds the duplicate records of a gold work for the silver set
(``tools/dataset/BuildDuplicateClasses.py``). Two records are the same work if
they have the same normalised title and the same folded surname of the first
author, and, if a year window is given, years at most that far apart. It never
guesses: a missing title, first author or (with a window) year is no
duplicate, and a generic title (``is_generic_title``) names no single work.
The silver numbers depend on this rule, so it must not change.

``LOOSE`` builds the version set of a synthetic target. Two records are the
same work if their years are at most ``CLOSENESS_DUPLICATE_YEAR_GAP`` apart,
the content-word Jaccard of their titles reaches
``CLOSENESS_DUPLICATE_TITLE_JACCARD``, and their author sets overlap or one of
them is unknown. It is looser because a copy of a hidden target left visible in
the corpus would spoil the set, so a version set that is too small is worse
than one that is too big. The DOI supplement test (``is_doi_extension``)
belongs to this rule.
"""

from __future__ import annotations

import enum
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from citematch.core.constants import (
    ARXIV_DOI_ID_PREFIX,
    CLOSENESS_AUTHOR_OVERLAP,
    CLOSENESS_BM25_LIMIT,
    CLOSENESS_DUPLICATE_TITLE_JACCARD,
    CLOSENESS_DUPLICATE_YEAR_GAP,
    CLOSENESS_GENERIC_ORGANISATION_WORDS,
    CLOSENESS_HIGH_EDGE,
    CLOSENESS_LOW_EDGE,
    CLOSENESS_ORGANISATION_PREFIX,
    CLOSENESS_ORGANISATION_WORDS,
    CLOSENESS_UNKNOWN_AUTHOR_MIN_TITLE_WORDS,
    DOI_SUFFIX_SEPARATORS,
    DUPLICATE_MIN_TITLE_WORDS,
    DUPLICATE_STOPWORDS,
    DUPLICATE_YEAR_WINDOW,
)
from citematch.core.contracts import (
    OpenAlexId,
    TantivyIndex,
    Work,
    openalex_id_order,
)
from citematch.core.keyed_hash import get_hash_key
from citematch.core.text import (
    author_surname,
    get_content_words,
    get_jaccard,
    normalise_arxiv_id,
    normalise_doi,
    normalise_title,
    tokenise,
)
from citematch.storage import index_store

# A function that returns every corpus work carrying one normalised DOI or
# arXiv id; it is ``index_store.find_all_by_identifier`` bound to an index.
IdentifierLookup = Callable[[str], Sequence[Work]]


class SameWorkRule(enum.StrEnum):
    """The two rules for "these two records are the same work"."""

    EXACT = "exact"
    LOOSE = "loose"


class ClosenessBin(enum.StrEnum):
    """The four closeness bins of a target.

    ``B0`` has a nearest neighbour with a content-word Jaccard below the low
    edge, ``B1`` one between the low and the high edge, ``B2`` one at or above
    the high edge with another first author, and ``B3`` one at or above the
    high edge with the same first author.
    """

    B0 = "B0"
    B1 = "B1"
    B2 = "B2"
    B3 = "B3"


@dataclass(frozen=True)
class Closeness:
    """The closeness of a target to the nearest work outside its version set.

    ``value`` is the highest content-word Jaccard of the target title with
    any remaining candidate (0.0 if no candidate remains), ``neighbour`` the
    candidate that reaches it (the lowest work id among ties, ``None`` if no
    candidate remains), and ``closeness_bin`` the bin of the target.
    """

    value: float
    neighbour: Work | None
    closeness_bin: ClosenessBin


def is_generic_title(title: str) -> bool:
    """Tell whether a title has too few content words to identify a work."""
    words = [
        w for w in normalise_title(title).split() if w not in DUPLICATE_STOPWORDS
    ]
    return len(words) < DUPLICATE_MIN_TITLE_WORDS


def first_author_surname(work: Work) -> str | None:
    """Return the folded surname of the first author, or ``None`` if unknown."""
    if not work.authors:
        return None
    return author_surname(work.authors[0])


def is_exact_duplicate(
    gold: Work, other: Work, window: int | None = DUPLICATE_YEAR_WINDOW
) -> bool:
    """Tell whether ``other`` is a duplicate record of the ``gold`` work.

    The two must be different records with the same normalised title, the
    same first-author surname and, if ``window`` is set, years at most
    ``window`` apart. Missing title or first author on either side means no,
    and so does a missing year when ``window`` is set.
    """
    if other.work_id == gold.work_id:
        return False
    if not gold.title or not other.title:
        return False
    if normalise_title(gold.title) != normalise_title(other.title):
        return False
    surname = first_author_surname(gold)
    if surname is None or surname != first_author_surname(other):
        return False
    if window is None:
        return True
    if gold.year is None or other.year is None:
        return False
    return abs(gold.year - other.year) <= window


def get_author_key(name: str) -> str | None:
    """Return the comparison key of one author name, or ``None`` if it has none.

    A name with a word of ``CLOSENESS_ORGANISATION_WORDS`` names a
    collaboration or organisation; its key is the organisation prefix
    followed by its folded words without the generic organisation words, so
    that "The ATLAS Collaboration" and "ATLAS collaboration" meet. Every
    other name is keyed by its folded surname (``core.text.author_surname``),
    so initials and the order of given name and surname do not matter.
    """
    words = tokenise(name)
    if any(word in CLOSENESS_ORGANISATION_WORDS for word in words):
        kept = [w for w in words if w not in CLOSENESS_GENERIC_ORGANISATION_WORDS]
        return CLOSENESS_ORGANISATION_PREFIX + " ".join(kept or words)
    return author_surname(name)


def get_author_keys(authors: Sequence[str] | None) -> frozenset[str]:
    """Return the set of author keys of a work, ignoring the author order."""
    keys = (get_author_key(name) for name in authors or ())
    return frozenset(key for key in keys if key)


def get_first_author_key(work: Work) -> str | None:
    """Return the key of the first author of a work, or ``None`` if it has none."""
    for name in work.authors or ():
        if key := get_author_key(name):
            return key
    return None


def is_latin_written(authors: Sequence[str]) -> bool:
    """Tell whether any author name has a letter of the Latin script."""
    return any(
        char.isalpha() and unicodedata.name(char, "").startswith("LATIN")
        for name in authors
        for char in name
    )


def get_comparable_author_keys(work: Work) -> frozenset[str] | None:
    """Return the person keys of a work for the overlap test, or ``None``.

    Organisation keys are left out, because a record often adds or drops a
    collaboration or a funding agency. The author set is unknown (``None``)
    if the work has no author, if every name is written without a Latin
    letter (so it cannot be compared with a transliterated record), or if no
    person key remains.
    """
    authors = work.authors or ()
    if not authors or not is_latin_written(authors):
        return None
    keys = frozenset(
        key
        for key in get_author_keys(authors)
        if not key.startswith(CLOSENESS_ORGANISATION_PREFIX)
    )
    return keys or None


def is_author_set_overlap(first: Work, second: Work) -> bool:
    """Tell whether the whole author sets of two works overlap enough.

    The sets are those of ``get_comparable_author_keys``. The overlap is the
    number of shared keys divided by the size of the smaller set, so a record
    whose author list was cut short still matches the full one. A work with
    an unknown author set never overlaps.
    """
    first_keys = get_comparable_author_keys(first)
    second_keys = get_comparable_author_keys(second)
    if first_keys is None or second_keys is None:
        return False
    smaller = min(len(first_keys), len(second_keys))
    return len(first_keys & second_keys) / smaller >= CLOSENESS_AUTHOR_OVERLAP


def is_duplicate_record(first: Work, second: Work) -> bool:
    """Tell whether two records are duplicates of one work.

    They are if their years are at most ``CLOSENESS_DUPLICATE_YEAR_GAP``
    apart, the content-word Jaccard of their titles reaches
    ``CLOSENESS_DUPLICATE_TITLE_JACCARD``, and either their author sets
    overlap (``is_author_set_overlap``) or the author set of one of them is
    unknown (``is_unknown_author_duplicate``). A missing year does not
    separate the records, because a version set that is too small would
    leave a copy of a hidden target visible.
    """
    if (
        first.year is not None
        and second.year is not None
        and abs(first.year - second.year) > CLOSENESS_DUPLICATE_YEAR_GAP
    ):
        return False
    title_jaccard = get_jaccard(
        get_content_words(first.title), get_content_words(second.title)
    )
    if title_jaccard < CLOSENESS_DUPLICATE_TITLE_JACCARD:
        return False
    return is_author_set_overlap(first, second) or is_unknown_author_duplicate(
        first, second
    )


def is_unknown_author_duplicate(first: Work, second: Work) -> bool:
    """Tell whether an unknown author set lets two records count as duplicates.

    This holds if the author set of either record is unknown and both titles
    have at least ``CLOSENESS_UNKNOWN_AUTHOR_MIN_TITLE_WORDS`` content words.
    A generic title such as "Introduction" names too many different works to
    match without authors. Title and year are checked by
    ``is_duplicate_record``, not here.
    """
    if not (
        get_comparable_author_keys(first) is None
        or get_comparable_author_keys(second) is None
    ):
        return False
    return (
        min(
            len(get_content_words(first.title)),
            len(get_content_words(second.title)),
        )
        >= CLOSENESS_UNKNOWN_AUTHOR_MIN_TITLE_WORDS
    )


def is_doi_extension(first: Work, second: Work) -> bool:
    """Tell whether the DOI of one work extends the DOI of the other.

    A supplement or a component of an article gets the article DOI followed
    by a separator and a suffix (``10.1364/oe.14.002385.m002``,
    ``10.1/x/supp``); such a record is a twin of the article. The test is
    symmetric, and works without a DOI never extend one another.
    """
    if not first.doi or not second.doi:
        return False
    first_doi = normalise_doi(first.doi)
    second_doi = normalise_doi(second.doi)
    shorter, longer = sorted((first_doi, second_doi), key=len)
    if not shorter or len(shorter) == len(longer):
        return False
    return longer.startswith(shorter) and longer[len(shorter)] in DOI_SUFFIX_SEPARATORS


def is_same_work(
    first: Work,
    second: Work,
    rule: SameWorkRule,
    window: int | None = DUPLICATE_YEAR_WINDOW,
) -> bool:
    """Tell whether two records are the same work under one of the rules.

    ``window`` is the year window of the ``EXACT`` rule; the ``LOOSE`` rule
    has its own fixed year gap.
    """
    if rule is SameWorkRule.EXACT:
        return is_exact_duplicate(first, second, window)
    return is_duplicate_record(first, second)


def get_identifiers(work: Work) -> frozenset[str]:
    """Return the normalised DOI and arXiv ids of a work.

    An arXiv DOI (``10.48550/arxiv.X``) also gives the arXiv id ``X``, so a
    record that carries only the arXiv DOI meets one that carries only the
    arXiv id. DOIs start with ``10.`` and arXiv ids do not, so the two kinds
    never collide in one set.
    """
    identifiers: set[str] = set()
    if work.doi:
        doi = normalise_doi(work.doi)
        identifiers.add(doi)
        if doi.startswith(ARXIV_DOI_ID_PREFIX):
            identifiers.add(normalise_arxiv_id(doi[len(ARXIV_DOI_ID_PREFIX) :]))
    if work.arxiv_id:
        identifiers.add(normalise_arxiv_id(work.arxiv_id))
    return frozenset(i for i in identifiers if i)


def get_version_set(
    target: Work, candidates: Iterable[Work], lookup: IdentifierLookup
) -> dict[OpenAlexId, Work]:
    """Return the version set of a target, the target itself included.

    Starting from the target, a work joins the set if it shares an
    identifier with a member (the lookup finds those in the whole corpus) or
    if it is a candidate that is a duplicate record of a member
    (``is_same_work`` with ``SameWorkRule.LOOSE``) or whose DOI
    extends the DOI of a member
    (``is_doi_extension``). The step repeats until nothing joins, so the
    relation is closed transitively over the corpus works reached by
    identifier and over the given candidates, with one exception: a record
    that joined as a duplicate only because an author set was unknown is not
    itself searched for further duplicates.

    Parameters
    ----------
    target:
        The target work.
    candidates:
        The near neighbours of the target that may be duplicate records.
    lookup:
        Returns every corpus work that carries one identifier.

    Returns
    -------
    dict[OpenAlexId, Work]:
        The members of the version set by work id, ordered by work id.
    """
    members: dict[OpenAlexId, Work] = {target.work_id: target}
    pool = {work.work_id: work for work in candidates}
    looked_up: set[str] = set()
    # Each pending member carries whether duplicates of it are searched. A
    # record that joined only because an author set was unknown is not
    # searched further, so author-less records cannot chain a generic title
    # into a long run of unrelated works.
    pending: list[tuple[Work, bool]] = [(target, True)]
    while pending:
        member, is_searched = pending.pop()
        joined: list[tuple[Work, bool]] = []
        for identifier in sorted(get_identifiers(member) - looked_up):
            looked_up.add(identifier)
            joined.extend((work, True) for work in lookup(identifier))
        for work in pool.values():
            if work.work_id in members:
                continue
            if is_doi_extension(member, work):
                joined.append((work, True))
            elif is_searched and is_same_work(member, work, SameWorkRule.LOOSE):
                joined.append((work, is_author_set_overlap(member, work)))
        for work, is_work_searched in joined:
            if work.work_id not in members:
                members[work.work_id] = work
                pending.append((work, is_work_searched))
    return dict(sorted(members.items(), key=lambda item: openalex_id_order(item[0])))


def get_index_candidates(index: TantivyIndex, target: Work) -> dict[OpenAlexId, Work]:
    """Return the retrieved candidates of a target, without the target itself.

    The candidates are the works with the exact title key of the target plus
    the best ``CLOSENESS_BM25_LIMIT`` BM25 hits for its title. A target that
    is not in the index (a fabricated work) gets the same search.
    """
    neighbours: dict[OpenAlexId, Work] = {}
    if target.title:
        for work in index_store.find_by_title_key(index, normalise_title(target.title)):
            neighbours[work.work_id] = work
        hits = index_store.search_title_tokens(
            index, tokenise(target.title), CLOSENESS_BM25_LIMIT
        )
        for hit in hits:
            neighbours.setdefault(hit.work.work_id, hit.work)
    neighbours.pop(target.work_id, None)
    return neighbours


def get_bin(value: float, is_same_first_author: bool) -> ClosenessBin:
    """Return the closeness bin of a closeness value and a first-author flag."""
    if value < CLOSENESS_LOW_EDGE:
        return ClosenessBin.B0
    if value < CLOSENESS_HIGH_EDGE:
        return ClosenessBin.B1
    return ClosenessBin.B3 if is_same_first_author else ClosenessBin.B2


def get_closeness(
    target: Work, candidates: Iterable[Work], version_set: Mapping[OpenAlexId, Work]
) -> Closeness:
    """Return the closeness of a target to its candidates outside the version set.

    The closeness is the highest content-word Jaccard of the target title with
    any candidate that is not in the version set. Among equal values the
    candidate with the lowest work id is the neighbour. The bin is ``B3`` at
    or above the high edge if the neighbour has the same first-author key as
    the target, and ``B2`` otherwise (also when either has no author).
    """
    target_words = get_content_words(target.title)
    best_value = 0.0
    best: Work | None = None
    ordered = sorted(candidates, key=lambda work: openalex_id_order(work.work_id))
    for work in ordered:
        if work.work_id in version_set:
            continue
        value = get_jaccard(target_words, get_content_words(work.title))
        if best is None or value > best_value:
            best_value, best = value, work
    target_first = get_first_author_key(target)
    is_same = (
        best is not None
        and target_first is not None
        and get_first_author_key(best) == target_first
    )
    return Closeness(best_value, best, get_bin(best_value, is_same))


def get_bin_quotas(
    total: int, bins: Iterable[ClosenessBin] = tuple(ClosenessBin)
) -> dict[ClosenessBin, int]:
    """Split a class target into equal quotas over the given bins.

    The remainder of the division goes one each to the bins from ``B0``
    upwards, because the low bins have the largest pools. Bins that are not
    given get no quota.
    """
    given = set(bins)
    chosen = [b for b in ClosenessBin if b in given]
    base, remainder = divmod(total, len(chosen))
    return {b: base + (1 if i < remainder else 0) for i, b in enumerate(chosen)}


def get_filled_quotas(
    quotas: Mapping[ClosenessBin, int], available: Mapping[ClosenessBin, int]
) -> dict[ClosenessBin, int]:
    """Return how many works each bin yields when short bins pass on their gap.

    Only the bins of ``quotas`` take part. They are filled from the highest
    bin down to the lowest. A bin takes its quota plus the gap passed on by the
    bin above it, but at most the works it has; what it cannot take passes on
    to the next bin. A gap left after the lowest bin is lost, so the sum of the
    result falls short of the sum of the quotas only if all bins together have
    too few works.
    """
    bins = [b for b in ClosenessBin if b in quotas]
    filled: dict[ClosenessBin, int] = {}
    gap = 0
    for closeness_bin in reversed(bins):
        wanted = quotas[closeness_bin] + gap
        filled[closeness_bin] = min(wanted, available.get(closeness_bin, 0))
        gap = wanted - filled[closeness_bin]
    return {b: filled[b] for b in bins}


def choose_keyed[T](
    items: Sequence[T],
    count: int,
    seed: int,
    purpose: str,
    get_item: Callable[[T], str],
) -> list[T]:
    """Return the ``count`` items with the lowest keyed hash, in key order.

    Fewer items are returned if there are fewer than ``count``.
    """
    ordered = sorted(
        items, key=lambda item: get_hash_key(seed, purpose, get_item(item))
    )
    return ordered[:count]


def split_present_absent[T](
    items: Sequence[T], seed: int, purpose: str, get_item: Callable[[T], str]
) -> tuple[list[T], list[T]]:
    """Split items into a present and an absent half by a keyed hash.

    The items are ordered by their keyed hash; the first half (rounded up)
    is present, the rest absent. Both lists keep the key order.
    """
    ordered = choose_keyed(items, len(items), seed, purpose, get_item)
    cut = len(ordered) - len(ordered) // 2
    return ordered[:cut], ordered[cut:]
