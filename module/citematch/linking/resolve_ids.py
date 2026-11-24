"""Shortcut that resolves entries directly from a DOI or arXiv id.

Many references contain a DOI or an arXiv identifier. If the index knows
that identifier, the cited work is known without calling the language
model or searching, which saves cost and is more reliable. This step runs
before extraction, and the configuration can switch it off so that the
decision can be evaluated on its own.

The identifiers are taken first from the ``contained_arXiv_ids`` and
``contained_links`` that unarXive already found in the entry (carried by
``BibEntry``), and only then from the raw text. DOIs are also
extracted from the contained links. This is an intended improvement over
unarXive's original, which never effectively did so.

Trust order: a DOI is tried before an arXiv id. Because
contained identifiers come before the raw text, the order is: DOIs of the
contained links, contained arXiv ids, DOIs of the raw text, arXiv ids of
the raw text. (The contract test ``test_contained_ids_win_over_raw_text`` pins this
order; unarXive's matcher tried every DOI, also those of the raw text, before
any arXiv id.) An
identifier that is held by more than one work of the corpus is ambiguous and is
skipped, and the next
identifier is tried; so an entry is only resolved by an identifier that
names exactly one work. An identifier that normalises to the empty string
is skipped as well.

Input: the entries of a chunk and the index. Output: the resolved works,
one record only for each entry that was resolved.

A hit is trusted without a title check only if the identifier names exactly
one work. The bypass is off on the benchmarks, whose identifiers are masked.
"""

from __future__ import annotations

from collections.abc import Sequence

from citematch.core.config import PipelineConfig
from citematch.core.constants import ARXIV_DOI_ID_PREFIX, ARXIV_HINT, DOI_HINT
from citematch.core.contracts import BibEntry, ResolvedWork, TantivyIndex
from citematch.core.text import normalise_arxiv_id, normalise_doi
from citematch.storage.index_store import find_all_by_identifier


def resolve_entry(entry: BibEntry, index: TantivyIndex) -> ResolvedWork | None:
    """Try to resolve one entry by its DOI or arXiv id.

    Parameters
    ----------
    entry:
        The entry whose raw text is searched for identifiers.
    index:
        The index in which the identifier is looked up.

    Returns
    -------
    ResolvedWork | None:
        The resolved work, or ``None`` if no identifier was found or the
        index does not know it.
    """
    for identifier in dict.fromkeys(_identifiers(entry)):
        # An identifier that normalises to nothing is never looked up.
        if not identifier:
            continue
        works = find_all_by_identifier(index, identifier)
        # An identifier of several works is ambiguous: skip it.
        if len(works) == 1:
            return ResolvedWork(entry.entry_id, works[0])
    return None


def resolve_batch(
    config: PipelineConfig, entries: Sequence[BibEntry], index: TantivyIndex
) -> Sequence[ResolvedWork]:
    """Resolve the entries of one chunk.

    Parameters
    ----------
    config:
        Its ``use_resolve_ids`` flag decides whether anything is done.
    entries:
        The entries of one chunk.
    index:
        The opened index of the corpus.

    Returns
    -------
    Sequence[ResolvedWork]:
        Only the entries that were resolved; empty if the shortcut is
        disabled. This function raises no per-entry ``ItemError`` and
        isolates none, so an entry that cannot be resolved simply stays
        unresolved and goes on to extraction.

    Index or I/O failures are not per-entry problems. They propagate
    unchanged to the caller.
    """
    if not config.use_resolve_ids:
        return []
    resolved = (resolve_entry(entry, index) for entry in entries)
    return [work for work in resolved if work is not None]


def _identifiers(entry: BibEntry) -> list[str]:
    """Yield the identifiers of an entry in order of trust.

    What unarXive found (DOIs of the contained links, then the contained
    arXiv ids) comes before what the raw text yields (DOIs, then arXiv
    ids). Within one source a DOI is tried before an arXiv id; across the
    sources contained ids win over the raw text (a contained arXiv id beats a
    DOI of the raw text).

    Every arXiv id is tried first as its DataCite DOI (``10.48550/arxiv.``
    plus the id), which names exactly the arXiv record of the paper, and only
    then as a bare arXiv id. OpenAlex often carries an arXiv id on two
    records, the preprint and the journal version; as a bare id it is then
    ambiguous and skipped, which lost most old-style ids (``quant-ph/0409127``).
    """
    contained_dois = [
        normalise_doi(match.group(0))
        for link in entry.contained_links
        for match in DOI_HINT.finditer(link)
    ]
    contained_arxiv = [normalise_arxiv_id(item) for item in entry.contained_arxiv_ids]
    raw_dois = [normalise_doi(m.group(0)) for m in DOI_HINT.finditer(entry.raw)]
    raw_arxiv = [normalise_arxiv_id(m.group(0)) for m in ARXIV_HINT.finditer(entry.raw)]
    return [
        *contained_dois,
        *_with_datacite_doi(contained_arxiv),
        *raw_dois,
        *_with_datacite_doi(raw_arxiv),
    ]


def _with_datacite_doi(arxiv_ids: list[str]) -> list[str]:
    """Put the DataCite DOI of every non-empty arXiv id before the id itself."""
    return [
        form
        for arxiv_id in arxiv_ids
        for form in ([ARXIV_DOI_ID_PREFIX + arxiv_id, arxiv_id] if arxiv_id else [""])
    ]
