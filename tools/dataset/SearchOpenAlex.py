"""Search the local OpenAlex index by hand, for human-style judging.

This tool replaces the rate-limited public OpenAlex API for judges who label
reference strings. It is read-only and not part of the pipeline: it calls only
the index search and record lookup of ``citematch.storage.index_store`` and no
decision code. The index is opened from the cache directory given with
``--index-dir`` or, without it, by the environment variable
``CITEMATCH_INDEX_DIR``; the corpus hash
is read from the hash file of the index (or from a file given with
``--corpus-hash-file``), so no corpus has to be at hand.

Subcommands: ``search`` (title words, optional year and author filters),
``biblio`` (volume and first page), ``work`` (one work id) and ``doi`` (one
DOI). Every candidate is printed as one plain-text block with its work id.

Run it by hand with ``uv run --frozen python tools/dataset/SearchOpenAlex.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.constants import CORPUS_HASH_FILE, HASH_KEY, INDEX_DIR_ENV
from citematch.core.contracts import CorpusHash, OpenAlexId, TantivyIndex, Work
from citematch.core.text import (
    author_surname,
    normalise_biblio_token,
    normalise_doi,
    tokenise,
)
from citematch.storage import index_store

# The number of title hits that are fetched before the year and author filters.
SEARCH_POOL = 1000
# A year filter accepts works within this many years of the given year.
SEARCH_YEAR_TOLERANCE = 1


def read_corpus_hash(path: Path) -> CorpusHash:
    """Read the corpus hash from a hash file.

    The file is either the JSON stamp of an index (key ``corpus_hash``) or a
    plain text file that holds only the hash.
    """
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("{"):
        return CorpusHash(str(json.loads(text)[HASH_KEY]))
    return CorpusHash(text)


def format_work(work: Work, score: float | None = None) -> str:
    """Return the plain-text block of one work, with its work id first."""
    authors = ", ".join(work.authors) if work.authors else "-"
    pages = "-"
    if work.first_page:
        pages = work.first_page + (f"-{work.last_page}" if work.last_page else "")
    ids = [
        f"{label}={value}"
        for label, value in (
            ("doi", work.doi),
            ("arxiv", work.arxiv_id),
            ("pubmed", work.pubmed_id),
            ("pmc", work.pmc_id),
            ("issn_l", work.issn_l),
        )
        if value
    ]
    lines = [
        f"{work.work_id}" + (f"  (score {score:.2f})" if score is not None else ""),
        f"  title:   {work.title or '-'}",
        f"  authors: {authors}",
        f"  year:    {work.year if work.year is not None else '-'}",
        f"  venue:   {work.venue or '-'}",
        f"  volume:  {work.volume or '-'}   pages: {pages}",
        f"  ids:     {'  '.join(ids) if ids else '-'}",
        f"  cited_by_count: "
        f"{work.cited_by_count if work.cited_by_count is not None else '-'}",
    ]
    return "\n".join(lines)


def search_works(
    index: TantivyIndex,
    words: str,
    year: int | None,
    author: str | None,
    limit: int,
) -> list[tuple[Work, float | None]]:
    """Search titles by words, then filter by year (+-1) and author surname."""
    hits = index_store.search_title_tokens(
        index, tokenise(words), SEARCH_POOL
    )
    wanted = tokenise(author)[-1:] if author else []
    found: list[tuple[Work, float | None]] = []
    for hit in hits:
        work = hit.work
        if year is not None and (
            work.year is None or abs(work.year - year) > SEARCH_YEAR_TOLERANCE
        ):
            continue
        if wanted and not any(
            author_surname(name) == wanted[0]
            for name in work.authors or ()
        ):
            continue
        found.append((work, hit.score))
        if len(found) == limit:
            break
    return found


def print_blocks(items: Sequence[tuple[Work, float | None]]) -> None:
    """Print the candidates, separated by blank lines, and a count line."""
    for work, score in items:
        print(format_work(work, score))
        print()
    print(f"{len(items)} candidate(s)")


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=None,
        help=f"index cache directory; default: the value of {INDEX_DIR_ENV}",
    )
    parser.add_argument(
        "--corpus-hash-file",
        type=Path,
        default=None,
        help=f"hash file; default: {CORPUS_HASH_FILE} in the index directory",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search", help="title-words search")
    search.add_argument("words")
    search.add_argument("--year", type=int)
    search.add_argument("--author", help="surname of one author")
    search.add_argument("-n", type=int, default=10, help="number of candidates")
    biblio = sub.add_parser("biblio", help="volume and first page lookup")
    biblio.add_argument("--volume", required=True)
    biblio.add_argument("--page", required=True)
    biblio.add_argument("--year", type=int)
    work = sub.add_parser("work", help="one work by id, for example W123")
    work.add_argument("work_id")
    doi = sub.add_parser("doi", help="one work by DOI")
    doi.add_argument("doi")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand; return the exit code (1 if nothing was found)."""
    parser = build_parser()
    args = parser.parse_args(argv)
    from_env = os.environ.get(INDEX_DIR_ENV)
    index_dir: Path | None = args.index_dir or (Path(from_env) if from_env else None)
    if index_dir is None:
        parser.error(f"give --index-dir or set {INDEX_DIR_ENV}")
    hash_file: Path = args.corpus_hash_file or index_dir / CORPUS_HASH_FILE
    index = index_store.load_index(index_dir, read_corpus_hash(hash_file))
    items: list[tuple[Work, float | None]]
    if args.command == "search":
        items = search_works(index, args.words, args.year, args.author, args.n)
    elif args.command == "biblio":
        volume = normalise_biblio_token(args.volume)
        page = normalise_biblio_token(args.page)
        hits = index_store.find_by_biblio(index, volume, page, args.year)
        items = [(w, None) for w in hits]
    elif args.command == "work":
        found = index_store.find_by_work_id(index, OpenAlexId(args.work_id.upper()))
        items = [(found, None)] if found else []
    else:
        items = [
            (w, None)
            for w in index_store.find_all_by_identifier(index, normalise_doi(args.doi))
        ]
    print_blocks(items)
    return 0 if items else 1


if __name__ == "__main__":
    sys.exit(main())
