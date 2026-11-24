"""Convert an earlier unpublished indexed subset into a plain corpus.

This tool was run by hand, once, to make the dev207 benchmark runnable with
citematch; it is kept for provenance. Its input is not published, the output
is in ``data/dev207``. It is not part of the pipeline and nothing imports
it. The input subset is a gzip-compressed JSONL file whose rows carry extra fields
(layers, normalised title, type, update date) and an ``openalex:`` prefix on
the key. The tool writes a plain, uncompressed ``works.jsonl`` in exactly the
format that ``citematch.storage.openalex.read_openalex`` accepts, keeping
the row order, and reads the result back through that reader as a check.

Field mapping: the work id loses its ``openalex:`` prefix, an empty title
becomes ``null``, and authors, venue, year, DOI, arXiv id and citation count
are copied. The input subset has no PubMed ids. They are taken, optionally, from
the raw OpenAlex parts (``ids.pmid``, with the PubMed URL prefix removed);
without the raw parts the field is ``null``. The PMC id is always ``null``.

This tool takes the PubMed ids of the corpus from the raw parts.

Usage::

    python tools/provenance/ConvertLegacyCorpus.py --subset SUBSET.jsonl.gz \
        --out works.jsonl [--raw-openalex-dir DIR]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from citematch.core.constants import OPENALEX_URL_PREFIX, PUBMED_URL_PREFIX
from citematch.core.contracts import OpenAlexId, Work
from citematch.storage.jsonl import open_atomic_text
from citematch.storage.openalex import read_openalex
from citematch.storage.records import work_to_dict

LEGACY_KEY_PREFIX = "openalex:"


def _opt_str(value: object) -> str | None:
    """Return the value if it is a string, ``None`` if it is ``null``."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"expected a string or null, got {value!r}")
    return value


def _opt_int(value: object) -> int | None:
    """Return the value if it is an integer, ``None`` if it is ``null``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"expected an integer or null, got {value!r}")
    return value


def _opt_authors(value: object) -> tuple[str, ...] | None:
    """Return the authors as a tuple of strings, or ``None`` for ``null``."""
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(a, str) for a in value):
        raise ValueError(f"expected a list of strings or null, got {value!r}")
    return tuple(a for a in value if isinstance(a, str))


def read_pubmed_ids(raw_openalex_dir: Path, wanted: set[str]) -> dict[str, str]:
    """Collect PubMed ids from the raw OpenAlex parts for the wanted works.

    Every ``part_*.gz`` file below ``raw_openalex_dir`` is scanned. A work that
    is not in ``wanted`` or has no ``ids.pmid`` is skipped. The PubMed URL
    prefix is stripped, so the result maps a short work id such as ``W123``
    to a bare PubMed id.
    """
    found: dict[str, str] = {}
    for part in sorted(raw_openalex_dir.glob("**/part_*.gz")):
        with gzip.open(part, "rt", encoding="utf-8") as lines:
            for line in lines:
                raw = json.loads(line)
                work_id = str(raw.get("id", "")).removeprefix(OPENALEX_URL_PREFIX)
                if work_id not in wanted:
                    continue
                ids = raw.get("ids")
                pmid = ids.get("pmid") if isinstance(ids, dict) else None
                if isinstance(pmid, str) and pmid:
                    found[work_id] = pmid.removeprefix(PUBMED_URL_PREFIX)
    return found


def read_legacy_rows(subset: Path) -> Iterator[dict[str, object]]:
    """Yield the rows of the gzip-compressed input subset in file order."""
    with gzip.open(subset, "rt", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("subset row is not a JSON object")
            yield row


def convert_row(row: dict[str, object], pubmed_ids: dict[str, str]) -> Work:
    """Convert one subset row into a ``Work``."""
    key = row["key"]
    if not isinstance(key, str) or not key.startswith(LEGACY_KEY_PREFIX):
        raise ValueError(f"unexpected subset key {key!r}")
    work_id = key.removeprefix(LEGACY_KEY_PREFIX)
    return Work(
        OpenAlexId(work_id),
        title=_opt_str(row.get("title")) or None,
        authors=_opt_authors(row.get("authors")),
        venue=_opt_str(row.get("venue")),
        year=_opt_int(row.get("year")),
        doi=_opt_str(row.get("doi")),
        arxiv_id=_opt_str(row.get("arxiv_id")),
        pubmed_id=pubmed_ids.get(work_id),
        pmc_id=None,
        cited_by_count=_opt_int(row.get("cited_by_count")),
    )


def convert(subset: Path, out: Path, raw_openalex_dir: Path | None) -> tuple[int, int]:
    """Convert the subset, write the OpenAlex data and verify it by reading it back.

    Returns the number of works written and the number with a PubMed id.
    Raises ``ValueError`` if the read-back differs from what was written.
    """
    rows = list(read_legacy_rows(subset))
    pubmed_ids: dict[str, str] = {}
    if raw_openalex_dir is not None:
        wanted = {str(r["key"]).removeprefix(LEGACY_KEY_PREFIX) for r in rows}
        pubmed_ids = read_pubmed_ids(raw_openalex_dir, wanted)
    works = [convert_row(row, pubmed_ids) for row in rows]
    with open_atomic_text(out) as stream:
        for work in works:
            stream.write(json.dumps(work_to_dict(work), ensure_ascii=False))
            stream.write("\n")
    if list(read_openalex(out)) != works:
        raise ValueError("the OpenAlex data read back differs from the converted works")
    return len(works), sum(1 for w in works if w.pubmed_id is not None)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="ConvertLegacyCorpus")
    parser.add_argument("--subset", type=Path, required=True, help="pool_0000.jsonl.gz")
    parser.add_argument("--out", type=Path, required=True, help="works.jsonl to write")
    parser.add_argument(
        "--raw-openalex-dir",
        type=Path,
        default=None,
        help="raw OpenAlex parts directory, searched for part_*.gz (PubMed ids)",
    )
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, convert the subset and print a one-line report."""
    args = build_parser().parse_args(argv)
    count, with_pubmed = convert(args.subset, args.out, args.raw_openalex_dir)
    print(f"works: {count}, with pubmed id: {with_pubmed}, read-back OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
