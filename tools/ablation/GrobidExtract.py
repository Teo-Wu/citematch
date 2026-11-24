"""Extract extraction fields with GROBID instead of the LLM, for one ablation only.

This is an ablation tool, not part of the pipeline, and deliberately kept
apart from it (``tools/ablation/``): it exists to measure how retrieval
behaves with a weaker, non-LLM extractor, the CRF parser GROBID that the
original unarXive code used. It replaces only the extraction step. The
GROBID client and the reply parsing live in ``citematch.linking.grobid``,
which ``tools/evaluation/RuntimeLatency.py`` uses as well. It reads the prep
files of a run directory, sends every raw reference string to a
running GROBID server (``/api/processCitation``), and writes
``results/extract/<year>/<chunk>/extractions.jsonl`` in the pipeline's format,
so that ``stages/Retrieve.py`` runs on it unchanged.

Fairness rules:

- No consolidation (``consolidateCitations=0``): GROBID would otherwise look
  the reference up at CrossRef and fill in identifiers and titles from
  outside, which would leak into a benchmark whose identifiers are masked.
- The title is taken from the analytic level (``title level="a"``, the cited
  paper); only if there is none, from the monograph level (a book). A title
  that is empty, a placeholder of ``PLACEHOLDER_TITLES`` or venue-like
  (``core.text.is_venue_like``) gives NO_RESULT, as on the LLM path;
  the NO_RESULT keeps the authors, venue and year, as on the LLM path.
- Authors are "Forename Surname" strings; the year is the first four-digit
  year of the date; the venue is the journal or monograph title.

Every GROBID reply (the TEI text) is cached per SHA-256 of the raw string in
``--cache-dir``, so a repeated run sends no request. A failed request becomes
an ERROR row for that entry. The server is not started here; run one, for
example ``docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.2``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from citematch.core.contracts import ExtractStatus
from citematch.linking.grobid import extract_entry_with_grobid
from citematch.storage.jsonl import read_bib_entries, write_extractions


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="GrobidExtract")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--grobid-url", default="http://localhost:8070")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    return parser


def main(argv: Sequence[str]) -> int:
    """Extract every prep chunk of ``--run-dir`` with GROBID.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code: 1 if any entry failed, else 0.
    """
    args = build_parser().parse_args(argv)
    prep_root = args.run_dir / "results" / "prep"
    failed = 0
    for prep in sorted(prep_root.glob("*/*/entries.jsonl")):
        entries = read_bib_entries(prep)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            extractions = list(
                pool.map(
                    lambda e: extract_entry_with_grobid(
                        e, args.grobid_url, args.cache_dir
                    ),
                    entries,
                )
            )
        out = args.run_dir / "results" / "extract" / prep.relative_to(prep_root)
        out = out.with_name("extractions.jsonl")
        out.parent.mkdir(parents=True, exist_ok=True)
        write_extractions(out, extractions)
        counts = {
            s: sum(1 for c in extractions if c.status is s) for s in ExtractStatus
        }
        failed += counts[ExtractStatus.ERROR]
        summary = ", ".join(f"{s.value} {n}" for s, n in counts.items())
        print(f"{prep.relative_to(prep_root).parent}: {summary}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
