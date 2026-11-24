"""Write the output chunk with filled ids (rule ``export``).

This is a thin script. It parses the command line, reads the input files
through ``storage``, calls the batch function of ``integration.export``, and
writes the output chunk file, a copy of the input chunk with the
``ids`` of every bibliography entry filled. It contains no pipeline logic
and imports no other step. Run it with ``uv run``, as the Snakefile does.

Why this step exists: it is the counterpart of ``Prep``. The stages in
between only work on simple per-reference records and know nothing about
unarXive's file layout. This step puts their result back into that layout,
so that the next unarXive stage (``extend_matched.py``) can read the output
unchanged. Together, ``Prep`` and ``Export`` hold all the complexity of
fitting into the unarXive pipeline.

This script has no halt contract: it never raises ``StageHaltError``.

The identifiers are written in unarXive's own forms, see
``integration/export.py``. Every entry gets all six ids keys, empty where the
decision is an error or no match. A missing, repeated or unknown decision row
makes the script fail before anything is written.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.integration.export import build_links, write_chunk
from citematch.storage.index_store import load_index
from citematch.storage.jsonl import read_bib_entries, read_decisions
from citematch.storage.openalex import read_corpus_hash
from citematch.storage.stage_io import prepare_output, run_stage


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="Export")
    parser.add_argument("--chunk", type=Path, required=True)
    parser.add_argument("--entries", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def run(args: argparse.Namespace) -> int:
    """Run the job of this script with the parsed arguments."""
    prepare_output(args.out)
    entries = read_bib_entries(args.entries)
    results = read_decisions(args.decisions)
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    links = build_links(entries, results, index)
    write_chunk(args.chunk, links, args.out)
    return 0


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, run the job and return the process exit code."""
    return run_stage(__file__, build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
