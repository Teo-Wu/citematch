"""Resolve entries by DOI or arXiv id (rule ``resolve_ids``).

This is a thin script. It parses the command line, reads the input files
through ``storage``, calls the batch function of
``linking.resolve_ids``, and writes the output file. It contains no
pipeline logic and imports no other step. Run it with ``uv run``, as the
Snakefile does.

A bypass hit is trusted without a title check only if the identifier names
exactly one work.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.linking.resolve_ids import resolve_batch
from citematch.storage.index_store import load_index
from citematch.storage.jsonl import load_config, read_bib_entries, write_resolved
from citematch.storage.openalex import read_corpus_hash
from citematch.storage.stage_io import prepare_output, run_stage


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="ResolveIds")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--entries", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def run(args: argparse.Namespace) -> int:
    """Run the job of this script with the parsed arguments."""
    prepare_output(args.out)
    config = load_config(args.config)
    entries = read_bib_entries(args.entries)
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    write_resolved(args.out, resolve_batch(config, entries, index))
    return 0


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, run the job and return the process exit code."""
    return run_stage(__file__, build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
