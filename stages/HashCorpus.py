"""Hash the corpus once (rule ``corpus_hash``).

This is a thin script. It parses the command line, streams the OpenAlex data
through ``storage.openalex`` and writes the hash to a file. It contains no
pipeline logic and imports no other step. Run it with ``uv run``, as the
Snakefile does.

The index is stamped with this hash when it is built, and every chunk job
compares the stamp with the hash read from this file, so the large OpenAlex data
is read once per run and not once per chunk.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.storage.openalex import hash_openalex, write_corpus_hash
from citematch.storage.stage_io import prepare_output, run_stage


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="HashCorpus")
    parser.add_argument(
        "--openalex",
        type=Path,
        required=True,
        help="an OpenAlex file, or a directory of *.jsonl / *.jsonl.gz chunks",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="processes that hash chunks in parallel; the hash does not change",
    )
    return parser


def run(args: argparse.Namespace) -> int:
    """Run the job of this script with the parsed arguments."""
    corpus_hash = hash_openalex(args.openalex, args.workers)
    prepare_output(args.out)
    write_corpus_hash(args.out, corpus_hash)
    return 0


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, run the job and return the process exit code."""
    return run_stage(__file__, build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
