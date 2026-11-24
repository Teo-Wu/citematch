"""Prepare the bibliography entries of one input chunk (rule ``prep``).

This is a thin script. It parses the command line, reads the input files
through ``storage``, calls the batch function of ``integration.prep``, and
writes the output file. It contains no pipeline logic and imports no
other step. Run it with ``uv run``, as the Snakefile does.

Why this step exists: it keeps the pipeline clean. The stages in between
(``resolve_ids``, ``extract``, ``retrieve``, ``match``) only get the data
they need for their task, one simple record per reference (id, raw text,
arXiv ids, links), and know nothing about unarXive's file layout. All the
complexity of fitting into the unarXive pipeline sits in two places: this
step, which reads unarXive's format, and ``Export``, which writes it back.
It is not a technical necessity; the same reading could be done inside
``resolve_ids``.

This script has no halt contract: it never raises ``StageHaltError``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.integration.prep import prepare_chunk
from citematch.storage.jsonl import write_bib_entries
from citematch.storage.stage_io import prepare_output, run_stage


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="Prep")
    parser.add_argument("--chunk", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def run(args: argparse.Namespace) -> int:
    """Run the job of this script with the parsed arguments."""
    prepare_output(args.out)
    entries = prepare_chunk(args.chunk)
    write_bib_entries(args.out, entries)
    return 0


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, run the job and return the process exit code."""
    return run_stage(__file__, build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
