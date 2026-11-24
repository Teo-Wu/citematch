"""Extract bibliographic fields with the language model (rule ``extract``).

This is a thin script. It parses the command line, reads the input files
through ``storage``, calls the batch function of ``linking.extract``,
and writes the output file. It contains no pipeline logic and imports no
other step. Run it with ``uv run``, as the Snakefile does.

On ``StageHaltError`` the script writes the rows carried by the error
(``rows``) to ``<out>.halted.jsonl``, logs the reason, exits with a
non-zero code and writes no regular output file.

A request cap and a cache-only mode are not implemented.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import Extraction, StageHaltError
from citematch.linking.extract import extract_batch
from citematch.storage.jsonl import (
    load_config,
    read_bib_entries,
    read_resolved,
    write_extractions,
)
from citematch.storage.stage_io import (
    halted_path,
    prepare_output,
    run_stage,
    write_halted,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="Extract")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--entries", type=Path, required=True)
    parser.add_argument("--resolved", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def run(args: argparse.Namespace) -> int:
    """Run the job of this script with the parsed arguments."""
    prepare_output(args.out)
    config = load_config(args.config)
    entries = read_bib_entries(args.entries)
    resolved = read_resolved(args.resolved)
    try:
        extractions = extract_batch(config, entries, resolved)
    except StageHaltError as halt:
        return write_halted(
            __file__, args.out, halt, Extraction, write_extractions
        )
    halted_path(args.out).unlink(missing_ok=True)
    write_extractions(args.out, extractions)
    return 0


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, run the job and return the process exit code."""
    return run_stage(__file__, build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
