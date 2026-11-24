"""Retrieve candidates and decide every entry of a chunk (rule ``retrieve``).

This is a thin script. It parses the command line, reads the input files
through ``storage``, calls ``run_chain`` of ``linking.retrieve``,
and writes the output files. ``--out`` receives one decision per entry
(``decisions.jsonl``); ``--steps-out`` receives the step record
(``steps.jsonl``: the time of every step and the step that decided each
entry). If the config key ``keep_top_k`` is true,
``--retrievals-out`` is required and receives the candidate lists. It
contains no pipeline logic and imports no other step. Run it with ``uv run``,
as the Snakefile does.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import ConfigError
from citematch.linking.retrieve import run_chain
from citematch.storage.index_store import load_index
from citematch.storage.jsonl import (
    load_config,
    read_bib_entries,
    read_extractions,
    read_resolved,
    write_decisions,
    write_retrievals,
    write_step_record,
)
from citematch.storage.openalex import read_corpus_hash
from citematch.storage.stage_io import prepare_output, run_stage


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="Retrieve")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--entries", type=Path, required=True)
    parser.add_argument("--extractions", type=Path, required=True)
    parser.add_argument("--resolved", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps-out", type=Path, required=True)
    parser.add_argument("--retrievals-out", type=Path)
    return parser


def run(args: argparse.Namespace) -> int:
    """Run the job of this script with the parsed arguments."""
    prepare_output(args.out)
    config = load_config(args.config)
    entries = read_bib_entries(args.entries)
    extractions = read_extractions(args.extractions)
    resolved = read_resolved(args.resolved)
    if config.keep_top_k and args.retrievals_out is None:
        raise ConfigError("keep_top_k is true, so --retrievals-out is required")
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    chain = run_chain(config, entries, extractions, resolved, index)
    write_decisions(args.out, chain.decisions)
    prepare_output(args.steps_out)
    write_step_record(args.steps_out, chain.timings, chain.assignments)
    if config.keep_top_k:
        prepare_output(args.retrievals_out)
        write_retrievals(args.retrievals_out, chain.retrievals)
    return 0


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, run the job and return the process exit code."""
    return run_stage(__file__, build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
