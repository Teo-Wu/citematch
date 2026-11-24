"""Sample papers from unarXive chunks and split them into development and test.

This script is run by hand and is not a Snakemake rule. It draws a fixed
number of papers from unarXive-style JSONL chunks, divides them into a
development split (30 percent) and a test split (70 percent) by paper, and
copies the selected papers unchanged into the unarXive layout
``<out>/<split>/<year>/<chunk>.jsonl``. Papers that already carry a gold
label in an existing benchmark can be excluded, so the new sets stay disjoint
from them.

Every random choice is a keyed hash of the seed and the paper id (see
``citematch.evaluation.sampling``), so the output is byte for byte the same
for any number of workers and for any order of the input chunks.

Input: chunk files or directories of chunk files (searched recursively for
``*.jsonl``). Output: the split directories and ``<out>/manifest.json``, which
records the seed, the hash of every input, the counts, the selected paper ids,
the hash of every output file and the commit of the code. The manifest is
written last, so a directory with a manifest is complete.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import functools
import json
import multiprocessing
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.constants import SAMPLE_DEV_SHARE
from citematch.core.contracts import CheckError, CitematchError, ConfigError
from citematch.evaluation.sampling import (
    ChunkScan,
    get_quotas,
    merge_candidates,
    read_excluded_papers,
    scan_chunk,
    write_selection,
)
from citematch.storage.fingerprint import get_code_state, get_sha256
from citematch.storage.jsonl import open_atomic_text

ROOT = Path(__file__).parents[2]
MANIFEST_NAME = "manifest.json"


def find_chunks(inputs: Sequence[Path]) -> list[Path]:
    """Return the chunk files named by ``inputs``, sorted and without repeats.

    A directory stands for all ``*.jsonl`` files below it.

    Raises
    ------
    ConfigError:
        If an input does not exist or no chunk is found.
    """
    chunks: set[Path] = set()
    for path in inputs:
        if path.is_dir():
            chunks.update(path.rglob("*.jsonl"))
        elif path.is_file():
            chunks.add(path)
        else:
            raise ConfigError(f"input does not exist: {path}")
    if not chunks:
        raise ConfigError("no input chunk found")
    return sorted(chunks)


def get_relative_path(path: Path) -> str:
    """Return the path relative to the repository root, if it is inside it.

    The two gold files are both named ``labels.jsonl``, so the base name
    cannot tell them apart in the manifest. A path outside the repository
    is returned as its absolute path.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT.resolve()):
        return str(resolved.relative_to(ROOT.resolve()))
    return str(resolved)


def run_pool[T](
    workers: int, function: functools.partial[T], chunks: Sequence[Path]
) -> list[T]:
    """Apply a function to every chunk and return the results in chunk order.

    One worker runs in this process; more workers run in spawned processes.
    The order of the results never depends on the number of workers.
    """
    if workers <= 1:
        return [function(chunk) for chunk in chunks]
    context = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(workers, mp_context=context) as pool:
        return list(pool.map(function, chunks))


def sample_papers(
    inputs: Sequence[Path],
    out_dir: Path,
    seed: int,
    paper_count: int,
    exclude_labels: Sequence[Path],
    workers: int,
) -> dict[str, object]:
    """Run both passes and write the split directories and the manifest.

    Returns
    -------
    dict[str, object]:
        The manifest that was written.

    Raises
    ------
    CheckError:
        If the inputs hold fewer eligible papers than a split needs.
    """
    chunks = find_chunks(inputs)
    names = _get_chunk_names(chunks)
    quotas = get_quotas(paper_count)
    excluded = read_excluded_papers(exclude_labels)
    scans: list[ChunkScan] = run_pool(
        workers,
        functools.partial(scan_chunk, seed=seed, quotas=quotas, excluded=excluded),
        chunks,
    )
    selection = merge_candidates([scan.candidates for scan in scans], quotas)
    for split, candidates in selection.items():
        if len(candidates) < quotas[split]:
            raise CheckError(
                f"only {len(candidates)} eligible papers for the {split.value} "
                f"split, {quotas[split]} wanted"
            )
    selected = {
        split: frozenset(c.paper_id for c in candidates)
        for split, candidates in selection.items()
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    written = run_pool(
        workers,
        functools.partial(write_selection, out_dir=out_dir, selected=selected),
        chunks,
    )
    manifest: dict[str, object] = {
        "seed": seed,
        "dev_share": SAMPLE_DEV_SHARE,
        **get_code_state(ROOT),
        "papers_requested": paper_count,
        "quotas": {split.value: quota for split, quota in quotas.items()},
        "inputs": [
            {
                "chunk": name,
                "sha256": scan.sha256,
                "papers": scan.paper_count,
                "excluded": scan.excluded_count,
                "no_entries": scan.no_entries_count,
            }
            for name, scan in zip(names, scans, strict=True)
        ],
        "exclusion_files": {
            get_relative_path(path): get_sha256(path) for path in exclude_labels
        },
        "excluded_papers": len(excluded),
        "selected": {
            split.value: [c.paper_id for c in candidates]
            for split, candidates in selection.items()
        },
        "outputs": {
            f"{split.value}/{name}": file_hash
            for name, hashes in zip(names, written, strict=True)
            for split, file_hash in hashes.items()
        },
    }
    with open_atomic_text(out_dir / MANIFEST_NAME) as stream:
        stream.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def _get_chunk_names(chunks: Sequence[Path]) -> list[str]:
    """Return a name per chunk for the manifest: its parent and file name.

    Raises
    ------
    ConfigError:
        If two chunks would get the same name.
    """
    names = [f"{chunk.parent.name}/{chunk.name}" for chunk in chunks]
    if len(set(names)) != len(names):
        raise ConfigError("two input chunks share a directory and a file name")
    return names


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser of the tool."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("inputs", nargs="+", type=Path, help="chunks or directories")
    parser.add_argument(
        "--out", "--out-dir", type=Path, required=True, help="output directory"
    )
    parser.add_argument("--seed", type=int, required=True, help="seed of all choices")
    parser.add_argument(
        "--papers", type=int, required=True, help="papers to sample, both splits"
    )
    parser.add_argument(
        "--exclude-labels",
        type=Path,
        action="append",
        default=[],
        help="gold labels file whose papers are left out (repeatable)",
    )
    parser.add_argument("--workers", type=int, default=1, help="worker processes")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and sample the papers."""
    args = build_parser().parse_args(argv)
    if (args.out / MANIFEST_NAME).exists():
        print(f"{args.out} already holds a finished sample", file=sys.stderr)
        return 1
    try:
        manifest = sample_papers(
            args.inputs,
            args.out,
            args.seed,
            args.papers,
            args.exclude_labels,
            args.workers,
        )
    except CitematchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    selected = manifest["selected"]
    assert isinstance(selected, dict)
    for split, ids in selected.items():
        print(f"{split}: {len(ids)} papers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
