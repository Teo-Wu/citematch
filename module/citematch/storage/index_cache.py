"""Content-addressed cache of search indexes, and the helpers around it.

The index of a corpus depends only on these things: the corpus (its hash), the
index layout (``SCHEMA_TAG``), the builder (the Tantivy version it is
compiled with, and ``BUILDER_VERSION`` for changes of its own code) and the
text preparation (``get_text_fingerprint``). The cache
key is a SHA-256 over these four values, so different OpenAlex data, schema or
builder gives a different key and never finds an index that does not fit.

An entry is a complete, stamped index in ``<cache_dir>/<key>/``. It is built in
a temporary directory next to the cache and renamed into place as the last
step, so a reader never sees a half-built entry. ``provide_index`` makes the
index visible at ``out_dir`` by a symlink to the entry.

Policy for a damaged entry (no stamp, unreadable stamp, other corpus hash or
schema tag, no complete index): it is reported on stderr, removed, and the
index is rebuilt. An entry is only ever created by the atomic rename, so damage
means outside interference, and rebuilding is what the caller wants anyway.

This module also holds the two steps of the Rust build path: writing the index
documents of OpenAlex data (in parallel) and running the builder binary.
"""

from __future__ import annotations

import enum
import hashlib
import json
import multiprocessing
import shutil
import subprocess
import sys
import tomllib
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from citematch.core.constants import (
    ATOMIC_TEMP_SUFFIX,
    BUILDER_VERSION,
    FETCH_CHUNK_SUFFIX,
    INDEX_DOCS_GZIP_LEVEL,
    INDEX_HEAP_BYTES_PER_THREAD,
    OPENALEX_CHUNK_SUFFIXES,
    SCHEMA_TAG,
)
from citematch.core.contracts import CheckError, CorpusHash
from citematch.storage.index_store import (
    get_index_fields,
    get_text_fingerprint,
    load_index,
    stamp_index,
    write_schema_description,
)
from citematch.storage.jsonl import open_atomic_text
from citematch.storage.openalex import list_chunk_files, read_openalex

# Maximum number of characters of the builder's stderr put into an error.
_STDERR_TAIL = 2000
_STDERR_TAIL_LINES = 50


class IndexOutcome(enum.Enum):
    """How ``provide_index`` obtained the index."""

    HIT = "hit"
    BUILT_CACHED = "built and stored in the cache"
    BUILT_DIRECT = "built without a cache"


def read_builder_version(manifest: Path) -> str:
    """Return the builder version: Tantivy version plus ``BUILDER_VERSION``.

    The Tantivy version is read from the ``tantivy`` dependency of the
    ``Cargo.toml`` at ``manifest`` (a leading ``=`` or ``^`` is dropped).

    Raises
    ------
    CheckError:
        If the manifest is unreadable or has no ``tantivy`` dependency.
    """
    try:
        document = tomllib.loads(manifest.read_text(encoding="utf-8"))
        dependency = document["dependencies"]["tantivy"]
    except (OSError, ValueError, KeyError) as error:
        raise CheckError(f"no tantivy dependency in {manifest}: {error}") from error
    if isinstance(dependency, dict):
        dependency = dependency.get("version")
    if not isinstance(dependency, str) or not dependency.strip("=^~ "):
        raise CheckError(f"no tantivy version in {manifest}")
    return f"tantivy-{dependency.strip('=^~ ')}+builder-{BUILDER_VERSION}"


def make_cache_key(corpus_hash: CorpusHash, builder_version: str) -> str:
    """Return the cache key: SHA-256 of corpus hash, schema tag, builder and
    the fingerprint of the Python text preparation."""
    digest = hashlib.sha256()
    for part in (corpus_hash, SCHEMA_TAG, builder_version, get_text_fingerprint()):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def provide_index(
    corpus_hash: CorpusHash,
    builder_version: str,
    out_dir: Path,
    cache_dir: Path | None,
    build_into: Callable[[Path], None],
) -> IndexOutcome:
    """Make a stamped index of the corpus available at ``out_dir``.

    With a ``cache_dir``: if the entry for the key exists and verifies, ``out_dir``
    becomes a symlink to it and nothing is built. Otherwise a damaged entry is
    removed, the index is built, stamped and renamed into the cache, and
    ``out_dir`` links to it. Without a ``cache_dir`` the index is built
    directly into ``out_dir``.

    Parameters
    ----------
    corpus_hash:
        Hash of the corpus; the stamp of the index.
    builder_version:
        See ``read_builder_version``.
    out_dir:
        Where the pipeline expects the index. A symlink there is replaced.
    cache_dir:
        The cache, or ``None`` for no cache.
    build_into:
        Creates a complete index in the (new, missing) directory it is given.
        It does not stamp; this function does.

    Raises
    ------
    CheckError:
        If ``out_dir`` exists and is a real directory or file, or if the built
        index cannot be stamped (no complete index, other schema).
    """
    if out_dir.is_symlink():
        out_dir.unlink()
    elif out_dir.exists():
        raise CheckError(f"output {out_dir} already exists; remove it first")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if cache_dir is None:
        build_into(out_dir)
        stamp_index(out_dir, corpus_hash)
        return IndexOutcome.BUILT_DIRECT
    entry = cache_dir / make_cache_key(corpus_hash, builder_version)
    outcome = IndexOutcome.HIT
    if not _entry_is_valid(entry, corpus_hash):
        _store_entry(entry, corpus_hash, build_into)
        outcome = IndexOutcome.BUILT_CACHED
    out_dir.symlink_to(entry.resolve(), target_is_directory=True)
    return outcome


def _entry_is_valid(entry: Path, corpus_hash: CorpusHash) -> bool:
    """Tell whether ``entry`` is a stamped index of the corpus.

    A missing entry is simply invalid. A damaged one is reported and removed.
    """
    if not entry.exists() and not entry.is_symlink():
        return False
    try:
        load_index(entry, corpus_hash)
    except CheckError as error:
        print(f"index cache: removing damaged entry: {error}", file=sys.stderr)
        _remove(entry)
        return False
    return True


def _store_entry(
    entry: Path, corpus_hash: CorpusHash, build_into: Callable[[Path], None]
) -> None:
    """Build an index in a temporary directory and rename it to ``entry``."""
    entry.parent.mkdir(parents=True, exist_ok=True)
    temp = entry.parent / f".tmp-{entry.name[:12]}-{uuid.uuid4().hex}"
    try:
        build_into(temp)
        stamp_index(temp, corpus_hash)
        try:
            temp.rename(entry)
        except OSError:
            # Another run stored the same entry meanwhile; its entry is as good.
            if not _entry_is_valid(entry, corpus_hash):
                raise
    finally:
        _remove(temp)


def _remove(path: Path) -> None:
    """Remove a file, link or directory tree if it exists."""
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


class ChunkStatus(enum.Enum):
    """What happened to one chunk of index documents."""

    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class ChunkResult:
    """The outcome of one chunk; ``message`` explains a failure."""

    name: str
    status: ChunkStatus
    message: str = ""


def get_doc_output_name(relative: Path) -> Path:
    """Return the output path of a chunk: same name, ending in ``.jsonl.gz``."""
    name = relative.name
    for suffix in sorted(OPENALEX_CHUNK_SUFFIXES, key=len, reverse=True):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return relative.with_name(name + FETCH_CHUNK_SUFFIX)


def plan_doc_jobs(openalex: Path, docs_dir: Path) -> list[tuple[Path, Path]]:
    """Return one ``(source chunk, target chunk)`` pair per OpenAlex chunk.

    Raises
    ------
    CheckError:
        If an OpenAlex directory holds no chunk file.
    """
    is_dir = openalex.is_dir()
    jobs: list[tuple[Path, Path]] = []
    for chunk in list_chunk_files(openalex):
        relative = chunk.relative_to(openalex) if is_dir else Path(chunk.name)
        jobs.append((chunk, docs_dir / get_doc_output_name(relative)))
    return jobs


def prepare_doc_chunk(source: Path, target: Path) -> ChunkResult:
    """Write the index documents of one chunk; never raises for a bad chunk.

    An existing ``target`` is skipped. The output is written atomically, so a
    failed chunk leaves no file behind. This runs in the worker processes.
    """
    if target.exists():
        return ChunkResult(target.name, ChunkStatus.SKIPPED)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open_atomic_text(target, INDEX_DOCS_GZIP_LEVEL) as stream:
            for work in read_openalex(source):
                row = {"work_id": str(work.work_id), "fields": get_index_fields(work)}
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False))
                stream.write("\n")
    except Exception as error:  # A worker must report, not die.
        return ChunkResult(
            target.name, ChunkStatus.FAILED, f"{type(error).__name__}: {error}"
        )
    return ChunkResult(target.name, ChunkStatus.DONE)


def prepare_doc_chunks(
    jobs: Sequence[tuple[Path, Path]], workers: int
) -> list[ChunkResult]:
    """Prepare all ``(source, target)`` jobs with ``workers`` spawned processes.

    With one worker everything runs in this process. The results come back in
    completion order; progress goes to standard error.
    """
    results: list[ChunkResult] = []

    def report(result: ChunkResult) -> None:
        results.append(result)
        print(
            f"[{len(results)}/{len(jobs)}] {result.name} "
            f"{result.status.value} {result.message}".rstrip(),
            file=sys.stderr,
        )

    if workers <= 1 or len(jobs) <= 1:
        for source, target in jobs:
            report(prepare_doc_chunk(source, target))
        return results
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(prepare_doc_chunk, s, t) for s, t in jobs]
        for future in as_completed(futures):
            report(future.result())
    return results


def write_index_docs(openalex: Path, docs_dir: Path, workers: int = 1) -> None:
    """Write the index-document chunks of OpenAlex data, plus ``schema.json``.

    One gzip chunk per OpenAlex chunk, one line per work (``{"work_id": ...,
    "fields": ...}``), in the order of the OpenAlex data, written by ``workers``
    processes (one task per chunk). Existing chunks are kept, so a repeated
    run resumes. Duplicate work ids are not removed here; the builder keeps the
    last occurrence in sorted chunk order. This is the one implementation used
    by the ``BuildIndex`` stage.

    Raises
    ------
    CheckError:
        If an OpenAlex directory holds no chunk file, or if any chunk fails
        (the message lists every failed chunk with file and line).
    """
    _remove_stale_temp_files(docs_dir)
    write_schema_description(docs_dir)
    jobs = plan_doc_jobs(openalex, docs_dir)
    results = prepare_doc_chunks(jobs, workers)
    failed = [r for r in results if r.status is ChunkStatus.FAILED]
    if failed:
        listing = "; ".join(f"{r.name}: {r.message}" for r in failed)
        raise CheckError(f"{len(failed)} index document chunks failed: {listing}")


def _remove_stale_temp_files(docs_dir: Path) -> None:
    """Remove the temporary chunk files that a killed earlier run left behind.

    Finished chunks are renamed into place atomically, so a temporary file is
    always an unfinished chunk; its chunk is written again.
    """
    if docs_dir.is_dir():
        for stale in docs_dir.rglob(f".*{ATOMIC_TEMP_SUFFIX}"):
            stale.unlink(missing_ok=True)


def run_index_builder(
    binary: Path, docs_dir: Path, out_dir: Path, threads: int
) -> None:
    """Run the Rust builder on the document chunks in ``docs_dir``.

    The builder gets ``threads`` threads and ``INDEX_HEAP_BYTES_PER_THREAD`` of
    writer heap per thread. Its standard error is passed on line by line as it
    comes, so that its progress shows in the log of the pipeline.

    Raises
    ------
    CheckError:
        If the binary is missing or exits with an error (its stderr is quoted).
    """
    command = [str(binary), "--docs", str(docs_dir), "--out-dir", str(out_dir)]
    threads = max(1, threads)
    command += ["--threads", str(threads)]
    command += ["--heap-bytes", str(threads * INDEX_HEAP_BYTES_PER_THREAD)]
    try:
        process = subprocess.Popen(command, stderr=subprocess.PIPE, text=True)
    except OSError as error:
        raise CheckError(f"cannot run the index builder {binary}: {error}") from error
    # Only the end of the output is kept, for the error message.
    recent: deque[str] = deque(maxlen=_STDERR_TAIL_LINES)
    assert process.stderr is not None
    with process.stderr:
        for line in process.stderr:
            print(line, end="", file=sys.stderr, flush=True)
            recent.append(line)
    returncode = process.wait()
    if returncode != 0:
        tail = "".join(recent).strip()[-_STDERR_TAIL:]
        raise CheckError(f"index builder failed (exit {returncode}): {tail}")
