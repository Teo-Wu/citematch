"""Fetch the OpenAlex works data as projected chunks (rule ``fetch_openalex``).

This is a thin script. Snakemake runs it only when the OpenAlex data of the
config key ``openalex`` is missing; it can also be run by hand. It reads
the works manifest of
the official OpenAlex data, maps the ``s3://openalex/`` part URLs to the
https host of the bucket, and for every part streams download, gunzip and the
projection of ``citematch.storage.openalex`` into one atomic chunk
``<out-dir>/<updated_date>_<part>.jsonl.gz``. The chunk directory is what
``--openalex`` of the pipeline takes.
The raw part is never stored on disk.

Parts run in parallel processes (``--workers``, default sized for a 1 Gbit/s
link), because gunzip and the projection are CPU-bound. The chunk of a part
depends on that part alone, so the files are the same whatever the number of
workers. The compressed bytes downloaded so far are counted in a counter shared
by the processes, and a throughput line is printed every
``FETCH_LOG_SECONDS``. A chunk that already exists is skipped, so a
repeated run resumes.
A failed part is retried with growing pauses; parts that still fail are listed
at the end and make the exit code 1. A copy of the manifest, named
``manifest_<date>.json`` with the release date it names, is written into the
out directory as provenance, with the worker count added. Progress goes to
standard error.

If the out directory does not exist yet, the chunks are written to the sibling
``<out-dir>.partial`` and that directory is renamed to the out directory only
when every part is stored. A half-finished download therefore never looks like a
complete copy, and a rerun resumes in the ``.partial`` directory. If the out
directory exists, the chunks go straight into it (resume or extend by hand).

Usage::

    uv run --frozen stages/FetchOpenAlex.py --out-dir works \
        [--workers 12] [--limit 1] [--type article]
"""

from __future__ import annotations

import argparse
import enum
import hashlib
import http.client
import io
import json
import multiprocessing
import sys
import time
import urllib.request
import uuid
import zlib
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from multiprocessing.sharedctypes import Synchronized
from pathlib import Path

from citematch.core.constants import (
    FETCH_ATTEMPTS,
    FETCH_BACKOFF_SECONDS,
    FETCH_CHUNK_SUFFIX,
    FETCH_DEFAULT_WORKERS,
    FETCH_FILE_SUFFIXES,
    FETCH_IDENTITY_NAME,
    FETCH_LOG_SECONDS,
    FETCH_TIMEOUT_SECONDS,
    OPENALEX_HTTPS_PREFIX,
    OPENALEX_PART_URL,
    OPENALEX_S3_PREFIX,
    OPENALEX_WORKS_MANIFEST_URL,
)
from citematch.core.contracts import RecordFormatError
from citematch.storage.openalex import iter_stream_records, write_projection

Opener = Callable[[str], io.BufferedReader]

# The number of compressed bytes read from the network by all processes, set
# by ``_set_counter`` in every worker process (and in this one if it runs the
# parts itself). ``None`` outside ``fetch_all``.
_BYTES_READ: Synchronized[int] | None = None


def _set_counter(counter: Synchronized[int] | None) -> None:
    """Install the shared byte counter in this process."""
    global _BYTES_READ  # noqa: PLW0603 (per-process counter set by the pool initializer)
    _BYTES_READ = counter


class _CountingReader(io.RawIOBase):
    """A raw reader that adds the bytes it reads to the shared counter."""

    def __init__(self, inner: io.BufferedReader) -> None:
        self._inner = inner

    def readable(self) -> bool:
        return True

    def readinto(self, buffer: memoryview) -> int:  # type: ignore[override]
        count = self._inner.readinto(buffer) or 0
        if _BYTES_READ is not None:
            with _BYTES_READ.get_lock():
                _BYTES_READ.value += count
        return count


class PartStatus(enum.Enum):
    """What happened to one part."""

    DONE = "done"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass(frozen=True)
class Part:
    """One part of the manifest: where to get it and how its chunk is named."""

    url: str
    chunk_name: str


@dataclass(frozen=True)
class PartResult:
    """The outcome of one part; ``message`` explains a failure."""

    part: Part
    status: PartStatus
    message: str = ""


def open_https(url: str) -> io.BufferedReader:
    """Open ``url`` as a byte stream; this is the only network access.

    Raises
    ------
    ValueError:
        If ``url`` is not an https URL.
    """
    if not url.startswith("https://"):
        raise ValueError(f"only https URLs are fetched, got {url}")
    response = urllib.request.urlopen(url, timeout=FETCH_TIMEOUT_SECONDS)
    return io.BufferedReader(response)


def to_https(url: str) -> str:
    """Map an ``s3://openalex/`` manifest URL to the https host."""
    if url.startswith(OPENALEX_S3_PREFIX):
        return OPENALEX_HTTPS_PREFIX + url[len(OPENALEX_S3_PREFIX) :]
    return url


def parse_manifest(manifest: bytes) -> list[Part]:
    """Return the parts of a works manifest, in manifest order.

    Raises
    ------
    ValueError:
        If the manifest has no ``files`` list or an entry URL does not
        look like ``.../updated_date=<date>/part_<n>.gz``.
    """
    entries = json.loads(manifest).get("files")
    if not isinstance(entries, list):
        raise ValueError("manifest has no files list")
    parts: list[Part] = []
    for entry in entries:
        url = to_https(str(entry["url"]))
        match = OPENALEX_PART_URL.search(url)
        if match is None:
            raise ValueError(f"unexpected part URL in manifest: {url}")
        name = f"{match.group(1)}_{match.group(2)}{FETCH_CHUNK_SUFFIX}"
        parts.append(Part(url, name))
    return parts


def fetch_part(
    part: Part,
    out_dir: Path,
    work_types: frozenset[str] | None,
    opener: Opener,
    attempts: int = FETCH_ATTEMPTS,
    backoff_seconds: float = FETCH_BACKOFF_SECONDS,
) -> PartResult:
    """Download, project and store one part; never raises for a bad part.

    An existing chunk is skipped. Otherwise the part is tried ``attempts``
    times, pausing ``backoff_seconds`` before the first retry and twice as
    long before each further one. The chunk is written atomically, so a
    failed try leaves nothing behind.
    """
    target = out_dir / part.chunk_name
    if target.exists():
        return PartResult(part, PartStatus.SKIPPED)
    message = ""
    for attempt in range(attempts):
        if attempt:
            time.sleep(backoff_seconds * 2 ** (attempt - 1))
        try:
            with opener(part.url) as raw:
                stream: io.BufferedReader = io.BufferedReader(_CountingReader(raw))
                records = iter_stream_records(stream, part.url)
                write_projection(records, target, work_types)
        except (
            OSError,
            EOFError,
            zlib.error,
            http.client.HTTPException,
            RecordFormatError,
        ) as error:
            message = f"{type(error).__name__}: {error}"
        else:
            return PartResult(part, PartStatus.DONE)
    return PartResult(part, PartStatus.FAILED, message)


def fetch_all(
    parts: Sequence[Part],
    out_dir: Path,
    work_types: frozenset[str] | None,
    opener: Opener,
    workers: int,
    backoff_seconds: float = FETCH_BACKOFF_SECONDS,
    log_seconds: float = FETCH_LOG_SECONDS,
) -> list[PartResult]:
    """Fetch all ``parts`` with ``workers`` processes, reporting progress.

    With one worker everything runs in this process. The results come back in
    completion order. Every ``log_seconds`` (and after every part when
    running in this process) a line with the downloaded megabytes and the
    mean MB/s since the start goes to standard error.
    """
    results: list[PartResult] = []
    counter = multiprocessing.get_context("spawn").Value("q", 0)
    started = time.monotonic()
    _set_counter(counter)

    def log_throughput() -> None:
        megabytes = counter.value / 1e6
        seconds = max(time.monotonic() - started, 1e-9)
        print(
            f"downloaded {megabytes:.0f} MB, {megabytes / seconds:.1f} MB/s mean",
            file=sys.stderr,
        )

    def report(result: PartResult) -> None:
        results.append(result)
        print(
            f"[{len(results)}/{len(parts)}] {result.part.chunk_name} "
            f"{result.status.value} {result.message}".rstrip(),
            file=sys.stderr,
        )

    if workers <= 1:
        for part in parts:
            report(
                fetch_part(
                    part, out_dir, work_types, opener, FETCH_ATTEMPTS, backoff_seconds
                )
            )
            log_throughput()
        return results
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=_set_counter,
        initargs=(counter,),
    ) as pool:
        pending = {
            pool.submit(
                fetch_part,
                part,
                out_dir,
                work_types,
                opener,
                FETCH_ATTEMPTS,
                backoff_seconds,
            )
            for part in parts
        }
        while pending:
            done, pending = wait(
                pending, timeout=log_seconds, return_when=FIRST_COMPLETED
            )
            for future in done:
                report(future.result())
            log_throughput()
    return results


def write_manifest_copy(manifest: bytes, out_dir: Path, workers: int) -> Path:
    """Write the manifest to ``manifest_<date>.json``, atomically.

    The date is the release date that the manifest names in its ``date`` key.
    The copy has the extra key ``citematch_workers``, the number of download
    processes of this run, as provenance.
    """
    parsed = json.loads(manifest)
    release_date = str(parsed["date"])
    manifest = json.dumps({**parsed, "citematch_workers": workers}).encode()
    target = out_dir / f"manifest_{release_date}.json"
    temp = out_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
    temp.write_bytes(manifest)
    temp.replace(target)
    return target


def manifest_identity(manifest: bytes) -> dict[str, str]:
    """Return the release date and a hash of the part list of ``manifest``."""
    parsed = json.loads(manifest)
    urls = [str(entry["url"]) for entry in parsed["files"]]
    digest = hashlib.sha256("\n".join(urls).encode()).hexdigest()
    return {"date": str(parsed["date"]), "parts_sha256": digest}


def check_identity(work_dir: Path, manifest: bytes) -> None:
    """Record the manifest identity in ``work_dir`` or compare it with the record.

    Raises
    ------
    ValueError:
        If ``work_dir`` was started with a different manifest. Nothing is
        deleted; the message names both releases and how to proceed.
    """
    current = manifest_identity(manifest)
    path = work_dir / FETCH_IDENTITY_NAME
    if not path.exists():
        temp = work_dir / f".{FETCH_IDENTITY_NAME}.{uuid.uuid4().hex}.tmp"
        temp.write_text(json.dumps(current))
        temp.replace(path)
        return
    stored = json.loads(path.read_text())
    if stored != current:
        raise ValueError(
            f"{work_dir} holds chunks of the OpenAlex release {stored['date']}, "
            f"but the manifest now names the release {current['date']} (or a "
            "different part list); mixing them would duplicate works. Remove "
            f"{work_dir} by hand to start the new release, or keep it and "
            "fetch the old release by other means. Nothing was deleted."
        )


def missing_or_extra_chunks(work_dir: Path, parts: Sequence[Part]) -> list[str]:
    """Return the chunk names that differ between ``work_dir`` and ``parts``."""
    expected = {part.chunk_name for part in parts}
    present = {p.name for p in work_dir.glob(f"*{FETCH_CHUNK_SUFFIX}")}
    return sorted(expected ^ present)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="FetchOpenAlex")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=FETCH_DEFAULT_WORKERS,
        help="download processes (default sized for a 1 Gbit/s link)",
    )
    parser.add_argument("--limit", type=int, default=None, help="first K parts only")
    parser.add_argument("--type", action="append", dest="types", default=None)
    return parser


def main(
    argv: Sequence[str],
    opener: Opener = open_https,
    backoff_seconds: float = FETCH_BACKOFF_SECONDS,
) -> int:
    """Fetch the OpenAlex data into the out directory.

    Returns
    -------
    int:
        0 if every part is stored, 1 if any part failed.
    """
    args = build_parser().parse_args(argv)
    final_dir: Path = args.out_dir
    if final_dir.suffix in FETCH_FILE_SUFFIXES:
        raise ValueError(
            f"{final_dir} looks like a single file; the fetch writes a directory"
            " of chunks, so point `openalex` at a directory"
        )
    staged = not final_dir.exists()
    work_dir = final_dir
    if staged:
        work_dir = final_dir.with_name(final_dir.name + ".partial")
    args.out_dir = work_dir
    with opener(OPENALEX_WORKS_MANIFEST_URL) as stream:
        manifest = stream.read()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if staged:
        check_identity(work_dir, manifest)
    parts = parse_manifest(manifest)
    write_manifest_copy(manifest, args.out_dir, args.workers)
    if args.limit is not None:
        parts = parts[: args.limit]
    results = fetch_all(
        parts,
        args.out_dir,
        frozenset(args.types) if args.types else None,
        opener,
        args.workers,
        backoff_seconds,
    )
    failed = [r for r in results if r.status is PartStatus.FAILED]
    counts = {s: sum(r.status is s for r in results) for s in PartStatus}
    print(
        f"{len(parts)} parts: {counts[PartStatus.DONE]} fetched, "
        f"{counts[PartStatus.SKIPPED]} already present, {len(failed)} failed",
        file=sys.stderr,
    )
    for result in failed:
        print(f"FAILED {result.part.url}: {result.message}", file=sys.stderr)
    if failed:
        return 1
    if staged:
        differing = missing_or_extra_chunks(work_dir, parts)
        if differing:
            print(
                f"not renaming {work_dir}: chunks differ from the manifest: "
                + ", ".join(differing),
                file=sys.stderr,
            )
            return 1
        work_dir.rename(final_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
