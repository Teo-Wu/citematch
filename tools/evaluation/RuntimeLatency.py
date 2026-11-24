"""Time the citematch steps per reference and over a worker sweep, by hand.

This tool answers the research question: how fast is a citematch run, which
step costs what, and how does the run scale with the number of workers? It is
not part of the pipeline. It imports the step functions of ``citematch`` and
calls them in one process, so the pipeline, the Snakefile and the stages are
untouched; only the clock around each call is new.

Measurement seam. The unit is one reference (one bibliography entry). For
every reference the tool times five steps, each by a call of the function that
the stage script calls: ``resolve`` (``linking.resolve_ids.resolve_entry``, only
if the config enables the identifier shortcut), ``extract`` (see below),
``retrieve`` (``linking.retrieve.retrieve_candidates`` for the title variants,
``retrieve_biblio_candidates`` with the reference text for ``biblio``, exactly
as ``retrieve_batch`` calls them), ``decide``
(``linking.retrieve.decide_entry``) and ``export``
(``integration.export.build_links`` for the one entry). The sums are written as
``compute_total`` (resolve, retrieve, decide, export; the cost of citematch
itself) and ``total`` (that plus extract). Export is timed per entry because
``build_links`` is the per-entry part of the stage (the index lookup of the
ids); ``write_chunk`` is one streaming pass over the input file and has no
meaningful per-entry cost, so it is not timed.

Extraction runs once per (extractor, reference) and is reused by every
retriever, because it does not depend on the retriever. Three kinds of
extractor exist:

- ``extractions``: the ``extractions.jsonl`` files of an earlier run are read; the
  extraction is not timed, so the records have no ``extract`` and no ``total``
  layer.
- ``llm``: ``linking.extract.extract_fields`` is timed against the answer
  cache (cache only), or against the live endpoint of the config if ``live`` is
  set.
- ``grobid``: ``linking.grobid.extract_entry_with_grobid`` is timed against
  the TEI cache, or against a live server if ``live`` is set.

A step that the pipeline does not run for a reference (the identifier shortcut
resolved it, or the extraction gave no usable title) is recorded with
``status`` ``skipped`` and 0.0 seconds, so every reference has one record per
layer; ``status`` ``error`` marks an extraction that failed.

Records. One JSON object per line, ``kind`` telling the type: ``measurement``
(run id, hardware, dataset, corpus hash, extractor, model, retriever, cache
mode, number of workers, entry id, citing paper, layer, seconds, status),
``prologue`` (the serial work before the first reference: process start,
config, entries, corpus hash, index open and its first query), ``worker_open``
(the index open of one forked worker) and ``wall`` (the wall time ``L(N)`` of the
whole run, from the start of the prologue to the last record written).

Cold and warm. In every process the first retrieval query of each retriever
is recorded as a measurement with status ``cold`` (layer ``retrieve``). Then
``--warmup`` further queries per retriever (default 5) run untimed, and then
the measured run starts, so the measured records are warm. The queries come
from entries outside the measured set if enough of them have a title,
otherwise from the first measured entries; the run records which
(``warmup_source``). The page cache is not dropped (that needs root); the
records say so (``page_cache``). ``summarize`` reports the cold records as
the subset ``cold``. The warm-up counts in the wall time.

Worker sweep. ``--workers N`` with N above 1 runs the reference body over a
N forked worker processes. They are started before the main process opens
the index, so every worker opens the index itself, once. ``summarize`` turns
the files of several runs into the medians and 95th percentiles per (extractor,
retriever, layer), a bootstrap over citing papers (10,000 resamples, seed 42)
for the median, the speedup ``S(N) = L(1) / L(N)``, the serial fraction that
was measured at N = 1 (prologue and epilogue over the wall time, both without
the warm-up) and the serial
fraction that Amdahl's law fits to the measured speedups.

Input: the prep chunks of a run directory, the index and its corpus hash file,
the config and the extractor sources. Output: one JSONL file per run and, from
``summarize``, one JSON summary. Only the recorded wall times vary between
repeated runs; the inputs are fixed.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import multiprocessing
import os
import random
import statistics
import sys
import time
import uuid
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from multiprocessing.process import BaseProcess
from pathlib import Path

import orjson
from citematch.core.biblio import parse_biblio_location
from citematch.core.config import PipelineConfig
from citematch.core.contracts import (
    BibEntry,
    Candidate,
    CheckError,
    ConfigError,
    CorpusHash,
    Decision,
    DecisionStatus,
    EntryId,
    ErrorInfo,
    ErrorKind,
    Extraction,
    ExtractStatus,
    ItemError,
    KeyScheme,
    ResolvedWork,
    RetrievalMode,
    RetrievalResult,
    RetrievalStatus,
    TantivyIndex,
    WorkKey,
    split_entry_id,
)
from citematch.evaluation.runtime import (
    amdahl_speedup,
    get_number,
    percentile,
    read_run,
)
from citematch.integration.export import build_links
from citematch.linking.extract import extract_fields
from citematch.linking.grobid import extract_entry_with_grobid
from citematch.linking.resolve_ids import resolve_entry
from citematch.linking.retrieve import (
    decide_entry,
    retrieve_biblio_candidates,
    retrieve_candidates,
)
from citematch.storage.index_store import find_all_by_identifier, load_index
from citematch.storage.jsonl import load_config, read_bib_entries, read_extractions
from citematch.storage.openalex import read_corpus_hash

# The time at which this module was imported; the prologue reports how long
# after it the measurement started, as the "process start" of the run.
IMPORT_UNIX = time.time()

BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 42
BOOTSTRAP_LEVEL = 0.95
TAIL_QUANTILE = 0.95
GROBID_DEFAULT_URL = "http://localhost:8070"
# A host that never resolves: a cache miss of a cache-only GROBID extractor
# fails at once and is reported as an error instead of reaching a server.
GROBID_CACHE_ONLY_URL = "http://cache-only.invalid"
# An identifier that no work holds; looking it up makes the index open its
# searcher, so that the first reference does not pay for it.
WARMUP_IDENTIFIER = "10.0000/runtime-latency-warmup"

STATUS_OK = "ok"
STATUS_SKIPPED = "skipped"
STATUS_ERROR = "error"
STATUS_COLD = "cold"
SUBSET_ALL = "all"
SUBSET_EXECUTED = "executed"
SUBSET_COLD = "cold"
DEFAULT_WARMUP = 5
PAGE_CACHE_NOT_DROPPED = "not dropped"
WARMUP_OUTSIDE = "outside_measured_set"
WARMUP_FIRST = "first_measured_entries"
WARMUP_NONE = "none"
LAYER_RESOLVE = "resolve"
LAYER_EXTRACT = "extract"
LAYER_RETRIEVE = "retrieve"
LAYER_DECIDE = "decide"
LAYER_EXPORT = "export"
LAYER_COMPUTE_TOTAL = "compute_total"
LAYER_TOTAL = "total"
KIND_MEASUREMENT = "measurement"
KIND_PROLOGUE = "prologue"
KIND_WORKER_OPEN = "worker_open"
KIND_WALL = "wall"


class ExtractorKind(StrEnum):
    """Where the extraction of an extractor comes from."""

    CITATIONS = "citations"
    LLM = "llm"
    GROBID = "grobid"


@dataclass(frozen=True)
class ExtractorSpec:
    """One extractor of the grid.

    Attributes
    ----------
    label:
        Name of the extractor in the records and the summary.
    kind:
        Where its extractions come from.
    path:
        For ``CITATIONS`` the ``results/extract`` directory of an earlier run;
        for ``LLM`` the answer cache directory; for ``GROBID`` the TEI cache.
    model:
        The model name that is recorded; for ``LLM`` also the model of the
        request body, hence of the cache key.
    live:
        Whether a cache miss may call the service (``LLM``: the endpoint of
        the config; ``GROBID``: ``url``). False means cache only.
    url:
        Address of the GROBID server, only used if ``live`` is true.
    """

    label: str
    kind: ExtractorKind
    path: Path
    model: str
    live: bool = False
    url: str = GROBID_DEFAULT_URL

    def get_cache_mode(self) -> str:
        """Return ``live`` or ``cache``, the cache mode that the records carry."""
        return "live" if self.live else "cache"


@dataclass(frozen=True)
class RetrieverSpec:
    """One retrieval variant with the pipeline config that selects it."""

    name: str
    config: PipelineConfig


@dataclass(frozen=True)
class Measurement:
    """The time of one layer of one reference in one configuration."""

    extractor: str
    model: str
    retriever: str
    cache_mode: str
    entry_id: str
    citing_paper: str
    layer: str
    seconds: float
    status: str


@dataclass
class _Shared:
    """What every reference body needs; built once before a pool is forked."""

    config: PipelineConfig
    index_dir: Path
    corpus_hash: CorpusHash
    entries: Sequence[BibEntry]
    extractors: Sequence[ExtractorSpec]
    retrievers: Sequence[RetrieverSpec]
    extractions: Mapping[str, Mapping[EntryId, Extraction]]
    warmup: int = 0
    probes: Sequence[tuple[BibEntry, Extraction]] = ()
    index: TantivyIndex | None = None
    open_seconds: float = 0.0
    warm_seconds: float = 0.0


@dataclass(frozen=True)
class _TaskResult:
    """What one pool task returns: its records and the worker that made them."""

    pid: int
    open_seconds: float
    warm_seconds: float
    measurements: list[Measurement]
    cold: list[Measurement] = dataclasses.field(default_factory=list)


@dataclass(frozen=True)
class WallPoint:
    """The wall time of one run, with the serial parts that it contained."""

    n_workers: int
    wall_seconds: float
    serial_seconds: float
    warmup_seconds: float = 0.0



def _timed[R](call: Callable[[], R]) -> tuple[R, float]:
    """Run ``call`` and return its result and its wall time in seconds."""
    start = time.perf_counter()
    result = call()
    return result, time.perf_counter() - start


def get_hardware() -> dict[str, str | int | float]:
    """Return the CPU model, the number of cores and the RAM in GiB."""
    model = "unknown"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    ram_gib = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                ram_gib = round(int(line.split()[1]) / 1024 / 1024, 1)
                break
    return {"cpu_model": model, "cores": os.cpu_count() or 0, "ram_gib": ram_gib}


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------


def parse_extractor(text: str) -> ExtractorSpec:
    """Parse ``label=a,kind=llm,path=/x,model=m[,live=true][,url=u]``.

    Raises
    ------
    ConfigError:
        If a key is unknown or missing, or a value is invalid.
    """
    values: dict[str, str] = {}
    for part in text.split(","):
        key, separator, value = part.partition("=")
        if not separator:
            raise ConfigError(f"extractor {text!r}: {part!r} is not key=value")
        values[key.strip()] = value.strip()
    unknown = set(values) - {"label", "kind", "path", "model", "live", "url"}
    missing = {"label", "kind", "path", "model"} - set(values)
    if unknown or missing:
        raise ConfigError(
            f"extractor {text!r}: unknown keys {sorted(unknown)}, "
            f"missing keys {sorted(missing)}"
        )
    live = values.get("live", "false").lower()
    if live not in {"true", "false"}:
        raise ConfigError(f"extractor {text!r}: live must be true or false")
    return ExtractorSpec(
        values["label"],
        ExtractorKind(values["kind"]),
        Path(values["path"]),
        values["model"],
        live == "true",
        values.get("url", GROBID_DEFAULT_URL),
    )


def load_prep_chunks(prep_root: Path) -> list[tuple[Path, Sequence[BibEntry]]]:
    """Read every ``<year>/<chunk>/entries.jsonl`` below ``prep_root``.

    Returns
    -------
    list[tuple[Path, Sequence[BibEntry]]]:
        For every chunk its directory relative to ``prep_root`` and its
        entries, in sorted path order.
    """
    return [
        (path.parent.relative_to(prep_root), read_bib_entries(path))
        for path in sorted(prep_root.glob("*/*/entries.jsonl"))
    ]


def select_entries(
    chunks: Sequence[tuple[Path, Sequence[BibEntry]]],
    limit: int | None,
    only_ids: frozenset[str] | None,
) -> list[BibEntry]:
    """Return the entries to time: those of ``only_ids``, at most ``limit``."""
    selected = [
        entry
        for _, entries in chunks
        for entry in entries
        if only_ids is None or entry.entry_id in only_ids
    ]
    return selected if limit is None else selected[:limit]


def select_probes(
    shared: _Shared, chunks: Sequence[tuple[Path, Sequence[BibEntry]]]
) -> tuple[list[tuple[BibEntry, Extraction]], str]:
    """Choose the queries of the cold probe and the warm-up.

    Entries outside the measured set are preferred, so the measured queries
    are not repeated; if there are fewer than ``warmup + 1`` of them with a
    usable title, the first measured entries are used instead. The extractions
    are those of the first extractor, taken without timing.

    Returns
    -------
    tuple[list[tuple[BibEntry, Extraction]], str]:
        The probes and where they come from: ``outside_measured_set``,
        ``first_measured_entries`` or ``none``.
    """
    measured = {entry.entry_id for entry in shared.entries}

    def usable(
        candidates: Sequence[BibEntry],
    ) -> list[tuple[BibEntry, Extraction]]:
        found: list[tuple[BibEntry, Extraction]] = []
        for entry in candidates:
            extraction = extract_one(shared, shared.extractors[0], entry)[0]
            if _can_retrieve(extraction):
                found.append((entry, extraction))
            if len(found) > shared.warmup:
                break
        return found

    outside = usable(
        [e for _, chunk in chunks for e in chunk if e.entry_id not in measured]
    )
    if len(outside) > shared.warmup:
        return outside, WARMUP_OUTSIDE
    inside = usable(shared.entries)
    return (inside, WARMUP_FIRST) if inside else ([], WARMUP_NONE)


def load_extractions(
    spec: ExtractorSpec, chunks: Sequence[tuple[Path, Sequence[BibEntry]]]
) -> dict[EntryId, Extraction]:
    """Read the ``extractions.jsonl`` files that a ``CITATIONS`` extractor names.

    Raises
    ------
    CheckError:
        If a chunk has no extraction file below ``spec.path``.
    """
    found: dict[EntryId, Extraction] = {}
    for relative, _ in chunks:
        path = spec.path / relative / "extractions.jsonl"
        if not path.is_file():
            raise CheckError(f"extractor {spec.label}: no extractions file {path}")
        found.update((c.entry_id, c) for c in read_extractions(path))
    return found


def extract_one(
    shared: _Shared, spec: ExtractorSpec, entry: BibEntry
) -> tuple[Extraction, float]:
    """Extract one entry with ``spec``; return the extraction and the seconds.

    For a ``CITATIONS`` extractor nothing is timed (0.0 seconds); the stored
    extraction is returned.

    Raises
    ------
    CheckError:
        If a cache-only extractor misses its cache, or a stored extraction is
        absent.
    """
    if spec.kind is ExtractorKind.CITATIONS:
        stored = shared.extractions[spec.label].get(entry.entry_id)
        if stored is None:
            raise CheckError(
                f"extractor {spec.label}: no extraction of {entry.entry_id}"
            )
        return stored, 0.0
    if spec.kind is ExtractorKind.GROBID:
        url = spec.url if spec.live else GROBID_CACHE_ONLY_URL
        extraction, seconds = _timed(
            lambda: extract_entry_with_grobid(entry, url, spec.path)
        )
        if extraction.status is ExtractStatus.ERROR and not spec.live:
            raise CheckError(f"extractor {spec.label}: cache miss for {entry.entry_id}")
        return extraction, seconds
    params = dataclasses.replace(
        shared.config.extract,
        model=spec.model,
        cache_dir=spec.path,
        endpoint=shared.config.extract.endpoint if spec.live else None,
    )
    try:
        return _timed(lambda: extract_fields(params, entry))
    except ItemError as error:
        if not spec.live:
            raise CheckError(f"extractor {spec.label}: {error}") from error
        info = ErrorInfo(ErrorKind.TRANSIENT, type(error).__name__, str(error))
        return Extraction(entry.entry_id, ExtractStatus.ERROR, error=info), 0.0


def _can_retrieve(extraction: Extraction) -> bool:
    """Tell whether a title retrieval runs for an extraction (``retrieve_batch``)."""
    return (
        extraction.status is ExtractStatus.OK
        and extraction.title is not None
        and bool(extraction.title.strip())
    )


def _can_retrieve_with(config: PipelineConfig, extraction: Extraction) -> bool:
    """Tell whether the retrieval variant of ``config`` may run for an extraction.

    The biblio lookup needs no title, only an extraction that did not fail;
    whether the reference text holds a volume and page is known only when it
    runs (``_retrieve`` then gives ``None``).
    """
    if config.retrieval is RetrievalMode.BIBLIO:
        return extraction.status is not ExtractStatus.ERROR
    return _can_retrieve(extraction)


def measure_reference(shared: _Shared, entry: BibEntry) -> list[Measurement]:
    """Time every step of one reference in every configuration of the grid.

    The resolve step and each extractor run once; every retriever reuses them.
    The records of a shared step are repeated in each cell that uses it.

    Parameters
    ----------
    shared:
        The opened index, the config and the grid.
    entry:
        The reference to time.

    Returns
    -------
    list[Measurement]:
        One record per extractor, retriever and layer.
    """
    assert shared.index is not None
    index = shared.index
    paper = split_entry_id(entry.entry_id)[0]
    resolved: ResolvedWork | None = None
    resolve_seconds = 0.0
    resolve_status = STATUS_SKIPPED
    if shared.config.use_resolve_ids:
        resolved, resolve_seconds = _timed(lambda: resolve_entry(entry, index))
        resolve_status = STATUS_OK
    records: list[Measurement] = []
    for extractor in shared.extractors:
        extraction: Extraction | None = None
        extract_seconds = 0.0
        extract_status = STATUS_SKIPPED
        if resolved is None:
            extraction, extract_seconds = extract_one(shared, extractor, entry)
            error = extraction.status is ExtractStatus.ERROR
            extract_status = STATUS_ERROR if error else STATUS_OK
        for retriever in shared.retrievers:
            layers = _measure_cell(
                shared, retriever, entry, resolved, extraction, extract_seconds
            )
            layers[LAYER_RESOLVE] = (resolve_seconds, resolve_status)
            layers[LAYER_EXTRACT] = (extract_seconds, extract_status)
            compute = sum(
                layers[name][0]
                for name in (LAYER_RESOLVE, LAYER_RETRIEVE, LAYER_DECIDE, LAYER_EXPORT)
            )
            # A reference without a retrieval costs only its export; its
            # totals are skipped, as ``summarise_cells`` and PlotRuntime do.
            ran = layers[LAYER_RETRIEVE][1] != STATUS_SKIPPED
            layers[LAYER_COMPUTE_TOTAL] = (
                (compute, STATUS_OK) if ran else (0.0, STATUS_SKIPPED)
            )
            if extractor.kind is ExtractorKind.CITATIONS:
                # The extraction was not timed, so there is no total.
                del layers[LAYER_EXTRACT]
            else:
                layers[LAYER_TOTAL] = (
                    (compute + extract_seconds, STATUS_OK)
                    if ran
                    else (0.0, STATUS_SKIPPED)
                )
            records.extend(
                Measurement(
                    extractor.label,
                    extractor.model,
                    retriever.name,
                    extractor.get_cache_mode(),
                    entry.entry_id,
                    paper,
                    layer,
                    seconds,
                    status,
                )
                for layer, (seconds, status) in layers.items()
            )
    return records


def _retrieve(
    index: TantivyIndex,
    entry: BibEntry,
    extraction: Extraction,
    config: PipelineConfig,
) -> tuple[Candidate, ...] | None:
    """Run the retrieval variant of ``config`` as ``retrieve_batch`` does.

    Returns ``None`` if the biblio lookup cannot run for the entry, because
    its text holds no volume and page or the extraction has no author; the
    entry is then skipped, as in ``retrieve_batch``.
    """
    if config.retrieval is RetrievalMode.BIBLIO:
        return retrieve_biblio_candidates(index, entry, extraction)
    return retrieve_candidates(index, extraction, config.top_k, config.retrieval)


def _get_probes(
    probes: Sequence[tuple[BibEntry, Extraction]], config: PipelineConfig
) -> list[tuple[BibEntry, Extraction]]:
    """Return the probes that the retrieval variant of ``config`` can look up.

    The title variants take every probe, which has a title by construction.
    The biblio lookup takes only the probes whose text holds a volume and page
    and whose extraction has an author, because for the others it does no
    work and a time for it would mean nothing.
    """
    if config.retrieval is not RetrievalMode.BIBLIO:
        return list(probes)
    return [
        (entry, extraction)
        for entry, extraction in probes
        if extraction.authors
        and parse_biblio_location(entry.raw, extraction.venue) is not None
    ]


def warm_up(shared: _Shared) -> list[Measurement]:
    """Time the first query of every retriever, then run untimed warm-up queries.

    The first query of a retriever in this process is the cold measurement
    (status ``cold``, layer ``retrieve``): it pays for whatever the page cache
    and the searcher do not yet hold. Then ``shared.warmup`` further queries
    run for each retriever without being recorded. The queries are the
    ``shared.probes``, cycled if there are fewer than needed. Nothing happens
    without probes.

    Returns
    -------
    list[Measurement]:
        One cold record per retriever.
    """
    assert shared.index is not None
    if not shared.probes:
        return []
    index = shared.index
    extractor = shared.extractors[0]
    cold: list[Measurement] = []
    for retriever in shared.retrievers:
        probes = _get_probes(shared.probes, retriever.config)
        if not probes:
            continue
        entry, extraction = probes[0]
        _, seconds = _timed(
            partial(_retrieve, index, entry, extraction, retriever.config)
        )
        cold.append(
            Measurement(
                extractor.label,
                extractor.model,
                retriever.name,
                extractor.get_cache_mode(),
                entry.entry_id,
                split_entry_id(entry.entry_id)[0],
                LAYER_RETRIEVE,
                seconds,
                STATUS_COLD,
            )
        )
        for i in range(shared.warmup):
            probe_entry, probe = probes[(1 + i) % len(probes)]
            _retrieve(index, probe_entry, probe, retriever.config)
    return cold


def _measure_cell(
    shared: _Shared,
    retriever: RetrieverSpec,
    entry: BibEntry,
    resolved: ResolvedWork | None,
    extraction: Extraction | None,
    extract_seconds: float,
) -> dict[str, tuple[float, str]]:
    """Time retrieve, decide and export of one reference for one retriever."""
    assert shared.index is not None
    index = shared.index
    config = retriever.config
    result: Decision | None = None
    layers: dict[str, tuple[float, str]] = {}
    if resolved is not None:
        key = WorkKey(KeyScheme.OPENALEX, resolved.work.work_id)
        result = Decision(entry.entry_id, DecisionStatus.OK, work_id=key)
    candidates: tuple[Candidate, ...] | None = None
    if (
        resolved is None
        and extraction is not None
        and _can_retrieve_with(config, extraction)
    ):
        candidates, seconds = _timed(
            lambda: _retrieve(index, entry, extraction, config)
        )
    if candidates is not None and extraction is not None:
        layers[LAYER_RETRIEVE] = (seconds, STATUS_OK)
        retrieval = RetrievalResult(entry.entry_id, RetrievalStatus.OK, candidates)
        result, seconds = _timed(
            lambda: decide_entry(config, entry.entry_id, extraction, retrieval)
        )
        layers[LAYER_DECIDE] = (seconds, STATUS_OK)
    else:
        layers[LAYER_RETRIEVE] = (0.0, STATUS_SKIPPED)
        layers[LAYER_DECIDE] = (0.0, STATUS_SKIPPED)
    # Export needs one decision per entry; a skipped entry stands for no match.
    if result is None:
        result = Decision(entry.entry_id, DecisionStatus.NO_MATCH)
    results = [result]
    _, seconds = _timed(lambda: build_links([entry], results, index))
    layers[LAYER_EXPORT] = (seconds, STATUS_OK)
    return layers


def open_index(
    index_dir: Path, corpus_hash: CorpusHash
) -> tuple[TantivyIndex, float, float]:
    """Open the index and run one lookup; return it and both times in seconds."""
    index, open_seconds = _timed(lambda: load_index(index_dir, corpus_hash))
    _, warm_seconds = _timed(lambda: find_all_by_identifier(index, WARMUP_IDENTIFIER))
    return index, open_seconds, warm_seconds


# What a worker sends back: position, pid, index open and first-query seconds,
# and the measurements as plain dicts.
_Rows = list[dict[str, object]]
_Answer = tuple[int, int, float, float, _Rows, _Rows]


def _run_task(
    shared: _Shared, position: int, cold: list[Measurement] | None = None
) -> _TaskResult:
    """Time the reference at ``position`` in the current process."""
    return _TaskResult(
        os.getpid(),
        shared.open_seconds,
        shared.warm_seconds,
        measure_reference(shared, shared.entries[position]),
        cold or [],
    )


def _worker_main(
    shared: _Shared,
    positions: multiprocessing.Queue[int | None],
    results: multiprocessing.Queue[_Answer | str],
) -> None:
    """Open the index once, then time references until the queue says stop.

    The worker is a forked process, so nothing is pickled to start it, and
    only plain tuples and dicts travel back: a function or class of this
    path-loaded module is never pickled by reference.
    """
    try:
        shared.index, shared.open_seconds, shared.warm_seconds = open_index(
            shared.index_dir, shared.corpus_hash
        )
        cold: list[Measurement] | None = warm_up(shared)
        while (position := positions.get()) is not None:
            task = _run_task(shared, position, cold)
            cold = None
            results.put(
                (
                    position,
                    task.pid,
                    task.open_seconds,
                    task.warm_seconds,
                    [dataclasses.asdict(m) for m in task.measurements],
                    [dataclasses.asdict(m) for m in task.cold],
                )
            )
    except Exception as error:  # reported to the parent, which raises
        results.put(f"{type(error).__name__}: {error}")


def _collect(
    answers: multiprocessing.Queue[_Answer | str],
    processes: Sequence[BaseProcess],
    n_entries: int,
) -> list[_TaskResult]:
    """Read one answer per entry, in the order of the entries, and join.

    Raises
    ------
    CheckError:
        If a worker reports an error.
    """
    found: dict[int, _TaskResult] = {}
    try:
        while len(found) < n_entries:
            answer = answers.get()
            if isinstance(answer, str):
                raise CheckError(f"a worker failed: {answer}")
            position, pid, open_seconds, warm_seconds, rows, cold_rows = answer
            found[position] = _TaskResult(
                pid,
                open_seconds,
                warm_seconds,
                [Measurement(**row) for row in rows],  # type: ignore[arg-type]
                [Measurement(**row) for row in cold_rows],  # type: ignore[arg-type]
            )
    except BaseException:
        for process in processes:
            process.terminate()
        raise
    for process in processes:
        process.join()
    return [found[position] for position in range(n_entries)]


def _start_pool(
    shared: _Shared, n_workers: int
) -> tuple[multiprocessing.Queue[_Answer | str], Sequence[BaseProcess]]:
    """Fork ``n_workers`` workers that time the references of ``shared``.

    Returns the queue that the answers come back on and the started processes.
    """
    n_entries = len(shared.entries)
    context = multiprocessing.get_context("fork")
    positions: multiprocessing.Queue[int | None] = context.Queue()
    answers: multiprocessing.Queue[_Answer | str] = context.Queue()
    for position in range(n_entries):
        positions.put(position)
    for _ in range(n_workers):
        positions.put(None)
    processes = [
        context.Process(target=_worker_main, args=(shared, positions, answers))
        for _ in range(n_workers)
    ]
    for process in processes:
        process.start()
    return answers, processes


def _task_records(
    tasks: Sequence[_TaskResult], run_meta: Mapping[str, object], forked: bool
) -> list[dict[str, object]]:
    """Build the worker-open and measurement records of the timed references."""
    records: list[dict[str, object]] = []
    workers_seen: set[int] = set()
    for task in tasks:
        if forked and task.pid not in workers_seen:
            workers_seen.add(task.pid)
            records.append(
                {
                    "kind": KIND_WORKER_OPEN,
                    **run_meta,
                    "pid": task.pid,
                    "index_open_seconds": task.open_seconds,
                    "index_first_query_seconds": task.warm_seconds,
                }
            )
        records.extend(
            {"kind": KIND_MEASUREMENT, **run_meta, **dataclasses.asdict(m)}
            for m in [*task.cold, *task.measurements]
        )
    return records


def run_measurement(
    shared: _Shared,
    n_workers: int,
    run_meta: Mapping[str, object],
    out: Path,
    start: float,
    setup_seconds: Mapping[str, float],
) -> list[dict[str, object]]:
    """Open the index, time every reference and write the records to ``out``.

    With one worker the references run in this process. With more, a pool of
    forked workers is started before this process opens the index, so each
    worker opens it on its own.

    Parameters
    ----------
    shared:
        The grid and the inputs; the entries to time are ``shared.entries``.
    n_workers:
        The number of worker processes; 1 means no pool.
    run_meta:
        Fields added to every record (run id, hardware, dataset, corpus hash).
    out:
        The JSONL file that is written.
    start:
        The ``perf_counter`` value at the start of the prologue.
    setup_seconds:
        The times of the prologue steps that ran before this call (config,
        corpus hash, entries and extractions), by name.

    Returns
    -------
    list[dict[str, object]]:
        The records that were written, ``wall`` last.
    """
    n_entries = len(shared.entries)
    forked = n_workers > 1
    if forked:
        answers, processes = _start_pool(shared, n_workers)
    shared.index, shared.open_seconds, shared.warm_seconds = open_index(
        shared.index_dir, shared.corpus_hash
    )
    main_cold: list[Measurement] = []
    warmup_start = time.perf_counter()
    if not forked:
        main_cold = warm_up(shared)
    warmup_seconds = time.perf_counter() - warmup_start
    prologue_seconds = time.perf_counter() - start
    body_start = time.perf_counter()
    if forked:
        tasks = _collect(answers, processes, n_entries)
    else:
        tasks = [_run_task(shared, i) for i in range(n_entries)]
    body_seconds = time.perf_counter() - body_start
    write_start = time.perf_counter()
    records: list[dict[str, object]] = [
        {
            "kind": KIND_PROLOGUE,
            **run_meta,
            "process_start_unix": IMPORT_UNIX,
            **{f"{name}_seconds": value for name, value in setup_seconds.items()},
            "index_open_seconds": shared.open_seconds,
            "index_first_query_seconds": shared.warm_seconds,
            "warmup_seconds": warmup_seconds,
            "prologue_seconds": prologue_seconds,
        }
    ]
    records.extend(
        {"kind": KIND_MEASUREMENT, **run_meta, **dataclasses.asdict(m)}
        for m in main_cold
    )
    records.extend(_task_records(tasks, run_meta, forked))
    write_records(out, records)
    epilogue_seconds = time.perf_counter() - write_start
    wall = {
        "kind": KIND_WALL,
        **run_meta,
        "n_references": len(shared.entries),
        "wall_seconds": time.perf_counter() - start,
        "prologue_seconds": prologue_seconds,
        "body_seconds": body_seconds,
        "epilogue_seconds": epilogue_seconds,
    }
    with out.open("ab") as handle:
        handle.write(orjson.dumps(wall) + b"\n")
    return [*records, wall]


def write_records(path: Path, records: Sequence[Mapping[str, object]]) -> None:
    """Write ``records`` as JSONL, replacing the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        for record in records:
            handle.write(orjson.dumps(record) + b"\n")


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def bootstrap_median_interval(
    by_paper: Mapping[str, Sequence[float]],
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> tuple[float, float]:
    """Return the percentile interval of the median, resampling citing papers.

    The independent unit is the citing paper: every resample draws as many
    papers as there are, with replacement, and pools all their values. The
    generator is seeded, so the same input gives the same interval.

    Parameters
    ----------
    by_paper:
        The values (seconds) of the references of each citing paper.
    resamples:
        The number of resamples.
    seed:
        The seed of the random generator.
    level:
        The coverage of the interval.

    Returns
    -------
    tuple[float, float]:
        The lower and the upper end of the interval.
    """
    groups = [list(values) for values in by_paper.values() if values]
    rng = random.Random(seed)
    medians = [
        statistics.median(
            itertools.chain.from_iterable(rng.choices(groups, k=len(groups)))
        )
        for _ in range(resamples)
    ]
    tail = (1.0 - level) / 2.0
    return percentile(medians, tail), percentile(medians, 1.0 - tail)


def get_speedups(walls: Mapping[int, float]) -> dict[int, float]:
    """Return ``S(N) = L(1) / L(N)`` for every N of ``walls``.

    Raises
    ------
    ValueError:
        If there is no wall time for one worker.
    """
    if 1 not in walls:
        raise ValueError("the sweep needs a run with one worker")
    return {n: walls[1] / wall for n, wall in sorted(walls.items())}


def fit_serial_fraction(speedups: Mapping[int, float]) -> float:
    """Fit the serial fraction of Amdahl's law to measured speedups.

    ``1/S - 1/N = f (1 - 1/N)`` is linear in the serial fraction ``f``, so the
    least-squares fit has a closed form. The result is limited to 0 to 1.
    Points with N = 1 carry no information and are ignored.
    """
    numerator = 0.0
    denominator = 0.0
    for n, speedup in speedups.items():
        if n > 1:
            x = 1.0 - 1.0 / n
            numerator += x * (1.0 / speedup - 1.0 / n)
            denominator += x * x
    if denominator == 0.0:
        raise ValueError("the fit needs a measurement with more than one worker")
    return min(1.0, max(0.0, numerator / denominator))


def summarise_scaling(points: Sequence[WallPoint]) -> dict[str, object]:
    """Compute ``S(N)``, the measured serial fraction and the Amdahl fit.

    The measured serial fraction is the fixed serial cost (prologue without
    the warm-up, plus epilogue) of the one-worker run over its wall time
    without the warm-up. The warm-up is a one-off cost of the measuring
    process, not of the pipeline. If a worker count was run several times,
    the median wall time counts.
    """
    walls_by_n: dict[int, list[float]] = defaultdict(list)
    serial_by_n: dict[int, list[float]] = defaultdict(list)
    warm_by_n: dict[int, list[float]] = defaultdict(list)
    for point in points:
        walls_by_n[point.n_workers].append(point.wall_seconds)
        serial_by_n[point.n_workers].append(point.serial_seconds)
        warm_by_n[point.n_workers].append(point.warmup_seconds)
    walls = {n: statistics.median(values) for n, values in walls_by_n.items()}
    speedups = get_speedups(walls)
    warmup = statistics.median(warm_by_n[1])
    measured = (statistics.median(serial_by_n[1]) - warmup) / (walls[1] - warmup)
    fitted = fit_serial_fraction(speedups) if len(speedups) > 1 else None
    return {
        "serial_fraction_measured": measured,
        "serial_fixed_seconds": statistics.median(serial_by_n[1]) - warmup,
        "warmup_seconds": warmup,
        "serial_fraction_fit": fitted,
        "points": [
            {
                "n_workers": n,
                "wall_seconds": walls[n],
                "speedup": speedups[n],
                "amdahl_measured": amdahl_speedup(measured, n),
                "amdahl_fit": None if fitted is None else amdahl_speedup(fitted, n),
            }
            for n in sorted(walls)
        ],
    }


def summarise_cells(
    records: Sequence[Mapping[str, object]], n_workers: int
) -> list[dict[str, object]]:
    """Summarise the measurements of the runs with ``n_workers`` workers.

    For every (extractor, retriever, layer) and for the subsets ``all``
    references and ``executed`` references (status ``ok``) the median, the
    95th percentile and the bootstrap interval of the median.
    """
    groups: dict[tuple[str, str, str, str], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    # A reference without a retrieval costs only its export, so its totals do
    # not count as executed, whatever status the run file gave them.
    no_retrieval = {
        (record["extractor"], record["retriever"], record["entry_id"])
        for record in records
        if record["kind"] == KIND_MEASUREMENT
        and record["n_workers"] == n_workers
        and record["layer"] == LAYER_RETRIEVE
        and record["status"] == STATUS_SKIPPED
    }
    for record in records:
        if record["kind"] != KIND_MEASUREMENT or record["n_workers"] != n_workers:
            continue
        cell = (str(record["extractor"]), str(record["retriever"]))
        layer = str(record["layer"])
        seconds = get_number(record, "seconds")
        paper = str(record["citing_paper"])
        status = record["status"]
        if (
            layer in (LAYER_COMPUTE_TOTAL, LAYER_TOTAL)
            and (record["extractor"], record["retriever"], record["entry_id"])
            in no_retrieval
        ):
            status = STATUS_SKIPPED
        if status == STATUS_COLD:
            groups[(*cell, layer, SUBSET_COLD)][paper].append(seconds)
            continue
        groups[(*cell, layer, SUBSET_ALL)][paper].append(seconds)
        if status == STATUS_OK:
            groups[(*cell, layer, SUBSET_EXECUTED)][paper].append(seconds)
    rows: list[dict[str, object]] = []
    for (extractor, retriever, layer, subset), by_paper in sorted(groups.items()):
        values = [v for papers in by_paper.values() for v in papers]
        low, high = bootstrap_median_interval(by_paper)
        rows.append(
            {
                "extractor": extractor,
                "retriever": retriever,
                "layer": layer,
                "subset": subset,
                "n_references": len(values),
                "n_papers": len(by_paper),
                "median_seconds": statistics.median(values),
                "p95_seconds": percentile(values, TAIL_QUANTILE),
                "median_ci_low": low,
                "median_ci_high": high,
            }
        )
    return rows


def summarise_runs(paths: Sequence[Path]) -> dict[str, object]:
    """Summarise run files: the cell statistics and the scaling analysis.

    The cell statistics use the runs with the fewest workers; the scaling
    analysis uses the ``wall`` record of every run.
    """
    records = [record for path in paths for record in read_run(path)]
    walls = [r for r in records if r["kind"] == KIND_WALL]
    if not walls:
        raise ValueError("the run files hold no wall record")
    cell_workers = min(int(get_number(w, "n_workers")) for w in walls)
    warmups = {
        str(r["run_id"]): get_number(r, "warmup_seconds")
        for r in records
        if r["kind"] == KIND_PROLOGUE
    }
    points = [
        WallPoint(
            int(get_number(w, "n_workers")),
            get_number(w, "wall_seconds"),
            get_number(w, "prologue_seconds") + get_number(w, "epilogue_seconds"),
            warmups.get(str(w["run_id"]), 0.0),
        )
        for w in walls
    ]
    return {
        "cell_n_workers": cell_workers,
        "cells": summarise_cells(records, cell_workers),
        "scaling": summarise_scaling(points),
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="RuntimeLatency")
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("measure", help="time one run")
    measure.add_argument("--config", type=Path, required=True)
    measure.add_argument("--prep-root", type=Path, required=True)
    measure.add_argument("--index-dir", type=Path, required=True)
    measure.add_argument("--corpus-hash-file", type=Path, required=True)
    measure.add_argument("--out-dir", type=Path, required=True)
    measure.add_argument("--dataset", required=True)
    measure.add_argument("--extractor", action="append", required=True)
    measure.add_argument(
        "--retriever",
        action="append",
        choices=[mode.value for mode in RetrievalMode],
        required=True,
    )
    measure.add_argument("--workers", type=int, default=1)
    measure.add_argument("--limit", type=int)
    measure.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help="untimed queries per retriever (per process) after the cold query",
    )
    measure.add_argument(
        "--entries", type=Path, help="file with one entry id per line to time only"
    )
    summarize = commands.add_parser("summarize", help="summarise run files")
    summarize.add_argument("--runs", type=Path, nargs="+", required=True)
    summarize.add_argument("--out", type=Path, required=True)
    return parser


def run_measure(args: argparse.Namespace) -> int:
    """Run the prologue of ``measure``, then time the references."""
    start = time.perf_counter()
    if args.workers < 1:
        raise ConfigError("--workers must be at least 1")
    config, config_seconds = _timed(lambda: load_config(args.config))
    corpus_hash, hash_seconds = _timed(
        lambda: read_corpus_hash(args.corpus_hash_file)
    )
    extractors = [parse_extractor(text) for text in args.extractor]
    only = None
    if args.entries is not None:
        only = frozenset(args.entries.read_text(encoding="utf-8").split())
    chunks, entries_seconds = _timed(lambda: load_prep_chunks(args.prep_root))
    entries = select_entries(chunks, args.limit, only)
    extractions, citations_seconds = _timed(
        lambda: {
            spec.label: load_extractions(spec, chunks)
            for spec in extractors
            if spec.kind is ExtractorKind.CITATIONS
        }
    )
    shared = _Shared(
        config,
        args.index_dir,
        corpus_hash,
        entries,
        extractors,
        [
            RetrieverSpec(name, dataclasses.replace(config, retrieval=mode))
            for name, mode in ((n, RetrievalMode(n)) for n in args.retriever)
        ],
        extractions,
        args.warmup,
    )
    shared.probes, warmup_source = select_probes(shared, chunks)
    run_id = f"{args.dataset}-N{args.workers}-{uuid.uuid4().hex[:8]}"
    run_meta: dict[str, object] = {
        "run_id": run_id,
        "hardware": get_hardware(),
        "dataset": args.dataset,
        "corpus_hash": corpus_hash,
        "n_workers": args.workers,
        "page_cache": PAGE_CACHE_NOT_DROPPED,
        "warmup_queries": args.warmup,
        "warmup_source": warmup_source,
    }
    setup = {
        "startup": time.time() - IMPORT_UNIX - (time.perf_counter() - start),
        "config": config_seconds,
        "corpus_hash": hash_seconds,
        "entries": entries_seconds,
        "citations": citations_seconds,
    }
    out = args.out_dir / f"{run_id}.jsonl"
    records = run_measurement(shared, args.workers, run_meta, out, start, setup)
    wall = records[-1]["wall_seconds"]
    print(f"{out}: {len(records)} records, wall {wall}", file=sys.stderr)
    return 0


def run_summarize(args: argparse.Namespace) -> int:
    """Write the summary of the run files."""
    summary = summarise_runs(args.runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(orjson.dumps(summary, option=orjson.OPT_INDENT_2))
    print(f"{args.out}", file=sys.stderr)
    return 0


def main(argv: Sequence[str]) -> int:
    """Parse ``argv`` and run the command.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code.
    """
    args = build_parser().parse_args(argv)
    if args.command == "measure":
        return run_measure(args)
    return run_summarize(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
