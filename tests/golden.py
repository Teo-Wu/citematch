"""Harness of the pipeline golden tests: a fixture chain and golden comparison.

``build_workspace`` turns a fixture directory (``tests/fixtures/mini``) into a
corpus, a search index and a prefilled language-model cache below a
temporary directory. ``run_chain`` then runs the stage scripts Prep, ResolveIds,
Extract, Retrieve and Export in process, in the order of the Snakefile,
for one ``Variant`` (a retrieval variant and a few settings).
``digest`` condenses what every stage decided for every entry into one record per
entry, and ``assert_golden`` compares such records with a committed file.

The network is blocked while the chain runs and the API key is hidden, so the
model is only ever answered from the cache.

Golden files are updated by running the tests with the environment variable
``CITEMATCH_UPDATE_GOLDEN=1``. The diff of the golden files is then reviewed
like code: every changed line names the entry whose outcome changed.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest
import yaml
from citematch.core.config import ExtractParams
from citematch.core.constants import PROMPT_VERSION
from citematch.core.contracts import (
    BibEntry,
    Decision,
    EntryId,
    Extraction,
    RetrievalResult,
    split_entry_id,
)
from citematch.linking.extract import make_cache_key
from citematch.storage.index_store import build_index
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_extractions,
    read_resolved,
    read_retrievals,
)
from citematch.storage.openalex import hash_openalex, read_openalex
from linking_helpers import forbid_network

ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
MINI = FIXTURES / "mini"
RUST_BINARY = ROOT / "tools" / "index-builder" / "target" / "release" / "index-builder"
BUILDER_MANIFEST = ROOT / "tools" / "index-builder" / "Cargo.toml"

UPDATE_ENV = "CITEMATCH_UPDATE_GOLDEN"
# Scores of two index builds differ in the last bits of a float32 sum (observed
# 6e-8), so golden scores are compared with a relative tolerance.
SCORE_TOLERANCE = 1e-6
TOP_CANDIDATES = 3
MODEL = "fixture-model"


# ------------------------------------------------------------------ scripts


def script_module_name(kind: str, name: str) -> str:
    """Return the ``sys.modules`` name under which ``load_script`` registers."""
    return f"{kind}_{Path(name).stem}"


def load_script(kind: str, name: str) -> ModuleType:
    """Load ``<kind>/<name>.py`` (``stages`` or ``tools``) without running it.

    ``name`` may contain a directory, as in
    ``openalex-subset/BuildOpenAlexSubset``. The module
    is registered in ``sys.modules`` under the name ``<kind>_<file stem>``
    (see ``script_module_name``). Loading a script again replaces that entry,
    so a test that pickles functions of the script must not load it twice.
    """
    path = ROOT / kind / f"{name}.py"
    spec = importlib.util.spec_from_file_location(
        script_module_name(kind, name), path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses of a script look their module up by name while it loads.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_main(kind: str, name: str, argv: Sequence[object]) -> int:
    """Run the ``main`` of a script in process; ``SystemExit`` gives its code."""
    module = load_script(kind, name)
    try:
        return cast(int, module.main([str(a) for a in argv]))
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 1


@contextmanager
def offline() -> Iterator[None]:
    """Block the network and hide the API key for the length of the block."""
    with pytest.MonkeyPatch.context() as patch:
        forbid_network(patch)
        yield


# ------------------------------------------------------------------ the cache


def build_cache(answers: Path, params: ExtractParams, directory: Path) -> int:
    """Write the model cache for the answers file and return the entry count.

    Every line of ``answers`` holds the raw text of a reference and either an
    ``answer`` object (stored as the JSON text the model would reply) or the
    reply ``text`` as it is (to cache a malformed reply), plus ``model`` and
    ``system_fingerprint``. The key comes from ``make_cache_key``, so a change of
    the prompt or the request body does not touch the fixture. The file layout
    is the one of the cache module: ``<dir>/<key[:2]>/<key>``.
    """
    count = 0
    for line in answers.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        text = (
            json.dumps(row["answer"], ensure_ascii=False)
            if "answer" in row
            else row["text"]
        )
        entry = BibEntry(EntryId("fixture#key"), row["raw"], (), ())
        key = make_cache_key(params, entry)
        path = directory / key[:2] / key
        path.parent.mkdir(parents=True, exist_ok=True)
        stored = {
            "text": text,
            "model": row["model"],
            "system_fingerprint": row["system_fingerprint"],
        }
        path.write_text(json.dumps(stored, ensure_ascii=False), encoding="utf-8")
        count += 1
    return count


# ------------------------------------------------------------------ the chain


@dataclasses.dataclass(frozen=True)
class Variant:
    """One way to configure the chain.

    Attributes
    ----------
    name:
        Name of the golden file and of the working directory.
    retrieval:
        ``title_bm25``, ``exact_title`` or ``biblio``.
    use_resolve_ids:
        Whether the identifier shortcut runs.
    log_level:
        The config key of the same name.
    steps:
        The config key of the same name, one mapping per step; if it is set,
        ``retrieval`` is not written to the config.
    """

    name: str
    retrieval: str
    use_resolve_ids: bool = True
    log_level: str = "warning"
    steps: tuple[Mapping[str, object], ...] = ()


@dataclasses.dataclass(frozen=True)
class Workspace:
    """What every variant of one fixture shares: corpus, index and cache."""

    root: Path
    fixture: Path
    openalex: Path
    corpus_hash: Path
    index: Path
    cache_dir: Path
    chunks: tuple[Path, ...]


@dataclasses.dataclass(frozen=True)
class ChunkFiles:
    """The files of one input chunk in one run of the chain."""

    chunk: Path
    entries: Path
    resolved: Path
    extractions: Path
    retrievals: Path
    decisions: Path
    steps: Path
    output: Path


@dataclasses.dataclass(frozen=True)
class ChainRun:
    """The result of ``run_chain``: the config and the files of every chunk."""

    variant: Variant
    config: Path
    chunks: tuple[ChunkFiles, ...]


def _check(code: int, step: str) -> None:
    """Fail with the name of the step if a stage did not exit with 0."""
    assert code == 0, f"{step} exited with {code}"


def build_workspace(
    fixture: Path, root: Path, *, rust_builder: Path | None = None
) -> Workspace:
    """Build the corpus hash, index and model cache of ``fixture`` below ``root``.

    The index is made by the Python ``build_index``, unless ``rust_builder``
    names the binary of the Rust builder, which then runs through the stage
    ``BuildIndex`` (the way the Snakefile builds it).
    """
    root.mkdir(parents=True, exist_ok=True)
    openalex = fixture / "works.jsonl"
    corpus_hash = root / "corpus_hash.txt"
    index = root / "index"
    with offline():
        hash_argv = ["--openalex", openalex, "--out", corpus_hash]
        _check(run_main("stages", "HashCorpus", hash_argv), "HashCorpus")
        if rust_builder is None:
            build_index(read_openalex(openalex), hash_openalex(openalex), index)
        else:
            _check(
                run_main(
                    "stages",
                    "BuildIndex",
                    [
                        "--openalex",
                        openalex,
                        "--corpus-hash-file",
                        corpus_hash,
                        "--out-dir",
                        index,
                        "--builder",
                        rust_builder,
                        "--builder-manifest",
                        BUILDER_MANIFEST,
                        "--cache-dir=",
                        "--threads",
                        1,
                    ],
                ),
                "BuildIndex",
            )
    cache_dir = root / "llm-cache"
    params = ExtractParams(PROMPT_VERSION, MODEL, cache_dir)
    assert build_cache(fixture / "answers.jsonl", params, cache_dir) > 0
    return Workspace(
        root=root,
        fixture=fixture,
        openalex=openalex,
        corpus_hash=corpus_hash,
        index=index,
        cache_dir=cache_dir,
        chunks=tuple(sorted((fixture / "in").glob("*/*.jsonl"))),
    )


def write_variant_config(workspace: Workspace, variant: Variant, path: Path) -> None:
    """Write the config file of ``variant``: the fixture config plus overrides."""
    data = yaml.safe_load((workspace.fixture / "config.yaml").read_text("utf-8"))
    data["extract"] = {
        "prompt_version": PROMPT_VERSION,
        "model": MODEL,
        "cache_dir": str(workspace.cache_dir),
    }
    if variant.steps:
        data["steps"] = [dict(step) for step in variant.steps]
    else:
        data["retrieval"] = variant.retrieval
    data["use_resolve_ids"] = variant.use_resolve_ids
    data["log_level"] = variant.log_level
    data["keep_top_k"] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def run_chain(workspace: Workspace, variant: Variant) -> ChainRun:
    """Run the stages for every chunk of the workspace under one variant.

    The files are laid out like the Snakefile does, below
    ``<workspace>/<variant name>``, and the product is written to
    ``out/<year>/<chunk>.jsonl`` there.
    """
    base = workspace.root / variant.name
    config = base / "config.yaml"
    write_variant_config(workspace, variant, config)
    files: list[ChunkFiles] = []
    with offline():
        for chunk in workspace.chunks:
            year, name = chunk.parent.name, chunk.stem
            where = f"{year}/{name}"
            run = ChunkFiles(
                chunk=chunk,
                entries=base / "prep" / where / "entries.jsonl",
                resolved=base / "resolve_ids" / where / "resolved.jsonl",
                extractions=base / "extract" / where / "extractions.jsonl",
                retrievals=base / "retrieve" / where / "retrievals.jsonl",
                decisions=base / "decide" / where / "decisions.jsonl",
                steps=base / "decide" / where / "steps.jsonl",
                output=base / "out" / year / f"{name}.jsonl",
            )
            for path in (
                run.entries,
                run.resolved,
                run.extractions,
                run.retrievals,
                run.decisions,
                run.steps,
            ):
                path.parent.mkdir(parents=True, exist_ok=True)
            _chain_one_chunk(workspace, variant, config, run)
            files.append(run)
    return ChainRun(variant, config, tuple(files))


def _chain_one_chunk(
    workspace: Workspace, variant: Variant, config: Path, run: ChunkFiles
) -> None:
    """Run the stages in Snakefile order for one chunk."""
    index_args = [
        "--index-dir", workspace.index, "--corpus-hash-file", workspace.corpus_hash,
    ]  # fmt: skip
    steps: list[tuple[str, list[object]]] = [
        ("Prep", ["--chunk", run.chunk, "--out", run.entries]),
        (
            "ResolveIds",
            ["--config", config, "--entries", run.entries, *index_args,
             "--out", run.resolved],
        ),
        (
            "Extract",
            ["--config", config, "--entries", run.entries,
             "--resolved", run.resolved, "--out", run.extractions],
        ),
        (
            "Retrieve",
            ["--config", config, "--entries", run.entries,
             "--extractions", run.extractions, "--resolved", run.resolved,
             *index_args, "--out", run.decisions,
             "--steps-out", run.steps, "--retrievals-out", run.retrievals],
        ),
        (
            "Export",
            ["--chunk", run.chunk, "--entries", run.entries,
             "--decisions", run.decisions, *index_args, "--out", run.output],
        ),
    ]  # fmt: skip
    for name, argv in steps:
        _check(run_main("stages", name, argv), f"{name} ({variant.name})")


# ------------------------------------------------------------------ the digest


def _work_text(result: Decision) -> str | None:
    """The linked work of a result as ``scheme:value``, or ``None``."""
    if result.work_id is None:
        return None
    return f"{result.work_id.scheme}:{result.work_id.value}"


def _extract_digest(extraction: Extraction | None) -> dict[str, object] | None:
    """Status, title and error kind of an extraction; ``None`` if it was skipped."""
    if extraction is None:
        return None
    return {
        "status": str(extraction.status),
        "title": extraction.title,
        "error": str(extraction.error.kind) if extraction.error else None,
    }


def _retrieval_digest(retrieval: RetrievalResult) -> dict[str, object]:
    """Status, candidate count and the best candidates of one retrieval."""
    return {
        "status": str(retrieval.status),
        "candidates": len(retrieval.candidates),
        "top": [
            [candidate.work.work_id, candidate.score]
            for candidate in retrieval.candidates[:TOP_CANDIDATES]
        ],
    }


def digest(run: ChainRun) -> list[dict[str, object]]:
    """One record per entry with the outcome of every stage, in chunk order.

    The record holds the resolved work, the extraction status and title (``null``
    if the entry was resolved), the retrieval status with the candidate count and
    the top candidates (id, score), the match status with its work, and the
    ``ids`` that the export wrote.
    """
    records: list[dict[str, object]] = []
    for files in run.chunks:
        entries = read_bib_entries(files.entries)
        resolved = {r.entry_id: r.work.work_id for r in read_resolved(files.resolved)}
        extractions = {c.entry_id: c for c in read_extractions(files.extractions)}
        retrievals = {r.entry_id: r for r in read_retrievals(files.retrievals)}
        results = {r.entry_id: r for r in read_decisions(files.decisions)}
        exported = _exported_ids(files.output)
        for entry in entries:
            extraction, result = (
                extractions.get(entry.entry_id),
                results[entry.entry_id],
            )
            records.append(
                {
                    "entry_id": entry.entry_id,
                    "resolved": resolved.get(entry.entry_id),
                    "extract": _extract_digest(extraction),
                    "retrieval": _retrieval_digest(retrievals[entry.entry_id]),
                    "match": {"status": str(result.status), "work": _work_text(result)},
                    "ids": exported[entry.entry_id],
                }
            )
    return records


def _exported_ids(output: Path) -> dict[EntryId, object]:
    """The ``ids`` dictionary of every entry of an output chunk file."""
    ids: dict[EntryId, object] = {}
    for line in output.read_text(encoding="utf-8").splitlines():
        paper = json.loads(line)
        for key, entry in (paper.get("bib_entries") or {}).items():
            ids[EntryId(f"{paper['paper_id']}#{key}")] = entry["ids"]
    return ids


def entry_key(entry_id: str) -> str:
    """The bibliography key of an entry id (for readable assertion messages)."""
    return split_entry_id(EntryId(entry_id))[1]


# ------------------------------------------------------------------ comparison


def _same(expected: object, actual: object) -> bool:
    """Equal, except that floats may differ by ``SCORE_TOLERANCE`` (relative)."""
    if isinstance(expected, float) and isinstance(actual, float):
        return math.isclose(expected, actual, rel_tol=SCORE_TOLERANCE, abs_tol=0.0)
    if isinstance(expected, Mapping) and isinstance(actual, Mapping):
        return expected.keys() == actual.keys() and all(
            _same(expected[k], actual[k]) for k in expected
        )
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            _same(e, a) for e, a in zip(expected, actual, strict=True)
        )
    return bool(expected == actual) and type(expected) is type(actual)


def _line(record: object) -> str:
    """One golden line: compact JSON, non-ASCII kept readable."""
    return json.dumps(record, ensure_ascii=False)


def assert_golden(path: Path, data: Sequence[Mapping[str, object]] | str) -> None:
    """Compare ``data`` with the golden file at ``path``.

    A string is compared byte for byte (the output chunk files, which hold no
    scores). A list of records is compared line by line with a relative
    tolerance on floats, and a mismatch names the entry ids that differ. With
    ``CITEMATCH_UPDATE_GOLDEN=1`` the file is rewritten and the test passes.
    """
    text = data if isinstance(data, str) else "".join(_line(r) + "\n" for r in data)
    if os.environ.get(UPDATE_ENV) == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return
    assert path.is_file(), f"missing golden file {path}; set {UPDATE_ENV}=1 to create"
    expected_text = path.read_text(encoding="utf-8")
    if isinstance(data, str):
        assert data == expected_text, f"output differs from golden file {path}"
        return
    expected = [json.loads(line) for line in expected_text.splitlines()]
    actual = [json.loads(_line(r)) for r in data]
    differing = [
        str(a.get("entry_id", i))
        for i, (e, a) in enumerate(zip(expected, actual, strict=False))
        if not _same(e, a)
    ]
    assert len(expected) == len(actual) and not differing, (
        f"{path.name}: {len(expected)} golden records, {len(actual)} actual; "
        f"differing entries: {', '.join(differing) or 'none'}; "
        f"set {UPDATE_ENV}=1 and review the diff if the change is intended"
    )
