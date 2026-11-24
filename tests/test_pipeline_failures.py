"""Failure contract of the stage scripts, over the mini fixture.

Every script of ``stages/`` must fail the same way: a non-zero exit code, one
line on stderr that names the file (and the line) at fault, and no regular
output file. A stage that halts (Extract) writes only
``<out>.halted.jsonl`` and says so in one line. Anything that is not a
``CitematchError`` is a bug and must keep its traceback.

The scripts run in process through ``main`` (so that the error report counts for
coverage); three cases run as real processes, because that is what Snakemake
sees: a halt and Extract without network and key.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from citematch.core.contracts import (
    Decision,
    DecisionStatus,
    EntryId,
    ExtractStatus,
    KeyScheme,
    OpenAlexId,
    StageHaltError,
    WorkKey,
)
from citematch.linking import extract as extract_module
from citematch.storage.index_cache import make_cache_key as make_index_key
from citematch.storage.index_cache import read_builder_version
from citematch.storage.index_store import find_by_work_id, load_index
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_extractions,
    read_retrievals,
    write_decisions,
    write_extractions,
    write_resolved,
)
from citematch.storage.openalex import hash_openalex
from golden import (
    BUILDER_MANIFEST,
    MINI,
    ROOT,
    RUST_BINARY,
    ChunkFiles,
    Variant,
    Workspace,
    build_workspace,
    load_script,
    run_chain,
    run_main,
)

BASE = Variant("title_bm25", "title_bm25")
needs_rust = pytest.mark.skipif(not RUST_BINARY.is_file(), reason="not built")

STAGE_NAMES = [
    "Prep",
    "HashCorpus",
    "BuildIndex",
    "ResolveIds",
    "Extract",
    "Retrieve",
    "Export",
]
# The stages that read the config file and the entries file.
CONFIG_STAGES = ["ResolveIds", "Extract", "Retrieve"]


# ------------------------------------------------------------------ helpers


def halted_path(out: Path) -> Path:
    """The file a halting script writes: ``<output>.halted.jsonl``."""
    return out.with_name(out.name + ".halted.jsonl")


def fails(
    capsys: pytest.CaptureFixture[str], name: str, argv: Sequence[object]
) -> str:
    """Run a stage in process, expect exit code 1 and return its stderr.

    The message must be one line without a traceback; BuildIndex reports its
    progress first, so only its last line is the message.
    """
    assert run_main("stages", name, argv) == 1
    err = capsys.readouterr().err
    lines = err.strip().splitlines()
    assert len(lines) == 1 or name == "BuildIndex", err
    assert lines[-1].startswith(f"{name}: "), err
    assert "Traceback" not in err
    return err


def process(
    script: str, argv: Sequence[object], cwd: Path, *, prelude: str = ""
) -> subprocess.CompletedProcess[str]:
    """Run ``stages/<script>.py`` as a process without an API key.

    ``prelude`` is Python code that runs first in the same interpreter (to patch
    a module); the script then runs as ``__main__``.
    """
    path = str(ROOT / "stages" / f"{script}.py")
    code = (
        f"{prelude}\n"
        "import runpy, sys\n"
        f"sys.argv = [{path!r}, *sys.argv[1:]]\n"
        f"runpy.run_path({path!r}, run_name='__main__')\n"
    )
    env = {k: v for k, v in os.environ.items() if k != "SCADS_API_KEY"}
    return subprocess.run(
        [sys.executable, "-c", code, *map(str, argv)],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


class Fixture:
    """The mini fixture's workspace and the files of its first chunk."""

    def __init__(self, workspace: Workspace, chunk: ChunkFiles, config: Path) -> None:
        self.workspace = workspace
        self.chunk = chunk
        self.config = config

    def config_with(self, tmp_path: Path, **overrides: Any) -> Path:
        """A copy of the config file with the top-level keys ``overrides`` set."""
        data = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        data.update(overrides)
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    def empty_cache_config(self, tmp_path: Path, **overrides: Any) -> Path:
        """A config whose model cache holds nothing, so every extraction fails."""
        data = yaml.safe_load(self.config.read_text(encoding="utf-8"))
        extract = {**data["extract"], "cache_dir": str(tmp_path / "empty-cache")}
        return self.config_with(tmp_path, extract=extract, **overrides)

    def index_args(self, corpus_hash: Path | None = None) -> list[object]:
        """The flags that name the index and the hash of its corpus."""
        return [
            "--index-dir", self.workspace.index,
            "--corpus-hash-file", corpus_hash or self.workspace.corpus_hash,
        ]  # fmt: skip

    def extract_argv(
        self, config: Path, resolved: Path, out: Path
    ) -> list[object]:
        """The command line of the extract rule."""
        return [
            "--config", config, "--entries", self.chunk.entries,
            "--resolved", resolved, "--out", out,
        ]  # fmt: skip

    def retrieve_argv(
        self, out: Path, retrievals_out: Path | None = None
    ) -> list[object]:
        """The command line of the retrieve rule."""
        argv: list[object] = [
            "--config", self.config, "--entries", self.chunk.entries,
            "--extractions", self.chunk.extractions, "--resolved", self.chunk.resolved,
            *self.index_args(), "--out", out,
            "--steps-out", out.with_name("steps.jsonl"),
        ]  # fmt: skip
        if retrievals_out is not None:
            argv += ["--retrievals-out", retrievals_out]
        return argv

    def export_argv(
        self, results: Path, out: Path, corpus_hash: Path | None = None
    ) -> list[object]:
        """The command line of the export rule."""
        return [
            "--chunk", self.chunk.chunk, "--entries", self.chunk.entries,
            "--decisions", results, *self.index_args(corpus_hash), "--out", out,
        ]  # fmt: skip

    def other_corpus_hash(self, tmp_path: Path) -> Path:
        """A hash file of a corpus that is not the one the index was built from."""
        openalex = tmp_path / "other-works.jsonl"
        lines = (MINI / "works.jsonl").read_text(encoding="utf-8").splitlines()
        openalex.write_text("\n".join(lines[:5]) + "\n", encoding="utf-8")
        out = tmp_path / "other-hash.txt"
        argv = ["--openalex", openalex, "--out", out]
        assert run_main("stages", "HashCorpus", argv) == 0
        return out


@pytest.fixture(scope="module")
def fx(tmp_path_factory: pytest.TempPathFactory) -> Fixture:
    """The corpus, index, cache and the title_bm25 chain of the fixture; read only."""
    workspace = build_workspace(MINI, tmp_path_factory.mktemp("failures"))
    run = run_chain(workspace, BASE)
    return Fixture(workspace, run.chunks[0], run.config)


def ok_result(entry_id: EntryId, work: str) -> Decision:
    """An OK result that names the OpenAlex work ``work``."""
    return Decision(
        entry_id,
        DecisionStatus.OK,
        work_id=WorkKey(KeyScheme.OPENALEX, work),
    )


# ------------------------------------------------------------------ inputs


def test_prep_rejects_bad_chunk_line_with_file_and_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: a chunk line without paper_id exits 1, the message names file:line, no
    # output
    chunk = tmp_path / "c0.jsonl"
    chunk.write_text('{"bib_entries": {}}\n', encoding="utf-8")
    out = tmp_path / "entries.jsonl"
    err = fails(capsys, "Prep", ["--chunk", chunk, "--out", out])
    assert f"{chunk}:1" in err
    assert not out.exists()


@pytest.mark.parametrize(
    ("name", "flag", "out_flag"),
    [("Prep", "--chunk", "--out"), ("HashCorpus", "--openalex", "--out")],
)
def test_missing_input_file_is_named_and_leaves_no_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    flag: str,
    out_flag: str,
) -> None:
    # expects: a missing chunk or OpenAlex file exits 1, the message names the file, no
    # output
    out = tmp_path / "out.txt"
    err = fails(capsys, name, [flag, tmp_path / "gone.jsonl", out_flag, out])
    assert "gone.jsonl" in err
    assert not out.exists()


def test_build_index_rejects_bad_openalex_line(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: a line of the OpenAlex data that is no work exits 1 with file:line; the
    # document directory stays for a resumed run but holds no unfinished chunk
    openalex = tmp_path / "openalex.jsonl"
    first = (MINI / "works.jsonl").read_text(encoding="utf-8").splitlines()[0]
    openalex.write_text(first + '\n{"title": "no id"}\n', encoding="utf-8")
    argv = build_index_argv(fx, openalex, tmp_path / "ix", tmp_path / "no-builder")
    err = fails(capsys, "BuildIndex", argv)
    assert f"{openalex}:2" in err
    docs = [p for p in tmp_path.iterdir() if p.name.startswith(".index-docs-")]
    assert len(docs) == 1
    assert [p.name for p in docs[0].iterdir()] == ["schema.json"]


def test_build_index_missing_openalex_is_named(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: a missing OpenAlex file exits 1 and the message names it
    argv = build_index_argv(
        fx, tmp_path / "gone.jsonl", tmp_path / "ix", tmp_path / "no-builder"
    )
    assert "gone.jsonl" in fails(capsys, "BuildIndex", argv)


def build_index_argv(
    fx: Fixture, openalex: Path, out_dir: Path, builder: Path
) -> list[object]:
    """The BuildIndex command line without a cache."""
    return [
        "--openalex", openalex, "--corpus-hash-file", fx.workspace.corpus_hash,
        "--out-dir", out_dir, "--builder", builder,
        "--builder-manifest", BUILDER_MANIFEST, "--threads", 1,
    ]  # fmt: skip


def test_build_index_empty_cache_dir_means_no_cache(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: --cache-dir with an empty value (as the Snakefile passes it) builds
    # directly, creates no cache and reports a failing builder
    builder = tmp_path / "fake-builder"
    builder.write_text("#!/bin/sh\nexit 7\n", encoding="utf-8")
    builder.chmod(0o755)
    argv = build_index_argv(
        fx, fx.workspace.openalex, tmp_path / "ix", builder
    )
    err = fails(capsys, "BuildIndex", [*argv, "--cache-dir", ""])
    assert "exit 7" in err
    assert not (tmp_path / "ix").exists()


@needs_rust
def test_build_index_cache_miss_then_hit(tmp_path: Path, fx: Fixture) -> None:
    # expects: with --cache-dir the first run stores the entry and links --out-dir, a
    # second run in a new directory only links it (no build)
    openalex = fx.workspace.openalex
    cache = tmp_path / "cache"
    key = make_index_key(
        hash_openalex(openalex), read_builder_version(BUILDER_MANIFEST)
    )
    first = tmp_path / "w1" / "index"
    argv = build_index_argv(fx, openalex, first, RUST_BINARY)
    assert run_main("stages", "BuildIndex", [*argv, "--cache-dir", cache]) == 0
    assert first.is_symlink() and first.resolve() == (cache / key).resolve()
    # The second run gets a builder that cannot run: only a hit can succeed.
    second = tmp_path / "w2" / "index"
    unusable = build_index_argv(fx, openalex, second, tmp_path / "none")
    assert run_main("stages", "BuildIndex", [*unusable, "--cache-dir", cache]) == 0
    assert second.resolve() == (cache / key).resolve()
    index = load_index(second, hash_openalex(openalex))
    assert find_by_work_id(index, OpenAlexId("W1")) is not None


@needs_rust
def test_build_index_without_cache_removes_its_documents(
    tmp_path: Path, fx: Fixture
) -> None:
    # expects: BuildIndex without a cache builds --out-dir as a real directory that
    # load_index accepts for the corpus hash and leaves nothing else beside it
    out_dir = tmp_path / "results" / "index"
    argv = build_index_argv(fx, fx.workspace.openalex, out_dir, RUST_BINARY)
    assert run_main("stages", "BuildIndex", [*argv, "--cache-dir", ""]) == 0
    load_index(out_dir, hash_openalex(fx.workspace.openalex))
    assert not out_dir.is_symlink()
    assert [p.name for p in out_dir.parent.iterdir()] == ["index"]


@pytest.mark.parametrize("hash_file", ["gone", "malformed"])
def test_resolve_ids_bad_corpus_hash_file_is_named(
    fx: Fixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    hash_file: str,
) -> None:
    # expects: a missing or malformed --corpus-hash-file exits 1, the message names it,
    # no output
    path = tmp_path / f"{hash_file}.txt"
    if hash_file == "malformed":
        path.write_text("not a hash\n", encoding="utf-8")
    out = tmp_path / "resolved.jsonl"
    argv = [
        "--config", fx.config, "--entries", fx.chunk.entries,
        *fx.index_args(path), "--out", out,
    ]  # fmt: skip
    assert path.name in fails(capsys, "ResolveIds", argv)
    assert not out.exists()


def test_resolve_ids_refuses_index_of_other_openalex_data(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: an index built from other OpenAlex data exits 1 with a message about the
    # corpus, no output
    out = tmp_path / "resolved.jsonl"
    argv = [
        "--config", fx.config, "--entries", fx.chunk.entries,
        *fx.index_args(fx.other_corpus_hash(tmp_path)), "--out", out,
    ]  # fmt: skip
    assert "corpus" in fails(capsys, "ResolveIds", argv)
    assert not out.exists()


def test_retrieve_entry_without_citation_row_is_named(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: an unresolved entry without a extraction row exits 1, the message names
    # the entry, no output
    extractions = tmp_path / "extractions.jsonl"
    write_extractions(extractions, read_extractions(fx.chunk.extractions)[:1])
    out = tmp_path / "retrievals.jsonl"
    argv = [
        "--config", fx.config, "--entries", fx.chunk.entries,
        "--extractions", extractions, "--resolved", fx.chunk.resolved,
        *fx.index_args(), "--out", out, "--steps-out", tmp_path / "steps.jsonl",
        "--retrievals-out", tmp_path / "kept.jsonl",
    ]  # fmt: skip
    assert "#" in fails(capsys, "Retrieve", argv)
    assert not out.exists()


def test_export_result_for_unknown_work_is_named(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: a result that names a work missing from the index exits 1, the message
    # names it, no output
    entries = read_bib_entries(fx.chunk.entries)
    results = tmp_path / "decisions.jsonl"
    write_decisions(
        results,
        [ok_result(entries[0].entry_id, "W999")]
        + [Decision(e.entry_id, DecisionStatus.NO_MATCH) for e in entries[1:]],
    )
    out = tmp_path / "chunk.jsonl"
    assert "W999" in fails(capsys, "Export", fx.export_argv(results, out))
    assert not out.exists()


def test_export_refuses_index_of_other_openalex_data(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: Export with a corpus hash that does not belong to the index exits 1 with
    # a message about the corpus, no output
    out = tmp_path / "chunk.jsonl"
    argv = fx.export_argv(fx.chunk.decisions, out, fx.other_corpus_hash(tmp_path))
    assert "corpus" in fails(capsys, "Export", argv)
    assert not out.exists()


# ------------------------------------------------------------------ config and flags


def dummy_argv(name: str, root: Path, config: Path) -> tuple[list[str], Path]:
    """A complete command line of ``name`` whose input files do not exist."""
    argv: list[str] = []
    out = root / "out.jsonl"
    for action in load_script("stages", name).build_parser()._actions:
        if not action.required:
            continue
        flag = action.option_strings[0]
        value = {"--config": config, "--out": out}.get(flag, root / flag.lstrip("-"))
        argv += [flag, str(value)]
    return argv, out


@pytest.mark.parametrize(
    ("name", "overrides"),
    [
        ("ResolveIds", None),
        ("Extract", {"surprise": 1}),
        ("Retrieve", {"mode": "exact"}),
        ("Retrieve", {"top_k": 0}),
        ("Retrieve", {"retrieval": "bm25"}),
    ],
    ids=["missing_file", "unknown_key", "mode_in_file", "top_k_zero", "bad_retrieval"],
)
def test_bad_config_is_named_and_leaves_no_output(
    fx: Fixture,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    overrides: dict[str, object] | None,
) -> None:
    # expects: a missing or invalid config (unknown key, mode, top_k 0, an unknown
    # retrieval mode) exits 1, the message names the file, no output
    config = tmp_path / "missing.yaml"
    if overrides is not None:
        config = fx.config_with(tmp_path, **overrides)
    argv, out = dummy_argv(name, tmp_path, config)
    assert config.name in fails(capsys, name, argv)
    assert not out.exists() and not halted_path(out).exists()


@pytest.mark.parametrize("name", CONFIG_STAGES)
def test_invalid_entries_file_is_named_with_its_line(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str], name: str
) -> None:
    # expects: a bad line in --entries exits 1, the message names file:line, no output
    argv, out = dummy_argv(name, tmp_path, fx.config)
    entries = Path(argv[argv.index("--entries") + 1])
    entries.write_text('{"entry_id": "no-hash-here"}\n', encoding="utf-8")
    assert f"{entries}:1" in fails(capsys, name, argv)
    assert not out.exists()


@pytest.mark.parametrize("name", STAGE_NAMES)
def test_script_without_arguments_is_a_usage_error(name: str) -> None:
    # expects: every script called without arguments exits with the argparse code 2
    assert run_main("stages", name, []) == 2


def test_retrieve_needs_a_retrievals_file_with_keep_top_k(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: keep_top_k true without --retrievals-out exits 1 and names the flag, no
    # output
    config = fx.config_with(tmp_path, keep_top_k=True)
    out = tmp_path / "decisions.jsonl"
    argv = fx.retrieve_argv(out)
    argv[argv.index("--config") + 1] = config
    assert "--retrievals-out" in fails(capsys, "Retrieve", argv)
    assert not out.exists()


def test_retrieve_writes_the_candidates_only_with_keep_top_k(
    fx: Fixture, tmp_path: Path
) -> None:
    # expects: the decisions are always written; the candidate lists only if keep_top_k
    # is true, and then they hold the candidates of the chain
    config = fx.config_with(tmp_path, keep_top_k=False)
    out, kept = tmp_path / "decisions.jsonl", tmp_path / "retrievals.jsonl"
    argv = fx.retrieve_argv(out)
    argv[argv.index("--config") + 1] = config
    assert run_main("stages", "Retrieve", argv) == 0
    assert out.exists() and not kept.exists()
    argv = fx.retrieve_argv(out, kept)
    assert run_main("stages", "Retrieve", argv) == 0
    assert read_retrievals(kept) == read_retrievals(fx.chunk.retrievals)
    assert read_decisions(out) == read_decisions(fx.chunk.decisions)


# ------------------------------------------------------------------ halting


def test_extract_halts_with_halted_rows_only(
    fx: Fixture, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # expects: errors above max_error_ratio exit 1 with one stderr line, write only
    # <out>.halted.jsonl and keep a row for every unresolved entry
    config = fx.empty_cache_config(tmp_path, max_error_ratio=0.0)
    nothing = tmp_path / "none.jsonl"
    write_resolved(nothing, [])
    out = tmp_path / "extractions.jsonl"
    err = fails(capsys, "Extract", fx.extract_argv(config, nothing, out))
    assert "halted" in err
    assert not out.exists()
    halted = read_extractions(halted_path(out))
    assert [c.entry_id for c in halted] == [
        e.entry_id for e in read_bib_entries(fx.chunk.entries)
    ]
    assert all(c.status is ExtractStatus.ERROR for c in halted)


def test_extract_error_within_ratio_still_writes_regular_output(
    fx: Fixture, tmp_path: Path
) -> None:
    # expects: errors within max_error_ratio exit 0, write the ERROR rows, no
    # .halted.jsonl
    config = fx.empty_cache_config(tmp_path, max_error_ratio=1.0)
    out = tmp_path / "extractions.jsonl"
    argv = fx.extract_argv(config, fx.chunk.resolved, out)
    assert run_main("stages", "Extract", argv) == 0
    extractions = read_extractions(out)
    assert extractions and all(c.status is ExtractStatus.ERROR for c in extractions)
    assert not halted_path(out).exists()


def test_halt_rows_of_the_wrong_type_raise_type_error(
    fx: Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: a halt that carries rows of another type is a bug: TypeError, and no
    # halted file is written
    def halting(*args: object) -> Sequence[object]:
        raise StageHaltError("too many errors", [42])

    out = tmp_path / "out.jsonl"
    monkeypatch.setattr(extract_module, "extract_batch", halting)
    argv = fx.extract_argv(fx.config, fx.chunk.resolved, out)
    with pytest.raises(TypeError):
        run_main("stages", "Extract", argv)
    assert not out.exists() and not halted_path(out).exists()


def test_success_removes_a_stale_halted_file(fx: Fixture, tmp_path: Path) -> None:
    # expects: a successful run deletes the <out>.halted.jsonl of an earlier halted run
    out = tmp_path / "out.jsonl"
    halted_path(out).write_text("stale\n", encoding="utf-8")
    argv = fx.extract_argv(fx.config, fx.chunk.resolved, out)
    assert run_main("stages", "Extract", argv) == 0
    assert out.exists() and not halted_path(out).exists()


# ------------------------------------------------------------------ as processes


def test_extract_halt_as_process_reports_one_halted_line(
    fx: Fixture, tmp_path: Path
) -> None:
    # expects: a halting Extract process (empty cache, no key, ratio 0) exits 1 with one
    # stderr line containing "halted"
    config = fx.empty_cache_config(tmp_path, max_error_ratio=0.0)
    nothing = tmp_path / "none.jsonl"
    write_resolved(nothing, [])
    out = tmp_path / "extractions.jsonl"
    done = process("Extract", fx.extract_argv(config, nothing, out), tmp_path)
    assert done.returncode == 1
    lines = done.stderr.strip().splitlines()
    assert len(lines) == 1 and "halted" in lines[0]
    assert not out.exists() and halted_path(out).exists()


def test_extract_as_process_needs_no_network_or_key(
    fx: Fixture, tmp_path: Path
) -> None:
    # expects: Extract as a process without SCADS_API_KEY succeeds from the cache alone
    # and writes what the in-process chain wrote
    out = tmp_path / "again.jsonl"
    argv = fx.extract_argv(fx.config, fx.chunk.resolved, out)
    done = process("Extract", argv, tmp_path)
    assert done.returncode == 0, done.stderr
    assert out.read_text() == fx.chunk.extractions.read_text()
