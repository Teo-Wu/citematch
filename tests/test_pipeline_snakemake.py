"""The Snakefile: its commands, its planning and one real run.

The static tests check that every command of the Snakefile parses with the
argument parser of the script it starts. The dry runs (marker ``snakemake``) let
Snakemake itself plan the jobs for the retrieval variants and reject invalid
settings, so the paths, the retrieval tags and the checks are the real ones. The
real run (markers ``snakemake`` and ``rust``) executes the whole workflow over the
mini fixture and compares the output chunks with the committed ones.

Snakemake is started from the project's virtual environment, never with
``uv run`` (see the Snakefile). No test reads the real index or the network.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import yaml
from citematch.core.config import ExtractParams
from citematch.core.constants import PROMPT_VERSION
from golden import (
    MINI,
    MODEL,
    ROOT,
    RUST_BINARY,
    build_cache,
    load_script,
    script_module_name,
)

SNAKEFILE = ROOT / "Snakefile"
SNAKEMAKE = ROOT / ".venv" / "bin" / "snakemake"
STAGE_SCRIPTS = sorted((ROOT / "stages").glob("[A-Z]*.py"))
TOOL_SCRIPTS = sorted((ROOT / "tools").rglob("[A-Z]*.py"))
# The scripts the rules run, with the flags of every rule.
# The fetch rule calls shell() in a run block, the others use a shell directive.
COMMANDS = re.findall(
    r'(?:shell: |shell\()PY \+ "/(\w+)\.py ([^"]*)"', SNAKEFILE.read_text()
)

needs_snakemake = pytest.mark.skipif(not SNAKEMAKE.is_file(), reason="no .venv")


# ------------------------------------------------------------------ static


def test_every_rule_is_checked_by_the_command_tests() -> None:
    # expects: the pattern finds the shell command of every rule that starts a stage
    assert sorted(script for script, _ in COMMANDS) == sorted(
        path.stem for path in STAGE_SCRIPTS
    )


def test_snakefile_flags_match_scripts() -> None:
    # expects: every command of the Snakefile parses with the parser of its script; the
    # retrieve command also with the flag it gets under keep_top_k
    for script, arguments in COMMANDS:
        parser = load_script("stages", script).build_parser()
        if script == "Retrieve":
            arguments += " --retrievals-out {output[1]}"
        parser.parse_args(re.sub(r"\{[^}]*\}", "1", arguments).split())


def test_only_hash_and_index_rules_read_the_openalex_data() -> None:
    # expects: the corpus is hashed once and the index built once; every chunk rule gets
    # the corpus hash file and the index, never the OpenAlex data
    for script, arguments in COMMANDS:
        if script == "FetchOpenAlex":
            continue  # it writes the OpenAlex data and reads no pipeline file
        reads_openalex = "--openalex" in arguments
        assert reads_openalex == (script in {"HashCorpus", "BuildIndex"}), script
        loads_index = "--index-dir" in arguments
        has_hash = "--corpus-hash-file" in arguments
        assert loads_index == (has_hash and script != "BuildIndex"), script


def test_every_script_has_parser_and_main(monkeypatch: pytest.MonkeyPatch) -> None:
    # expects: every stage and tool script can be imported without running and offers
    # build_parser and main
    assert STAGE_SCRIPTS and TOOL_SCRIPTS
    for path in STAGE_SCRIPTS + TOOL_SCRIPTS:
        kind, _, name = path.relative_to(ROOT).with_suffix("").as_posix().partition("/")
        # Put the entry of another test back afterwards: it pickles functions.
        key = script_module_name(kind, name)
        monkeypatch.setitem(sys.modules, key, sys.modules.get(key))
        module = load_script(kind, name)
        assert callable(module.build_parser), path
        assert callable(module.main), path


# ------------------------------------------------------------------ dry runs


def config_file(tmp_path: Path, out_dir: Path, **settings: Any) -> Path:
    """Write a Snakemake config over the mini fixture; ``settings`` override it."""
    data: dict[str, Any] = {
        "in_dir": str(MINI / "in"),
        "out_dir": str(out_dir),
        "openalex": str(MINI / "works.jsonl"),
        "extract": {
            "prompt_version": PROMPT_VERSION,
            "model": MODEL,
            "cache_dir": str(tmp_path / "llm-cache"),
        },
        **yaml.safe_load((MINI / "config.yaml").read_text(encoding="utf-8")),
    }
    data.update(settings)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def snakemake(
    tmp_path: Path, config: Path, *flags: str
) -> subprocess.CompletedProcess[str]:
    """Run Snakemake with the Snakefile of this repository in ``tmp_path/wd``."""
    work = tmp_path / "wd"
    work.mkdir(exist_ok=True)
    command: list[str] = [
        str(SNAKEMAKE), "-s", str(SNAKEFILE), "-d", str(work),
        "--configfile", str(config), *flags,
    ]  # fmt: skip
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"SCADS_API_KEY", "OPENALEX_API_KEY"}
    }
    # A rebuild of the Rust builder must not reach for the network.
    env["CARGO_NET_OFFLINE"] = "true"
    return subprocess.run(command, capture_output=True, text=True, timeout=300, env=env)


def planned_outputs(done: subprocess.CompletedProcess[str]) -> list[str]:
    """The output paths of the jobs of a dry run, one per job."""
    assert done.returncode == 0, done.stderr
    lines = re.findall(r"^\s+output: (.+)$", done.stdout, flags=re.MULTILINE)
    return [path for line in lines for path in line.split(", ")]


@pytest.mark.snakemake
@needs_snakemake
@pytest.mark.parametrize(
    ("settings", "parent", "tag", "keep_top_k"),
    [
        pytest.param({}, None, "title_bm25", False, id="title_bm25"),
        pytest.param(
            {"retrieval": "exact_title", "keep_top_k": True},
            "exact_title", "exact_title", True,
            id="exact_title_keep_top_k",
        ),
        pytest.param(
            {"retrieval": "biblio"}, "biblio", "biblio", False, id="biblio"
        ),
    ],
)  # fmt: skip
def test_dry_run_plans_the_jobs(
    tmp_path: Path,
    settings: dict[str, Any],
    parent: str | None,
    tag: str,
    keep_top_k: bool,
) -> None:
    # expects: the retrieval variant sets the tag under which retrieve stores its
    # decisions; the candidate lists are planned only with keep_top_k; the output chunks
    # go to out_dir, one job per chunk and rule
    base = tmp_path / "out" / parent if parent else tmp_path / "out"
    out_dir = base / "run"
    config = config_file(tmp_path, out_dir, **settings)
    outputs = planned_outputs(snakemake(tmp_path, config, "-n"))
    chunks = [("2018", "c0"), ("2022", "c1")]
    retrievals = {f"results/{tag}/{y}/{c}/retrievals.jsonl" for y, c in chunks}
    expected = {
        *(f"results/prep/{y}/{c}/entries.jsonl" for y, c in chunks),
        *(f"results/resolve_ids/{y}/{c}/resolved.jsonl" for y, c in chunks),
        *(f"results/extract/{y}/{c}/extractions.jsonl" for y, c in chunks),
        *(f"results/{tag}/{y}/{c}/decisions.jsonl" for y, c in chunks),
        *(f"{out_dir}/{y}/{c}.jsonl" for y, c in chunks),
        "results/corpus_hash.txt",
        "results/index",
    }
    assert expected <= set(outputs)
    assert retrievals <= set(outputs) if keep_top_k else not retrievals & set(outputs)
    assert len(outputs) == len(set(outputs))


@pytest.mark.snakemake
@needs_snakemake
@pytest.mark.parametrize("layout", ["file", "directory"])
def test_dry_run_does_not_fetch_an_existing_copy(tmp_path: Path, layout: str) -> None:
    # expects: an existing OpenAlex copy, as one file or as a chunk directory, and
    # without any Snakemake metadata, is never scheduled for the fetch; the hash and the
    # index are still planned
    if layout == "file":
        openalex = MINI / "works.jsonl"
    else:
        openalex = tmp_path / "works"
        openalex.mkdir()
        shutil.copy(MINI / "works.jsonl", openalex / "chunk.jsonl")
    config = config_file(tmp_path, tmp_path / "out" / "run", openalex=str(openalex))
    done = snakemake(tmp_path, config, "-n")
    outputs = planned_outputs(done)
    assert str(openalex) not in outputs
    assert not re.search(r"^rule fetch_openalex", done.stdout, flags=re.MULTILINE)
    assert {"results/corpus_hash.txt", "results/index"} <= set(outputs)


@pytest.mark.snakemake
@needs_snakemake
def test_dry_run_fetches_a_missing_copy_first(tmp_path: Path) -> None:
    # expects: a missing OpenAlex path makes the fetch the first job, with the path as
    # its output; a dry run never downloads
    openalex = tmp_path / "works"
    config = config_file(tmp_path, tmp_path / "out" / "run", openalex=str(openalex))
    done = snakemake(tmp_path, config, "-n")
    assert str(openalex) in planned_outputs(done)
    assert re.search(r"^rule fetch_openalex", done.stdout, flags=re.MULTILINE)
    assert not openalex.exists()


@pytest.mark.snakemake
@needs_snakemake
@pytest.mark.parametrize("workers", [1, 7])
def test_fetch_workers_never_trigger_a_refetch(tmp_path: Path, workers: int) -> None:
    # expects: with an existing copy, any fetch_workers value leaves the fetch
    # unscheduled; with a missing copy the fetch is planned and the dry run creates
    # nothing
    existing = tmp_path / "works"
    existing.mkdir()
    shutil.copy(MINI / "works.jsonl", existing / "chunk.jsonl")
    config = config_file(
        tmp_path,
        tmp_path / "out" / "run",
        openalex=str(existing),
        fetch_workers=workers,
    )
    done = snakemake(tmp_path, config, "-n")
    assert not re.search(r"^rule fetch_openalex", done.stdout, flags=re.MULTILINE)
    missing = tmp_path / "absent"
    config = config_file(
        tmp_path, tmp_path / "out" / "run", openalex=str(missing), fetch_workers=workers
    )
    done = snakemake(tmp_path, config, "-n")
    assert re.search(r"^rule fetch_openalex", done.stdout, flags=re.MULTILINE)
    assert not missing.exists()


@pytest.mark.snakemake
@needs_snakemake
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("overlap", "must not overlap"),
        ("tag_parent", "must have the retrieval tag 'biblio'"),
    ],
)
def test_dry_run_rejects_config(tmp_path: Path, case: str, message: str) -> None:
    # expects: Snakemake stops with a ValueError that says what is wrong before it plans
    # any job
    out_dir = tmp_path / "out" / "run"
    settings: dict[str, Any] = {}
    if case == "overlap":
        out_dir = MINI / "in" / "run"
    else:
        settings["retrieval"] = "biblio"
    config = config_file(tmp_path, out_dir, **settings)
    done = snakemake(tmp_path, config, "-n")
    assert done.returncode != 0
    text = done.stdout + done.stderr
    assert "ValueError" in text and message in text


# ------------------------------------------------------------------ real run


@pytest.mark.snakemake
@pytest.mark.rust
@needs_snakemake
@pytest.mark.skipif(not RUST_BINARY.is_file(), reason="index builder not built")
def test_real_run_equals_golden(tmp_path: Path) -> None:
    # expects: the whole workflow over the mini fixture, from the model cache and
    # without network, writes output chunks identical to the committed title_bm25 output
    cache = tmp_path / "llm-cache"
    params = ExtractParams(PROMPT_VERSION, MODEL, cache)
    assert build_cache(MINI / "answers.jsonl", params, cache) > 0
    out_dir = tmp_path / "out" / "run"
    config = config_file(tmp_path, out_dir)
    done = snakemake(tmp_path, config, "-c1", "--quiet")
    assert done.returncode == 0, done.stderr
    expected = MINI / "expected" / "out" / "title_bm25"
    produced: Sequence[Path] = sorted(out_dir.rglob("*.jsonl"))
    golden = sorted(expected.rglob("*.jsonl"))
    assert [p.relative_to(out_dir) for p in produced] == [
        p.relative_to(expected) for p in golden
    ]
    for made, committed in zip(produced, golden, strict=True):
        assert made.read_bytes() == committed.read_bytes(), made
