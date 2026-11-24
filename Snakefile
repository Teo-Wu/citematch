# citematch pipeline. Snakemake is the only orchestrator.
#
# What this file does
# -------------------
# This workflow is a drop-in replacement for the reference-matching stage
# of unarXive (match_references_openalex.py). It reads the tree
#
#       <in_dir>/<year>/<chunk>.jsonl
#
# where every line is one paper with a dictionary `bib_entries`, and it writes
#
#       <out_dir>/<year>/<chunk>.jsonl
#
# with the same papers in the same order. The only difference is that the
# `ids` dictionary of every bibliography entry is filled with the work that
# the entry cites. unarXive's later stage (extend_matched.py) reads that
# layout. The workflow only produces the files; how it is started is up to
# the caller. No run log is written.
#
# One input chunk file is the unit of parallel work: every rule below runs
# once per chunk, and the chunks are independent of each other.
#
# This file is the ONLY place where the steps of the pipeline plug together.
# Every step is an independent module with its own script; the scripts know
# nothing about each other and exchange only files. Whether the output of
# one step fits the input of the next is checked only by the validating
# readers in the storage package, which fail with file and line number.
# Snakemake works out which rules to run from the files each rule needs
# (input) and creates (output), so the order comes from the file names. The
# chain is:
#
#   fetch_openalex nothing                         -> openalex chunk dir   (if missing)
#   corpus_hash   openalex (file or chunk dir)     -> corpus_hash.txt      (once)
#   index_builder cargo sources                   -> index-builder binary (once)
#   index         openalex + corpus hash + binary -> results/index        (once, cached)
#   prep          input chunk file                -> entries              (per chunk)
#   resolve_ids   entries + index + corpus hash   -> resolved works       (per chunk)
#   extract       entries + resolved works        -> extractions  (per chunk)
#   retrieve      entries + extractions + resolved
#                 + index                         -> results (decisions)  (per chunk)
#                                                    (+ candidates, if keep_top_k)
#   export        input chunk file + entries
#                 + results + index               -> output chunk file    (per chunk; PRODUCT)
#
# Decision and the retrieval chain
# --------------------------------
# The retrieve rule also decides which work every entry cites (or that it
# is not linked), see `run_chain` in module/citematch/linking/retrieve.py. It runs
# a chain of retrieval steps. The config key `steps` is an ordered list; each
# item names a `retrieval` (`title_bm25`, `exact_title` or `biblio`). Entries resolved by identifier are settled before
# the chain. Each step retries only the entries that the steps before it left
# undecided (no match). Without `steps`, the single-step key
# `retrieval` defines a chain of one step, which gives the decisions of that
# variant alone. A step links its best candidate without a further check.
# The config key `keep_top_k` (default false) makes the retrieve rule also
# write the candidate lists, which the recall evaluations read.
#
# Everything that depends on the chain is stored under its TAG, so that
# results of two chains never mix in one working directory:
# results/{tag}/{year}/{chunk}/decisions.jsonl (and retrievals.jsonl). The
# retrieve rule also writes steps.jsonl there: the wall time and the counts of
# every step, and the step that decided each entry. The tag of one step is
# `title_bm25`, `exact_title` or `biblio`.
# The tag of a chain of several steps is `chain_` and the step tags joined by
# `+`. The out_dir of every run except a plain title_bm25 run must have
# the tag as its parent directory (for example
# `/data/out/exact_title/run`); that run keeps the plain `<out_dir>`,
# and its parent directory may not look like another tag. This is checked
# below.
#
# Benchmarks and evaluation
# -------------------------
# Every rule that does work writes a Snakemake benchmark file (one TSV row per
# job) under results/benchmarks/, in the layout of its output, so that the run
# time of a variant can be compared like its accuracy. A job that is up to date
# keeps its old file.
#
# Evaluation is NOT part of this workflow. To compare two variants, run the
# workflow twice with two config files (and two out_dirs); the decisions of
# both stay on disk under results/{tag}/. The by-hand tool
# tools/evaluation/Evaluate.py then scores them at once.
#
# How to run (from the repository root)
# -------------------------------------
# Create the environment once with `uv sync`, then start Snakemake from the
# project's own virtual environment. Do NOT start it with `uv run snakemake`:
# that deadlocks on SIGTERM, so Ctrl-C or a failed job can hang the whole run.
# The jobs themselves are started with `uv run` inside the rules, which is
# safe. The config file is passed with --configfile; its values are available
# here as `config`, and the scripts read the same file, so each setting is
# defined in one place. The keys in_dir, out_dir and openalex are required.
#
#       .venv/bin/snakemake -n --configfile CONFIG.yaml
#       .venv/bin/snakemake -c 4 --configfile CONFIG.yaml
#
# The first line is a dry run. From another directory, add
# `-s <path to the repository>/Snakefile`. The flags used below are checked
# against the scripts' argument parsers by tests/test_snakefile.py.
#
# When does a finished job run again?
# -----------------------------------
# Snakemake reruns a job when its inputs or its params changed. Two things
# are therefore added on purpose to every rule that depends on them:
#   * the config file is listed as an input, so editing it triggers a rerun;
#   * `code_hash` (a hash over all source files) is listed as a param, so
#     any code change triggers a rerun. The shell command does not use it;
#     Snakemake compares params between runs by itself.
# The retrieval chain needs no such trick: it is part of the path of the
# results, so a different chain always means different files.


import hashlib
import sys
from pathlib import Path

import yaml

from citematch.core.constants import DEFAULT_KEEP_TOP_K, FETCH_DEFAULT_WORKERS

# These keys must be present; there are deliberately no silent defaults.
for key in ("in_dir", "out_dir", "openalex"):
    if key not in config:
        raise ValueError(f"config key {key!r} is required")

# Path of the config file given with --configfile on the command line.
CONFIG_FILE = workflow.overwrite_configfiles[-1]
with open(CONFIG_FILE) as _file:
    _settings = yaml.safe_load(_file) or {}

# The keep_top_k switch of the retrieve rule (see the top of this file). The
# values are validated by the scripts (`load_config`).
KEEP_TOP_K = _settings.get("keep_top_k", DEFAULT_KEEP_TOP_K)

# The retrieval chain, from the config file (see the top of this file): the
# key `steps`, or one step made from the single-step key `retrieval`. The
# values themselves are validated by the scripts (`load_config`). The tag takes them as written in the file, so that
# a YAML `1` stays `1` and does not become `1.0`.
_STEPS = _settings.get("steps") or [
    {"retrieval": _settings["retrieval"]} if "retrieval" in _settings else {}
]


def step_tag(step):
    """Return the tag of one retrieval step, which is its retrieval mode."""
    mode = step.get("retrieval", "title_bm25")
    if mode not in ("title_bm25", "exact_title", "biblio"):
        raise ValueError(
            f"retrieval {mode!r} must be title_bm25, exact_title or biblio"
        )
    return mode


# The tag of everything below results/ that depends on the chain: the tag of
# the step for one step, `chain_` and the tags of the steps joined by `+` for
# several.
_STEP_TAGS = [step_tag(step) for step in _STEPS]
TAG = _STEP_TAGS[0] if len(_STEP_TAGS) == 1 else "chain_" + "+".join(_STEP_TAGS)
# Directory with the input tree <year>/<chunk>.jsonl and directory that
# receives the output tree of the same layout.
IN_DIR = config["in_dir"]
OUT_DIR = config["out_dir"]

# glob_wildcards looks at the files that exist in IN_DIR and fills the two
# wildcards {year} and {chunk} from their names. The result is two lists of
# equal length, one entry per input file: YEARS[i] and CHUNKS[i] together
# name one chunk file. There is no manifest; the input tree is the list.
# Both wildcards may not contain "/", so that a path splits uniquely.
wildcard_constraints:
    year="[^/]+",
    chunk="[^/]+",


YEARS, CHUNKS = glob_wildcards(IN_DIR + "/{year}/{chunk}.jsonl")
if not YEARS:
    raise ValueError(f"no <year>/<chunk>.jsonl files found in {IN_DIR!r}")

# Warn about .jsonl files that are not at <year>/<chunk>.jsonl: they are not
# processed, and the output tree would silently miss them.
_found = {f"{y}/{c}.jsonl" for y, c in zip(YEARS, CHUNKS)}
for _path in sorted(Path(IN_DIR).rglob("*.jsonl")):
    if _path.relative_to(IN_DIR).as_posix() not in _found:
        print(
            f"WARNING: ignoring {_path}: not of the form <year>/<chunk>.jsonl",
            file=sys.stderr,
        )

# Two retrieval variants must not be able to write the same out_dir: a
# non-default run needs its tag as the parent directory, and a title_bm25 run
# may not sit under another variant's tag.
_parent = Path(OUT_DIR).parent.name
if TAG != "title_bm25" and _parent != TAG:
    raise ValueError(
        f"out_dir {OUT_DIR!r} must have the retrieval tag {TAG!r} as its "
        f"parent directory (for example <base>/{TAG}/<name>)"
    )
if TAG == "title_bm25" and (
    _parent.startswith(("biblio", "exact_title", "chain_"))
):
    raise ValueError(
        f"out_dir {OUT_DIR!r} looks like the out_dir of another retrieval run"
    )

# The output tree may not lie inside the input tree or the other way round,
# otherwise outputs would be picked up as inputs or overwrite them.
_in, _out = Path(IN_DIR).resolve(), Path(OUT_DIR).resolve()
if _in == _out or _in in _out.parents or _out in _in.parents:
    raise ValueError(f"in_dir {IN_DIR!r} and out_dir {OUT_DIR!r} must not overlap")
OPENALEX = config["openalex"]
# Download processes of the fetch_openalex rule (only used if it runs).
FETCH_WORKERS = int(_settings.get("fetch_workers", FETCH_DEFAULT_WORKERS))

# Hash over the package code and over the scripts the rules run, in sorted
# order, for the rerun trigger above.
_root = Path(workflow.basedir)
CODE_HASH = hashlib.sha256(
    b"".join(
        p.read_bytes()
        for folder in (_root / "module" / "citematch", _root / "stages")
        for p in sorted(folder.rglob("*.py"))
    )
).hexdigest()

# How every rule starts the pipeline code. Each rule runs one script from
# stages/ (PascalCase file names; the scripts only parse arguments,
# call the batch function of their module and write the output). Scripts
# that are run by hand, around this workflow, are in tools/:
#   --project   makes the command independent of the current directory;
#   --frozen    uses uv.lock as it is and never rewrites it;
#   --no-sync   does not touch the environment either. Several jobs run at
#               the same time, and concurrent syncs of one environment can
#               race and corrupt it. The environment comes from `uv sync`.
PROJECT = Path(workflow.basedir)
PY = f"uv run --project {PROJECT} --frozen --no-sync {PROJECT}/stages"

# The Rust index builder and the optional index cache (see rule `index`). An
# empty cache_dir parameter means "no cache" for the stage.
BUILDER_DIR = str(PROJECT / "tools" / "index-builder")
BUILDER_BINARY = BUILDER_DIR + "/target/release/index-builder"
INDEX_CACHE_DIR = str(_settings.get("index_cache_dir") or "")
INDEX_THREADS = int(_settings.get("index_threads", 4))

# The decisions of one chunk (the file the retrieve rule writes and the
# export rule reads). Doubled braces stay a Snakemake wildcard.
DECISIONS = f"results/{TAG}/{{year}}/{{chunk}}/decisions.jsonl"

# The goal of the whole run: the output chunk file of every input chunk,
# of the run. expand() fills {year} and {chunk} from the two
# lists; `zip` pairs them up one to one (without it, expand would combine
# every year with every chunk name). The decisions with their status are
# also asked for explicitly, so that they are kept for a later benchmark.
rule all:
    input:
        expand(OUT_DIR + "/{year}/{chunk}.jsonl", zip, year=YEARS, chunk=CHUNKS),
        expand(
            DECISIONS,
            zip,
            year=YEARS,
            chunk=CHUNKS,
        ),


# Provides the OpenAlex data (the candidate corpus) once, as a directory of
# projected chunks: the stage downloads the official works data and projects
# every part onto the fields citematch uses (storage.openalex), without storing
# the raw parts. This is the only rule that touches the network.
#
# The rule has no input, no config input and no `code_hash` param on purpose.
# Snakemake therefore runs it only when the path of the config key `openalex`
# does not exist: an existing copy (a directory or one file) is never fetched
# again, never changed, and a code change never triggers a download. Existing
# files without Snakemake metadata count as present, so the hash and the index
# of an existing copy stay as they are. The stage writes to `<openalex>.partial`
# and renames it when every part is stored, so a failed download leaves no
# directory under the final name and the next run resumes. A value of `openalex`
# that names a single file cannot be fetched; the stage then stops with a message.
# `fetch_workers` (default: the stage default) sets the download processes. It
# is passed as `threads`, which Snakemake does not hash, so changing it never
# reruns the rule; Snakemake lowers it to the number of cores given with `-c`.
# The command is built in a `run` block, so the absolute project path is not
# part of the text that Snakemake hashes, and moving the checkout cannot
# trigger a rerun either. As a last guard the output is `protected`: if a rerun
# were ever planned for an existing copy, Snakemake would refuse to delete the
# write-protected directory and stop with an error instead of removing it.
rule fetch_openalex:
    output: protected(directory(OPENALEX))
    benchmark: "results/benchmarks/fetch_openalex.tsv"
    threads: FETCH_WORKERS
    run:
        shell(PY + "/FetchOpenAlex.py --out-dir {output} --workers {threads}")

# The `openalex` config value is either one file or a directory of
# *.jsonl / *.jsonl.gz chunks (the full-scale layout).
#
# Hashes the OpenAlex data (the candidate corpus) once, streamed, into
# a small text file. The index is stamped with this hash, and every chunk
# job checks the index stamp against the content of this file. So no chunk
# job reads or hashes the large OpenAlex data, and an index built from other
# OpenAlex data is still refused.
rule corpus_hash:
    input: OPENALEX
    output: "results/corpus_hash.txt"
    benchmark: "results/benchmarks/corpus_hash.tsv"
    params: code_hash=CODE_HASH
    threads: INDEX_THREADS
    shell: PY + "/HashCorpus.py --openalex {input} --out {output} --workers {threads}"


# Builds the Rust index builder (tools/index-builder) with cargo; this is the
# only place where Rust is needed. The binary stays in the cargo target
# directory of the repository, so cargo's own incremental build makes a
# repeated run cheap, and several working directories share one binary. Cargo
# is a requirement of the `index` rule only, and the rule is skipped by
# Snakemake as long as the sources are not newer than the binary.
rule index_builder:
    input:
        manifest=BUILDER_DIR + "/Cargo.toml",
        lock=BUILDER_DIR + "/Cargo.lock",
        sources=sorted(str(p) for p in Path(BUILDER_DIR, "src").rglob("*.rs")),
    output: BUILDER_BINARY
    shell: "cargo build --release --locked --manifest-path {input.manifest}"


# Provides the search index at results/index once. The index is built by the
# Rust builder from index documents that the stage writes (and deletes again),
# stamped with the corpus hash, and, if the config key `index_cache_dir` is
# set, kept in a content-addressed cache:
#
#   <index_cache_dir>/<key>/      key = SHA-256 over
#       corpus hash (results/corpus_hash.txt, i.e. the content of the OpenAlex data)
#       + SCHEMA_TAG (layout and text analysis of the index)
#       + text fingerprint (the text preparation of the index documents)
#       + builder version (tantivy version in tools/index-builder/Cargo.toml
#         + BUILDER_VERSION of core/constants.py, raised on builder changes)
#
# Other OpenAlex data, schema or builder therefore give a different key and
# is built fresh next to the old entries (which are never changed or deleted by
# the workflow). If the entry of the key exists and its stamp verifies,
# results/index is only a symlink to it, so a new working directory, another
# mode or another retrieval variant reuses the index without building. A damaged
# entry is removed and rebuilt. A new entry is built in a temporary directory
# of the cache and renamed into place, so a failed build leaves no entry.
# Without `index_cache_dir` the index is built directly into results/index.
# `index_threads` (default 4) is the thread count of the builder and also the
# number of processes that write the index documents (one chunk each). (An empty
# cache dir is passed as `--cache-dir=`, which the stage reads as no cache.)
rule index:
    input:
        openalex=OPENALEX,
        corpus_hash="results/corpus_hash.txt",
        builder=BUILDER_BINARY,
        manifest=BUILDER_DIR + "/Cargo.toml",
    output: directory("results/index")
    benchmark: "results/benchmarks/index.tsv"
    params:
        code_hash=CODE_HASH,
        cache_dir=INDEX_CACHE_DIR,
    threads: INDEX_THREADS
    shell: PY + "/BuildIndex.py --openalex {input.openalex} --corpus-hash-file {input.corpus_hash} --out-dir {output} --builder {input.builder} --builder-manifest {input.manifest} --cache-dir={params.cache_dir:q} --threads {threads}"


# Prepares the bibliography entries of one input chunk file. {year} and
# {chunk} are wildcards: Snakemake fills them from the names of the files
# found above, so this rule runs once per chunk file. The input is the chunk
# file itself, so a changed chunk file triggers a rerun.
rule prep:
    input: IN_DIR + "/{year}/{chunk}.jsonl"
    output: "results/prep/{year}/{chunk}/entries.jsonl"
    benchmark: "results/benchmarks/prep/{year}/{chunk}.tsv"
    params: code_hash=CODE_HASH
    shell: PY + "/Prep.py --chunk {input} --out {output}"


# Resolves entries that contain a DOI or arXiv id directly, before any
# language model is called. If the config disables this shortcut, the
# output file is empty, so later rules need no special case. The corpus
# hash file is an input because the index is checked against that hash.
rule resolve_ids:
    input:
        config=CONFIG_FILE,
        entries="results/prep/{year}/{chunk}/entries.jsonl",
        index="results/index",
        corpus_hash="results/corpus_hash.txt",
    output: "results/resolve_ids/{year}/{chunk}/resolved.jsonl"
    benchmark: "results/benchmarks/resolve_ids/{year}/{chunk}.tsv"
    params: code_hash=CODE_HASH
    shell: PY + "/ResolveIds.py --config {input.config} --entries {input.entries} --index-dir {input.index} --corpus-hash-file {input.corpus_hash} --out {output}"


# Extracts title, authors, venue and year with the language model, only
# for the entries that were not resolved by the shortcut above.
rule extract:
    input:
        config=CONFIG_FILE,
        entries="results/prep/{year}/{chunk}/entries.jsonl",
        resolved="results/resolve_ids/{year}/{chunk}/resolved.jsonl",
    output: "results/extract/{year}/{chunk}/extractions.jsonl"
    benchmark: "results/benchmarks/extract/{year}/{chunk}.tsv"
    params: code_hash=CODE_HASH
    shell: PY + "/Extract.py --config {input.config} --entries {input.entries} --resolved {input.resolved} --out {output}"


# Retrieves candidates for every entry and decides which work it cites (stored
# under the tag of the retrieval variant, see the top). The first output holds
# the decisions; with `keep_top_k` a second output holds the candidate lists
# for the recall evaluations. Entries that need no search (resolved by
# identifier, no usable title) get no candidates.
RETRIEVALS = f"results/{TAG}/{{year}}/{{chunk}}/retrievals.jsonl"
STEPS_RECORD = f"results/{TAG}/{{year}}/{{chunk}}/steps.jsonl"
rule retrieve:
    input:
        config=CONFIG_FILE,
        entries="results/prep/{year}/{chunk}/entries.jsonl",
        extractions="results/extract/{year}/{chunk}/extractions.jsonl",
        resolved="results/resolve_ids/{year}/{chunk}/resolved.jsonl",
        index="results/index",
        corpus_hash="results/corpus_hash.txt",
    output: DECISIONS, STEPS_RECORD, *([RETRIEVALS] if KEEP_TOP_K else [])
    benchmark: f"results/benchmarks/retrieve/{TAG}/{{year}}/{{chunk}}.tsv"
    params: code_hash=CODE_HASH
    shell: PY + "/Retrieve.py --config {input.config} --entries {input.entries} --extractions {input.extractions} --resolved {input.resolved} --index-dir {input.index} --corpus-hash-file {input.corpus_hash} --out {output[0]} --steps-out {output[1]}" + (" --retrievals-out {output[2]}" if KEEP_TOP_K else "")


# Writes the product: the output chunk file, a copy of the input chunk in
# which the `ids` dictionary of every bibliography entry is filled, taken
# from the results of the retrieve rule. The input chunk file
# is an input again because the papers are copied from it unchanged, in
# the same order. The index and the corpus hash file are inputs because the
# full work record (DOI, PubMed id) is looked up there. In the f-strings
# below, doubled braces ({{year}}) stay a Snakemake wildcard, while single
# braces ({TAG}) are filled by Python straight away. The script reads no config
# file; the rule still runs again after a config change, because the
# decisions it needs are stored under the tag of the config.
rule export:
    input:
        chunk=IN_DIR + "/{year}/{chunk}.jsonl",
        entries="results/prep/{year}/{chunk}/entries.jsonl",
        results=DECISIONS,
        index="results/index",
        corpus_hash="results/corpus_hash.txt",
    output: OUT_DIR + "/{year}/{chunk}.jsonl"
    benchmark: f"results/benchmarks/export/{TAG}/{{year}}/{{chunk}}.tsv"
    params: code_hash=CODE_HASH
    shell: PY + "/Export.py --chunk {input.chunk} --entries {input.entries} --decisions {input.results} --index-dir {input.index} --corpus-hash-file {input.corpus_hash} --out {output}"
