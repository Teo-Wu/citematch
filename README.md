# citematch

**citematch** matches bibliography entries of arXiv papers to works in OpenAlex.
It is the reference-matching implementation developed for the bachelor thesis
*Improving the Citation Accuracy of UnarXive: A Study of Reference-Resolution
Errors and Matching-Stage Improvements* (Yutong Wu, 2026).

citematch is a clean re-implementation and drop-in replacement for the
reference-matching stage of unarXive (`src/match_references_openalex.py`): it
reads `<in_dir>/<year>/<chunk>.jsonl` and writes `<out_dir>/<year>/<chunk>.jsonl`
with the same papers in the same order, populating each bibliography entry's
`ids` dictionary so downstream unarXive stages (`extend_matched.py`) run
unchanged.

The code is released under the MIT Licence (`LICENSE`). Data licences are
documented in `data/ATTRIBUTION.md`.

## Pipeline Overview

The workflow is orchestrated by Snakemake (`Snakefile`) with one input chunk
file as the unit of parallel work:

1. **Prep** — parses each chunk into one record per bibliography entry
   (`paper_id#bib_key`).
2. **HashCorpus & BuildIndex** — hashes the OpenAlex corpus and builds a
   Tantivy search index (`tools/index-builder/`).
3. **ResolveIds** — resolves entries that already carry a DOI or arXiv
   identifier directly before calling any extractor.
4. **Extract** — parses raw reference strings into structured metadata
   (title, authors, venue, year) via an OpenAI-compatible LLM endpoint or
   GROBID, with on-disk response caching.
5. **Retrieve** — runs the configured retrieval stage or chain
   (production chain: `exact_title` → `title_bm25` → `biblio`) and writes
   linking decisions (`decisions.jsonl`).
6. **Export** — writes the output chunk files with populated `ids` fields.

## Quickstart

Requirements: Python ≥ 3.12, [uv](https://docs.astral.sh/uv/), and a Rust
toolchain (for `tools/index-builder`).

```bash
# Install Python dependencies
uv sync

# Build the Tantivy index builder
cargo build --release --locked --manifest-path tools/index-builder/Cargo.toml

# Run the test suite
uv run pytest

# Run the pipeline (replace <root> placeholders in a copy of the template config first;
# invoke .venv/bin/snakemake directly rather than `uv run snakemake`)
.venv/bin/snakemake --cores 4 --configfile <your-config.yaml>
```

For live LLM extraction against an OpenAI-compatible endpoint, set
`SCADS_API_KEY` (and set `extract.endpoint` in your config YAML).

## Repository Layout

- `Snakefile` — Snakemake workflow connecting all pipeline stages.
- `module/citematch/` — core Python package (core utilities, linking,
  retrieval, evaluation).
- `stages/` — thin CLI entry points invoked by Snakemake rules.
- `tools/` — Tantivy index builder (`tools/index-builder/`), dataset
  construction utilities (`tools/dataset/`), and thesis plotting scripts
  (`tools/plots/`).
- `data/` — gold-standard benchmarks (`dev207`, `test89`), cached extraction
  outputs, and attribution (`data/README.md`, `data/ATTRIBUTION.md`).
- `runs/` — experiment records, configs, logs, metrics, and figures reported
  in the thesis (each run directory has its own `README.md`).
- `tests/` — unit and integration test suite.
