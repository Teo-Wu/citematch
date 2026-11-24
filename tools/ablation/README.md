# Ablation tools

Scripts for single ablation experiments. They are not part of the pipeline,
are not wired into the Snakefile and are kept simpler than the pipeline code;
they exist so that an ablation can be repeated from the repository.

## GROBID as the extractor (`GrobidExtract.py`)

Replaces the LLM extraction by GROBID (the CRF reference parser of the
original unarXive code) to test how strongly the retrieval variants depend on
the extractor. Everything else stays as in the reference run.

1. Start a GROBID server, for example
   `docker run --rm -p 8070:8070 lfoppiano/grobid:0.8.2` (or one on another
   host; pass `--grobid-url`).
2. Make a run directory `$GR` with the reference config (`cfg.yaml` of the
   reference run, with `openalex`, `index_cache_dir` and `index_threads`) and
   let Snakemake create prep, the corpus hash and the index link:
   `.venv/bin/snakemake -s Snakefile -d $GR --configfile $GR/cfg.yaml
   --config out_dir=$GR/out/title_bm25 -c 15 results/index
   $(for y in 2005 2012 2018 2022; do echo results/prep/$y/dev207/entries.jsonl; done)`.
3. Extract with GROBID:
   `.venv/bin/python tools/ablation/GrobidExtract.py --run-dir $GR
   --cache-dir $GR/grobid-cache`. It writes `results/extract/…/extractions.jsonl`
   in the pipeline's format; consolidation is off, so no identifier or title
   comes from outside.
4. Retrieve and decide with the pipeline's stage scripts per chunk (or run
   Snakemake with `--rerun-triggers mtime`; the extract files are then newer
   than their inputs and are kept):
   `stages/Retrieve.py --config $GR/cfg.yaml --entries … --extractions …
   --resolved … --index-dir $GR/results/index --corpus-hash-file
   $GR/results/corpus_hash.txt --out $GR/results/<tag>/<year>/dev207/decisions.jsonl
   --retrievals-out $GR/results/<tag>/<year>/dev207/retrievals.jsonl`
   for title_bm25 and exact_title (config with `retrieval: exact_title` and
   `keep_top_k: true`); the same call writes the decisions.
5. Score with the union buckets as in `runs/2026-10-18-dev207-final/evaluate.sh`,
   after extending them with
   the GROBID candidates (`tools/openalex/ExtendCorpus.py`,
   `tools/openalex-subset/BuildIdentityBuckets.py`).
