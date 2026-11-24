#!/bin/sh
# Code commit: 6229cd4 (no title guardrail; {} is NO_RESULT; ABSTAIN merged into
# NO_MATCH). First run at 3899386, rerun at 6229cd4.
# Reruns dev207 with the retrieval chain, from stored extractions only: no
# request is made and no API key is used. Run from the repository root.
#
#   gemma   (production) the three steps alone and the chain
#   llama   the chain
#   grobid  the chain (extractions rebuilt from grobid-cache of the earlier
#           record; no GROBID server is used)
#
# OPENALEX is the OpenAlex data of release 2026-10-14 (works-v6), INDEX_CACHE
# the index cache that holds the entry 634d4392... . WORKROOT holds the fresh
# working directory. Output: runs/2026-10-18-dev207-final/pipeline/<extractor>/ (everything under
# results/ except the index link).
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
R=runs/2026-10-18-dev207-final
OPENALEX=${OPENALEX:-<openalex-root>/works-v6}
INDEX_CACHE=${INDEX_CACHE:-<openalex-root>/index-cache}
WORKROOT=${WORKROOT:-<openalex-root>}
ONLY=${ONLY:-"llama gemma grobid"}   # extractors to run, for a partial rerun
want() { case " $ONLY " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
ROOT=$(pwd)
W=$(mktemp -d "$WORKROOT/run-devfinal-XXXXXX")
SNAKE=".venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 15"
CHUNKS="2005 2012 2018 2022"
mkdir -p "$R/config" "$R/logs" "$R/pipeline"

# config EXTRACTOR TAG STEPS: STEPS is a space-separated list.
config() {
  case $1 in
    gemma) model=google/gemma-4-26B-A4B-it
           cache=$ROOT/runs/2026-10-18-dev207-final/inputs/llm-cache-gemma
           ;;
    *) model=meta-llama/Llama-3.3-70B-Instruct
       cache=$ROOT/data/dev207/llm-cache ;;
  esac
  file=$R/config/$1-$2.yaml
  {
    echo "# $1, steps: $3. No endpoint: only stored answers."
    echo "in_dir: $ROOT/data/dev207/in"
    echo "out_dir: $W/$1/out/$2/run"
    echo "openalex: $OPENALEX"
    echo "extract:"
    echo "  prompt_version: 1"
    echo "  model: $model"
    echo "  cache_dir: $cache"
    echo "top_k: 50"
    echo "use_resolve_ids: false"
    echo "max_error_ratio: 0.0"
    echo "keep_top_k: true"
    echo "log_level: info"
    echo "index_cache_dir: $INDEX_CACHE"
    echo "index_threads: 15"
    echo "steps:"
    for s in $3; do
      echo "  - retrieval: $s"
    done
  } > "$file"
  # One old modification time, so that no config is newer than the extractions.
  touch -d 2026-01-01 "$file"
}

CHAIN="exact_title title_bm25 biblio"
CT=chain_exact_title+title_bm25+biblio

# run EXTRACTOR TAG: prepare once per extractor, then one Snakemake run.
run() {
  $SNAKE all -d "$W/$1" --configfile "$R/config/$1-$2.yaml" \
    > "$R/logs/$1-$2.log" 2>&1
}

prepare() { # extractor first-config-tag
  mkdir -p "$W/$1"
  $SNAKE results/index \
    $(for y in $CHUNKS; do echo results/prep/$y/dev207/entries.jsonl results/resolve_ids/$y/dev207/resolved.jsonl; done) \
    -d "$W/$1" --configfile "$R/config/$1-$2.yaml" > "$R/logs/$1-prepare.log" 2>&1
}

extract_check() { # extractor first-config-tag
  $SNAKE $(for y in $CHUNKS; do echo results/extract/$y/dev207/extractions.jsonl; done) \
    -d "$W/$1" --configfile "$R/config/$1-$2.yaml" > "$R/logs/$1-extract.log" 2>&1
  # Any error row is a cache miss or a malformed answer: the run must fail.
  if grep -l '"status": "error"' "$W"/$1/results/extract/*/dev207/extractions.jsonl; then
    echo "error rows in the $1 extractions (cache miss?)" >&2; exit 1
  fi
}

finish() { # extractor
  mkdir -p "$R/pipeline/$1"
  rsync -a --exclude index "$W/$1/results/" "$R/pipeline/$1/"
}

if want llama; then
  config llama $CT "$CHAIN"
  prepare llama $CT; extract_check llama $CT; run llama $CT; finish llama
fi

# Gemma, production
if want gemma; then
  config gemma $CT "$CHAIN"
  for s in $CHAIN; do config gemma $s $s; done
  prepare gemma $CT; extract_check gemma $CT
  for t in exact_title title_bm25 biblio $CT; do run gemma $t; done
  finish gemma
fi

# GROBID: the extractions come from the TEI replies of the stored cache.
if want grobid; then
  config grobid $CT "$CHAIN"
  prepare grobid $CT
  .venv/bin/python tools/ablation/GrobidExtract.py --run-dir "$W/grobid" \
    --cache-dir runs/2026-10-18-dev207-final/inputs/grobid-cache \
    > "$R/logs/grobid-extract.log" 2>&1
  if grep -l '"status": "error"' "$W"/grobid/results/extract/*/dev207/extractions.jsonl; then
    echo "GROBID extraction has error rows (cache miss?)" >&2; exit 1
  fi
  run grobid $CT; finish grobid
fi
echo "work directory: $W"
