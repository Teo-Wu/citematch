#!/bin/sh
# Final pipeline (strict same version, tolerant surname
# match, malformed-answer retry, title check, fetch stage). Copy of
# runs/2026-10-18-test89-final/run.sh with R and the work directory name changed;
# OPENALEX, INDEX_CACHE and WORKROOT must be set by the caller.
# Reruns the hypotheses of the test-set protocol section 20 that remain after
# the guardrail was dropped, from stored extractions only: no request is made
# and no API key is used. Run from the repository root.
#
#   gemma   (production) H2 exact_title alone, H1 the chain
#   grobid  H3 chain (extractions rebuilt from the stored TEI replies of
#           runs/2026-10-18-test89-final/inputs/grobid-cache; no GROBID server)
#   llama   H4 chain
#   steps   title_bm25 and biblio alone on the Gemma extraction, input of
#           tools/evaluation/StepAnalysis.py (not a hypothesis of section 20)
#
# OPENALEX is the OpenAlex data of release 2026-10-14 (works-v6), INDEX_CACHE
# the index cache that holds the entry 634d4392... . WORKROOT holds the fresh
# working directory. Output: runs/2026-11-08-rework4-test89/pipeline/<extractor>/ (everything under
# results/ except the index link).
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
R=runs/2026-11-08-rework4-test89
OPENALEX=${OPENALEX:?set OPENALEX to the works-v6 directory}
INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
ONLY=${ONLY:-"gemma grobid llama steps"}   # extractors to run, for a partial run
want() { case " $ONLY " in *" $1 "*) return 0 ;; *) return 1 ;; esac; }
ROOT=$(pwd)
W=$(mktemp -d "$WORKROOT/run-rw4test-XXXXXX")
SNAKE=".venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 15"
CHUNKS="2005 2012 2018 2022"
mkdir -p "$R/config" "$R/logs" "$R/pipeline"

# config EXTRACTOR TAG STEPS: STEPS is a space-separated list.
config() {
  case $1 in
    llama) model=meta-llama/Llama-3.3-70B-Instruct
           cache=$ROOT/data/test89/llm-cache-llama ;;
    *) model=google/gemma-4-26B-A4B-it
       cache=$ROOT/data/test89/llm-cache ;;
  esac
  file=$R/config/$1-$2.yaml
  {
    echo "# $1, steps: $3. No endpoint: only stored answers."
    echo "in_dir: $ROOT/data/test89/in"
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

# run EXTRACTOR TAG: one Snakemake run of the tag.
run() {
  $SNAKE all -d "$W/$1" --configfile "$R/config/$1-$2.yaml" \
    > "$R/logs/$1-$2.log" 2>&1
}

prepare() { # extractor first-config-tag
  mkdir -p "$W/$1"
  $SNAKE results/index \
    $(for y in $CHUNKS; do echo results/prep/$y/test89/entries.jsonl results/resolve_ids/$y/test89/resolved.jsonl; done) \
    -d "$W/$1" --configfile "$R/config/$1-$2.yaml" > "$R/logs/$1-prepare.log" 2>&1
}

extract_check() { # extractor first-config-tag
  $SNAKE $(for y in $CHUNKS; do echo results/extract/$y/test89/extractions.jsonl; done) \
    -d "$W/$1" --configfile "$R/config/$1-$2.yaml" > "$R/logs/$1-extract.log" 2>&1
  # Any error row is a cache miss or a malformed answer: the run must fail.
  if grep -l '"status": "error"' "$W"/$1/results/extract/*/test89/extractions.jsonl; then
    echo "error rows in the $1 extractions (cache miss?)" >&2; exit 1
  fi
}

finish() { # extractor
  mkdir -p "$R/pipeline/$1"
  rsync -a --exclude index "$W/$1/results/" "$R/pipeline/$1/"
}

# Gemma, production: H2, H1.
if want gemma; then
  config gemma exact_title exact_title
  config gemma $CT "$CHAIN"
  prepare gemma $CT; extract_check gemma $CT
  for t in exact_title $CT; do run gemma $t; done
  finish gemma
fi

# GROBID, H3: the extractions come from the TEI replies of the stored cache.
if want grobid; then
  config grobid $CT "$CHAIN"
  prepare grobid $CT
  .venv/bin/python tools/ablation/GrobidExtract.py --run-dir "$W/grobid" \
    --cache-dir runs/2026-10-18-test89-final/inputs/grobid-cache \
    > "$R/logs/grobid-extract.log" 2>&1
  if grep -l '"status": "error"' "$W"/grobid/results/extract/*/test89/extractions.jsonl; then
    echo "GROBID extraction has error rows (cache miss?)" >&2; exit 1
  fi
  run grobid $CT; finish grobid
fi

# Llama, H4.
if want llama; then
  config llama $CT "$CHAIN"
  prepare llama $CT; extract_check llama $CT; run llama $CT; finish llama
fi
# The steps alone, for the step analysis of H1. Only the two tag directories
# are added to pipeline/gemma.
if want steps; then
  config gemma title_bm25 title_bm25
  config gemma biblio biblio
  prepare gemma title_bm25; extract_check gemma title_bm25
  for t in title_bm25 biblio; do
    run gemma $t
    rsync -a "$W/gemma/results/$t" "$R/pipeline/gemma/"
  done
fi
echo "work directory: $W"
