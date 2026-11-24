#!/bin/sh
# H2: production Gemma chain on one split of the HPC silver set (positives and
# N2 negatives). Copy of runs/2026-11-03-silver-poc/chain/run.sh with: a split
# argument (dev or test; own directory chain-<split>), the answer store
# cache_store: sqlite, seeded in "prepare" from the Gemma caches of the POC
# record, extraction with -c 1 (as chain-hand of the POC, after HTTP 429), and
# the distribution of classify/M (design-weighted, role M, 1998 excluded).
# Run from the repository root root:
#
#   sh runs/2026-11-04-silver-hpc/chain/run.sh test prepare   # no key, no LLM call
#   sh runs/2026-11-04-silver-hpc/chain/run.sh test dry       # Snakemake dry run
#   SCADS_API_KEY=... sh runs/2026-11-04-silver-hpc/chain/run.sh test run
#   sh runs/2026-11-04-silver-hpc/chain/run.sh test evaluate  # no key, no LLM call
#
# The key is read by the extraction only from the environment (stage "run").
# The number of model calls per split is in the README (H2). It stops at any
# error row. Production config: Gemma, resolve_ids OFF, chain
# exact_title -> title_bm25 -> biblio, index cache entry 634d4392... .
set -e
R=runs/2026-11-04-silver-hpc
POC=runs/2026-11-03-silver-poc
SPLIT=${1:?usage: run.sh dev|test prepare|dry|run|evaluate}
case $SPLIT in dev|test) ;; *) echo "split must be dev or test" >&2; exit 2 ;; esac
shift
C=$R/chain-$SPLIT
OPENALEX=${OPENALEX:?set OPENALEX to the works directory}
INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
ROOT=$(pwd)
SNAKE=".venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 15"
CT=chain_exact_title+title_bm25+biblio
CONFIG=$C/config.yaml
stage=${1:?usage: run.sh dev|test prepare|dry|run|evaluate}

workdir() { cat "$C/workdir.txt"; }

case $stage in
prepare)
  unset SCADS_API_KEY OPENALEX_API_KEY
  # 1. Inputs of the split from the silver set (in/, gold/, strata.jsonl).
  mkdir -p $C
  python3 $R/chain/MakeInput.py $R/silver $C/input $SPLIT
  # 2. A fresh working directory and the config (absolute paths; no key in it).
  W=$(mktemp -d "$WORKROOT/run-hpcsilver-$SPLIT-XXXXXX")
  echo "$W" > "$C/workdir.txt"
  mkdir -p "$C/llm-cache"
  # 3. Seed the SQLite answer store with the Gemma answers of the POC record;
  #    an entry whose raw string the POC already extracted is not requested.
  for src in chain chain-hand chain-robust chain-synth; do
    uv run --frozen python tools/ImportLlmCache.py --src $POC/$src/llm-cache \
      --dst $C/llm-cache
  done
  {
    echo "# gemma production chain on the HPC silver $SPLIT split. Live extraction:"
    echo "# the key comes from SCADS_API_KEY; answers are cached in llm-cache."
    echo "in_dir: $ROOT/$C/input/in"
    echo "out_dir: $W/out/$CT/run"
    echo "openalex: $OPENALEX"
    echo "extract:"
    echo "  prompt_version: 1"
    echo "  model: google/gemma-4-26B-A4B-it"
    echo "  cache_dir: $ROOT/$C/llm-cache"
    echo "  cache_store: sqlite"
    echo "  endpoint: https://llm.scads.ai/v1"
    echo "top_k: 50"
    echo "use_resolve_ids: false"
    echo "max_error_ratio: 0.0"
    echo "keep_top_k: true"
    echo "log_level: info"
    echo "index_cache_dir: $INDEX_CACHE"
    echo "index_threads: 15"
    echo "steps:"
    echo "  - retrieval: exact_title"
    echo "  - retrieval: title_bm25"
    echo "  - retrieval: biblio"
  } > "$CONFIG"
  ;;
dry)
  unset SCADS_API_KEY OPENALEX_API_KEY
  $SNAKE all -n -d "$(workdir)" --configfile "$CONFIG"
  ;;
run)
  : "${SCADS_API_KEY:?set SCADS_API_KEY in the environment}"
  W=$(workdir)
  mkdir -p "$C/logs" "$C/pipeline"
  # Index, prep and extraction first, so that an error row stops the run
  # before the retrieval; then the whole chain.
  $SNAKE results/index -d "$W" --configfile "$CONFIG" > "$C/logs/index.log" 2>&1
  .venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 1 $(for f in $C/input/in/*/*.jsonl; do
      y=$(basename $(dirname $f)); c=$(basename $f .jsonl)
      echo results/extract/$y/$c/extractions.jsonl
    done) -d "$W" --configfile "$CONFIG" > "$C/logs/extract.log" 2>&1
  if grep -l '"status": "error"' "$W"/results/extract/*/*/extractions.jsonl; then
    echo "error rows in the extractions" >&2; exit 1
  fi
  $SNAKE all -d "$W" --configfile "$CONFIG" > "$C/logs/chain.log" 2>&1
  rsync -a --exclude index "$W/results/" "$C/pipeline/"
  ;;
evaluate)
  unset SCADS_API_KEY OPENALEX_API_KEY
  P=$C/pipeline
  E=$C/evaluation
  G=$C/input/gold
  # Version classes of the silver set (BuildSilverSet.py --index): per gold work
  # its other records in the index, so that a correct journal or preprint twin
  # scores correct, as in dev207. input/gold/version_classes.jsonl is the part of
  # silver/version_classes.jsonl for the gold works of the split.
  CLASSES=$G/version_classes.jsonl
  HASH=$R/inputs/corpus_hash.txt
  mkdir -p $E
  # 0. Duplicate classes of the gold works (tools/dataset/BuildDuplicateClasses.py):
  #    other index records with the same title, first author and a year within
  #    two. A separate file; scoring reports strict and duplicate-aware.
  uv run python tools/dataset/BuildDuplicateClasses.py --labels $G/labels.jsonl \
    --index-dir $IDX --corpus-hash-file $HASH --out $G/duplicate_classes.jsonl \
    --out-report $G/duplicate_classes.report.json
  # Positives (silver split) alone for Evaluate.py: every entry has a label.
  POS_ENTRIES=$(echo $P/prep/*/$SPLIT/entries.jsonl)
  POS_DEC=$(echo $P/$CT/*/$SPLIT/decisions.jsonl)
  POS_RET=$(echo $P/$CT/*/$SPLIT/retrievals.jsonl)
  ALL_ENTRIES="$POS_ENTRIES $(echo $P/prep/*/n2/entries.jsonl)"
  ALL_DEC="$POS_DEC $(echo $P/$CT/*/n2/decisions.jsonl)"
  ALL_RET="$POS_RET $(echo $P/$CT/*/n2/retrievals.jsonl)"
  # 1. Extended corpus over every candidate and decision, records from the
  #    index (--from-index), and identity buckets: every DOI and arXiv id found
  #    in the original string puts its version into the bucket of the gold work.
  uv run python tools/openalex/ExtendCorpus.py --corpus data/dev207/corpus/works.jsonl \
    --index-dir $IDX --corpus-hash-file $HASH --from-index \
    --decisions $ALL_DEC --retrievals $ALL_RET --labels $G/labels.jsonl \
    --classes $CLASSES --out $E/works-extended.jsonl
  gzip -nf $E/works-extended.jsonl
  uv run python tools/openalex-subset/BuildIdentityBuckets.py \
    --corpus $E/works-extended.jsonl.gz --labels $G/labels.jsonl \
    --classes $CLASSES --gold-source $G/gold_source.jsonl \
    --out $E/buckets.jsonl
  SCORE="--labels $G/labels.jsonl --classes $CLASSES --buckets $E/buckets.jsonl"
  # 2. Accuracy and recall on the positives.
  uv run python tools/evaluation/Evaluate.py --entries $POS_ENTRIES \
    --decisions $POS_DEC $SCORE --out $E/metrics-chain.json
  uv run python tools/evaluation/EvaluateRecall.py --entries $POS_ENTRIES \
    --retrievals $POS_RET --decisions $POS_DEC $SCORE --out $E/recall-chain.json
  # 3. Per stratum, reweighted to the ClassifyEntries distribution (rule_target
  #    shares of the M papers, design-weighted, 1998 excluded), with the N2
  #    false-link rate.
  uv run python tools/evaluation/EvaluateStrata.py --entries $ALL_ENTRIES \
    --decisions $ALL_DEC $SCORE --strata $C/input/strata.jsonl \
    --distribution $R/classify/M/report.json \
    --duplicate-classes $G/duplicate_classes.jsonl \
    --joint-entries $R/classify/M/entries.jsonl.gz \
    --works $E/works-extended.jsonl.gz \
    --out $E/strata-chain.json > $E/strata-chain.txt
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
