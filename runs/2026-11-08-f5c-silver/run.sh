#!/bin/sh
# F5c: the final silver record with the final code. F5b rescored the decisions
# of runs/2026-11-08-rework4-silver (RW4-M), which the earlier pipeline code
# made, before the fix F3d (surname-first reading needs a surname-shaped first
# word). F5c reruns the Gemma production chain of RW4-M on chain-test and
# chain-dev with the current code, cache-only (copies of the RW4-M answer
# stores, SCADS_API_KEY and OPENALEX_API_KEY unset; any error row stops the
# script), and scores the new decisions exactly as F5b does: D1 labels, bucket
# sidecar and version groups, three era bins. Gold, version classes, duplicate
# classes, strata and entry years are those of F5b (chain-<split>/ of F5b; the
# regenerable files come from `runs/2026-11-08-f5b-silver/run.sh silver`).
# OPENALEX (works-v6), INDEX_CACHE (with entry 634d4392...) and WORKROOT
# (scratch) are set by the caller; the index is only read. Run from the
# repository root:
#
#   sh runs/2026-11-08-f5c-silver/run.sh chain test      # also dev
#   sh runs/2026-11-08-f5c-silver/run.sh evaluate test   # also dev
#   python3 runs/2026-11-08-f5c-silver/Compare.py        # comparison, diff
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
N=runs/2026-11-08-f5c-silver
F=runs/2026-11-08-f5b-silver
R=runs/2026-11-04-silver-hpc
M=runs/2026-11-08-rework4-silver
stage=${1:?usage: run.sh chain|evaluate SPLIT}
SPLIT=${2:?split: test or dev}
CT=chain_exact_title+title_bm25+biblio
ROOT=$(pwd)
INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}

case $stage in
chain)
  OPENALEX=${OPENALEX:?set OPENALEX to the works directory}
  WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
  C=$N/chain-$SPLIT
  IN=$R/chain-$SPLIT/input/in
  mkdir -p $C/logs $C/pipeline
  W=$(mktemp -d "$WORKROOT/run-f5csilver-$SPLIT-XXXXXX")
  # The answer store of RW4-M is copied, so that the record stays untouched.
  mkdir -p "$W/llm-cache"
  cp $M/llm-cache-$SPLIT/answers.sqlite "$W/llm-cache/"
  CONFIG=$C/config.yaml
  {
    echo "# gemma production chain on the HPC silver $SPLIT split, cache-only:"
    echo "# no endpoint, answers from a copy of the RW4-M store llm-cache-$SPLIT."
    echo "in_dir: $ROOT/$IN"
    echo "out_dir: $W/out/$CT/run"
    echo "openalex: $OPENALEX"
    echo "extract:"
    echo "  prompt_version: 1"
    echo "  model: google/gemma-4-26B-A4B-it"
    echo "  cache_dir: $W/llm-cache"
    echo "  cache_store: sqlite"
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
  SNAKE=".venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 15"
  $SNAKE results/index -d "$W" --configfile "$CONFIG" > "$C/logs/index.log" 2>&1
  $SNAKE $(for f in $IN/*/*.jsonl; do
      y=$(basename $(dirname $f)); c=$(basename $f .jsonl)
      echo results/extract/$y/$c/extractions.jsonl
    done) -d "$W" --configfile "$CONFIG" > "$C/logs/extract.log" 2>&1
  if grep -c '"status": "error"' "$W"/results/extract/*/*/extractions.jsonl \
      | grep -v ':0$'; then
    echo "error rows in the extractions (cache miss?)" >&2; exit 1
  fi
  $SNAKE all -d "$W" --configfile "$CONFIG" > "$C/logs/chain.log" 2>&1
  rsync -a --exclude index "$W/results/" "$C/pipeline/"
  echo "work directory: $W"
  ;;
evaluate)
  IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
  HASH=$R/inputs/corpus_hash.txt
  DIST=$R/classify/M/report.json
  JOINT=$R/classify/M/entries.jsonl.gz
  C=$N/chain-$SPLIT
  G=$F/chain-$SPLIT/gold
  E=$C/evaluation
  P=$C/pipeline
  mkdir -p $E
  # The rows of the kept positives (F5b labels), as F5b's MakeGold.py.
  python3 $N/MakeScored.py $SPLIT
  POS_ENTRIES=$(echo $C/scored/*/entries.jsonl)
  POS_DEC=$(echo $C/scored/*/decisions.jsonl)
  POS_RET=$(echo $C/scored/*/retrievals.jsonl)
  ALL_ENTRIES="$POS_ENTRIES $(echo $P/prep/*/n2/entries.jsonl)"
  ALL_DEC="$POS_DEC $(echo $P/$CT/*/n2/decisions.jsonl)"
  ALL_RET="$POS_RET $(echo $P/$CT/*/n2/retrievals.jsonl)"
  uv run --frozen python tools/openalex/ExtendCorpus.py \
    --corpus data/dev207/corpus/works.jsonl --index-dir $IDX \
    --corpus-hash-file $HASH --from-index --decisions $ALL_DEC \
    --retrievals $ALL_RET --labels $G/labels.jsonl \
    --classes $G/version_classes.jsonl --out $E/works-extended.jsonl
  gzip -nf $E/works-extended.jsonl
  uv run --frozen python tools/openalex-subset/BuildIdentityBuckets.py \
    --corpus $E/works-extended.jsonl.gz --labels $G/labels.jsonl \
    --classes $G/version_classes.jsonl --gold-source $G/gold_source.jsonl \
    --out $E/buckets.jsonl --out-version-groups $E/version-groups.jsonl \
    > $E/buckets.txt
  SCORE="--labels $G/labels.jsonl --classes $G/version_classes.jsonl \
    --buckets $E/buckets.jsonl --version-groups $E/version-groups.jsonl"
  uv run --frozen python tools/evaluation/Evaluate.py --entries $POS_ENTRIES \
    --decisions $POS_DEC $SCORE --out $E/metrics-chain.json
  uv run --frozen python tools/evaluation/EvaluateRecall.py \
    --entries $POS_ENTRIES --retrievals $POS_RET --decisions $POS_DEC $SCORE \
    --out $E/recall-chain.json
  uv run --frozen python tools/evaluation/EvaluateStrata.py \
    --entries $ALL_ENTRIES --decisions $ALL_DEC $SCORE \
    --strata $F/chain-$SPLIT/strata.jsonl \
    --distribution $DIST --duplicate-classes $G/duplicate_classes.jsonl \
    --joint-entries $JOINT --entry-years $F/chain-$SPLIT/entry-years.jsonl \
    --works $E/works-extended.jsonl.gz \
    --out $E/strata-chain.json > $E/strata-chain.txt
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
