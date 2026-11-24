#!/bin/sh
# Step ablation on the silver test split with the final code: each retrieval
# step of the production chain (exact_title, title_bm25, biblio) alone, against
# the full chain, scored exactly like the final silver record F5c
# (runs/2026-11-08-f5c-silver): D1 labels of F5b, bucket sidecar and version
# groups, three era bins, version-aware headline and strict. The full chain is
# the F5c chain itself (no code change since F5c touches a decision, see the
# README), so only the three single-step chains are run.
#
# Cache-only: the Gemma answers come from a copy of the RW4-M answer store
# (runs/2026-11-08-rework4-silver/llm-cache-test), SCADS_API_KEY and
# OPENALEX_API_KEY are unset, and the script stops on any error row (cache
# miss). OPENALEX (works-v6), INDEX_CACHE (with entry 634d4392...) and WORKROOT
# (scratch) are set by the caller; the index is only read. The regenerable F5b
# inputs must exist (`sh runs/2026-11-08-f5b-silver/run.sh silver`). Run from
# the repository root:
#
#   sh runs/2026-11-08-silver-ablations-final/run.sh chain      # three chains
#   sh runs/2026-11-08-silver-ablations-final/run.sh evaluate   # scores
#   sh runs/2026-11-08-silver-ablations-final/run.sh analyse    # step analysis
#   sh runs/2026-11-08-silver-ablations-final/run.sh figure     # figure
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
N=runs/2026-11-08-silver-ablations-final
F=runs/2026-11-08-f5b-silver
C5=runs/2026-11-08-f5c-silver/chain-test
R=runs/2026-11-04-silver-hpc
M=runs/2026-11-08-rework4-silver
CT=chain_exact_title+title_bm25+biblio
STEPS="exact_title title_bm25 biblio"
VARIANTS="production $STEPS"
IN=$R/chain-test/input/in
ROOT=$(pwd)
INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
stage=${1:?usage: run.sh chain|evaluate|analyse|figure}

# vdir VARIANT: the directory that holds the year directories of a variant.
vdir() {
  case $1 in
    production) echo $C5/pipeline/$CT ;;
    *) echo $N/pipeline/$1 ;;
  esac
}

case $stage in
chain)
  OPENALEX=${OPENALEX:?set OPENALEX to the works directory}
  WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
  mkdir -p $N/config $N/logs $N/pipeline
  W=$(mktemp -d "$WORKROOT/run-silverabl-final-XXXXXX")
  # The answer store of RW4-M is copied, so that the record stays untouched.
  mkdir -p "$W/llm-cache"
  cp $M/llm-cache-test/answers.sqlite "$W/llm-cache/"
  SNAKE=".venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 15"
  for t in $STEPS; do
    {
      echo "# gemma, step $t alone, on the HPC silver test split, cache-only:"
      echo "# no endpoint, answers from a copy of the RW4-M store llm-cache-test."
      echo "in_dir: $ROOT/$IN"
      echo "out_dir: $W/out/$t/run"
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
      echo "  - retrieval: $t"
    } > $N/config/$t.yaml
  done
  # Index and extraction once (they do not depend on the steps), then a check
  # for error rows, then the three chains in the same work directory.
  FIRST=$N/config/exact_title.yaml
  $SNAKE results/index -d "$W" --configfile $FIRST > $N/logs/index.log 2>&1
  $SNAKE $(for f in $IN/*/*.jsonl; do
      y=$(basename $(dirname $f)); c=$(basename $f .jsonl)
      echo results/extract/$y/$c/extractions.jsonl
    done) -d "$W" --configfile $FIRST > $N/logs/extract.log 2>&1
  if grep -c '"status": "error"' "$W"/results/extract/*/*/extractions.jsonl \
      | grep -v ':0$'; then
    echo "error rows in the extractions (cache miss?)" >&2; exit 1
  fi
  for t in $STEPS; do
    $SNAKE all -d "$W" --configfile $N/config/$t.yaml > $N/logs/$t.log 2>&1
    rsync -a "$W/results/$t/" $N/pipeline/$t/
  done
  # The extractions must equal those of F5c, so that the variants differ in
  # the retrieval steps only.
  for f in "$W"/results/extract/*/*/extractions.jsonl; do
    rel=${f#$W/results/}
    cmp -s "$f" $C5/pipeline/$rel || { echo "extractions differ: $rel" >&2; exit 1; }
  done
  echo "work directory: $W"
  ;;
evaluate)
  WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
  IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
  HASH=$R/inputs/corpus_hash.txt
  DIST=$R/classify/M/report.json
  JOINT=$R/classify/M/entries.jsonl.gz
  G=$F/chain-test/gold
  E=$N/evaluation
  mkdir -p $E
  # Rows of the kept positives (F5b labels) per variant, as F5c's
  # MakeScored.py; the entry rows are those F5c scored. Regenerable, so they
  # go to a scratch directory and are not committed.
  S=$(mktemp -d "$WORKROOT/scored-silverabl-final-XXXXXX")
  python3 $N/Scored.py "$S" $(for v in $VARIANTS; do echo $v=$(vdir $v); done)
  POS_ENTRIES=$(echo $C5/scored/*/entries.jsonl)
  N2_ENTRIES=$(echo $C5/pipeline/prep/*/n2/entries.jsonl)
  # Extended corpus and buckets over the union of the candidates and the
  # decisions of all four variants, so that every variant is scored on one
  # basis; the production scores are checked against F5c in the README.
  DEC=$(for v in $VARIANTS; do
      echo $S/$v/*/decisions.jsonl $(vdir $v)/*/n2/decisions.jsonl; done)
  RET=$(for v in $VARIANTS; do
      echo $S/$v/*/retrievals.jsonl $(vdir $v)/*/n2/retrievals.jsonl; done)
  uv run --frozen python tools/openalex/ExtendCorpus.py \
    --corpus data/dev207/corpus/works.jsonl --index-dir $IDX \
    --corpus-hash-file $HASH --from-index --decisions $DEC \
    --retrievals $RET --labels $G/labels.jsonl \
    --classes $G/version_classes.jsonl --out $E/works-extended.jsonl
  gzip -nf $E/works-extended.jsonl
  uv run --frozen python tools/openalex-subset/BuildIdentityBuckets.py \
    --corpus $E/works-extended.jsonl.gz --labels $G/labels.jsonl \
    --classes $G/version_classes.jsonl --gold-source $G/gold_source.jsonl \
    --out $E/buckets.jsonl --out-version-groups $E/version-groups.jsonl \
    > $E/buckets.txt
  SCORE="--labels $G/labels.jsonl --classes $G/version_classes.jsonl \
    --buckets $E/buckets.jsonl --version-groups $E/version-groups.jsonl"
  for v in $VARIANTS; do
    uv run --frozen python tools/evaluation/EvaluateStrata.py \
      --entries $POS_ENTRIES $N2_ENTRIES \
      --decisions $S/$v/*/decisions.jsonl $(vdir $v)/*/n2/decisions.jsonl \
      $SCORE --strata $F/chain-test/strata.jsonl \
      --distribution $DIST --duplicate-classes $G/duplicate_classes.jsonl \
      --joint-entries $JOINT --entry-years $F/chain-test/entry-years.jsonl \
      --works $E/works-extended.jsonl.gz \
      --out $E/strata-$v.json > $E/strata-$v.txt
  done
  # Paired statistics of every step against the chain on the kept positives
  # (version-aware): production minus step in correct entries, bootstrap over
  # the citing papers.
  RUNS=""; PAIRS=""
  for v in $VARIANTS; do
    RUNS="$RUNS --run $v=$(echo $S/$v/*/decisions.jsonl | tr ' ' ,)"
    [ $v = production ] || PAIRS="$PAIRS --compare production $v \
      --contrast production $v $v $v"
  done
  uv run --frozen python tools/evaluation/PairedStats.py --entries $POS_ENTRIES \
    $SCORE --seed 42 --resamples 10000 $RUNS $PAIRS \
    --out $E/paired.json > $E/paired.txt
  echo "scored rows: $S"
  ;;
analyse)
  # What each step decides alone and inside the chain, on the kept positives
  # (StepAnalysis skips the entries without a D1 label). StepAnalysis expects
  # the chain and its steps under one pipeline root, so a scratch root of
  # symbolic links is built. No false-link column: the N2 cue entries are not
  # verified absences.
  WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
  G=$F/chain-test/gold
  E=$N/evaluation
  P=$(mktemp -d "$WORKROOT/steps-silverabl-final-XXXXXX")
  ln -s $ROOT/$C5/pipeline/prep $P/prep
  ln -s $ROOT/$C5/pipeline/$CT $P/$CT
  for t in $STEPS; do ln -s $ROOT/$N/pipeline/$t $P/$t; done
  uv run --frozen python tools/evaluation/StepAnalysis.py --pipeline $P \
    --chain $CT --steps $STEPS --split test \
    --labels $G/labels.jsonl --classes $G/version_classes.jsonl \
    --buckets $E/buckets.jsonl --version-groups $E/version-groups.jsonl \
    --out $N/step-analysis
  ;;
figure)
  mkdir -p $N/figures
  uv run --frozen --group plots python tools/plots/PlotSilver.py steps \
    --record $N --out $N/figures/ablation-steps.pdf
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
