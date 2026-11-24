#!/bin/sh
# Compares citematch (Gemma production chain) with the links released in the
# unarXive 2024 release on three sets: the silver test part (28,432 entries),
# dev207 and test89. No model call and no network: SCADS_API_KEY and
# OPENALEX_API_KEY are unset. Run from the repository root. DATA is the
# directory that holds the untracked inputs of the silver records (default:
# the repository root); INDEX_CACHE is the index cache directory (score only;
# the index is only read).
#
#   sh runs/2026-11-18-silver-released/run.sh request          # local: 3 lists
#   (run the HPC commands of README.md, copy the exports to inputs/export-2024/)
#   sh runs/2026-11-18-silver-released/run.sh score silver-test
#   sh runs/2026-11-18-silver-released/run.sh score dev207
#   sh runs/2026-11-18-silver-released/run.sh score test89
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
N=runs/2026-11-18-silver-released
F=runs/2026-11-08-f5b-silver
C=runs/2026-11-08-f5c-silver
R=runs/2026-11-04-silver-hpc
DATA=${DATA:-.}
stage=${1:?usage: run.sh request, or run.sh score silver-test|dev207|test89}
LAYERS="identifiers unarxive2022 unarxive2024_falcon combined"
CT=chain_exact_title+title_bm25+biblio
ALIAS=runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv
DEV=runs/2026-10-18-dev207-final
T89=runs/2026-11-08-rework4-test89
EXP=${EXP:-$N/inputs/export-2024}

case $stage in
request)
  mkdir -p $N/inputs
  # Silver: every kept positive of the F5b test split; the raw strings are
  # those of the HPC sample. No label is read.
  uv run --frozen python tools/evaluation/ReleaseRequest.py \
    --entries $DATA/$F/chain-test/entry-years.jsonl \
    --sample $DATA/$R/sample/unarxive_sample.jsonl.gz \
    --out $N/inputs/silver-test.request.jsonl.gz > $N/inputs/silver-test.request.txt
  # dev207 and test89: the entries of the final runs; data/<set>/in holds the
  # masked text, so the hashed unmasked strings come from gold/source.
  uv run --frozen python tools/evaluation/ReleaseRequest.py \
    --entries $(echo $DEV/pipeline/gemma/prep/*/dev207/entries.jsonl) \
    --sample $(echo data/dev207/in/*/dev207.jsonl) \
    --raw-source data/dev207/gold/source/gold_dev_seed42.jsonl \
    --out $N/inputs/dev207.request.jsonl.gz > $N/inputs/dev207.request.txt
  uv run --frozen python tools/evaluation/ReleaseRequest.py \
    --entries $(echo $T89/pipeline/gemma/prep/*/test89/entries.jsonl) \
    --sample $(echo data/test89/in/*/test89.jsonl) \
    --raw-source data/test89/gold/source/gold_test_seed42.jsonl \
    --out $N/inputs/test89.request.jsonl.gz > $N/inputs/test89.request.txt
  ;;
score)
  SET=${2:?set: silver-test, dev207 or test89}
  INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
  IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
  E=$N/evaluation/$SET
  REQUEST=$N/inputs/$SET.request.jsonl.gz
  mkdir -p $E
  EXTRA=
  case $SET in
  silver-test)
    G=$DATA/$F/chain-test/gold
    D=$DATA/$C/chain-test
    HASH=$DATA/$R/inputs/corpus_hash.txt
    CORPUS=data/dev207/corpus/works.jsonl
    POS_DEC=$(echo $D/scored/*/decisions.jsonl)
    POS_RET=$(echo $D/scored/*/retrievals.jsonl)
    SOURCE_ARGS="--gold-source $G/gold_source.jsonl"
    EXTRA="--strata $G/../strata.jsonl --entry-years $G/../entry-years.jsonl"
    ;;
  dev207)
    G=data/dev207/gold
    P=$DEV/pipeline/gemma
    HASH=$P/corpus_hash.txt
    CORPUS=data/dev207/corpus/works.jsonl
    POS_DEC=$(echo $P/$CT/*/dev207/decisions.jsonl)
    POS_RET=$(echo $P/$CT/*/dev207/retrievals.jsonl)
    SOURCE_ARGS="--gold-source $G/source/gold_dev_seed42.jsonl \
      --verdicts $G/source/version_classes_final.jsonl"
    ;;
  test89)
    G=data/test89/gold
    P=$T89/pipeline/gemma
    HASH=$P/corpus_hash.txt
    CORPUS=$E/empty-corpus.jsonl
    : > $CORPUS
    POS_DEC=$(echo $P/$CT/*/test89/decisions.jsonl)
    POS_RET=$(echo $P/$CT/*/test89/retrievals.jsonl)
    SOURCE_ARGS="--gold-source $G/source/gold_test_seed42.jsonl \
      --verdicts runs/2026-10-18-test89-final/inputs/author-verdicts-2026-10-17/version_classes_adjudicated.jsonl"
    ;;
  *) echo "unknown set $SET" >&2; exit 2 ;;
  esac
  # 1. The released links of the joined entries as decisions, once per link
  #    layer of the export (mapped to the current index); join losses are
  #    counted in join-report-<layer>.json.
  for L in $LAYERS; do
    uv run --frozen python tools/evaluation/MakeReleasedDecisions.py \
      --request $REQUEST --export $EXP/$SET.jsonl.gz --layer $L --index-dir $IDX \
      --corpus-hash-file $HASH --mapping-out $E/released-mapping-$L.tsv \
      --out $E/released-decisions-$L.jsonl --join-out $E/join-$L.jsonl \
      --report-out $E/join-report-$L.json > $E/released-$L.txt
  done
  # 2. Extended corpus and identity buckets over the chain decisions and the
  #    released decisions of all layers, as the dev207 comparison did.
  uv run --frozen python tools/openalex/ExtendCorpus.py \
    --corpus $CORPUS --index-dir $IDX --corpus-hash-file $HASH --from-index \
    --decisions $POS_DEC $(for L in $LAYERS; do echo $E/released-decisions-$L.jsonl; done) \
    --retrievals $POS_RET \
    --labels $G/labels.jsonl --classes $G/version_classes.jsonl \
    --out $E/works-extended.jsonl
  gzip -nf $E/works-extended.jsonl
  uv run --frozen python tools/openalex-subset/BuildIdentityBuckets.py \
    --corpus $E/works-extended.jsonl.gz --labels $G/labels.jsonl \
    --classes $G/version_classes.jsonl $SOURCE_ARGS \
    --out $E/buckets.jsonl --out-version-groups $E/version-groups.jsonl \
    > $E/buckets.txt
  # 3. Both systems on the joined entries, per layer: correct, wrong,
  #    unlinked, paired, by identifier kind, era bin and parse where known,
  #    with join coverage.
  for L in $LAYERS; do
    uv run --frozen python tools/evaluation/ScoreReleased.py \
      --request $REQUEST --join $E/join-$L.jsonl \
      --released $E/released-decisions-$L.jsonl --decisions $POS_DEC \
      --labels $G/labels.jsonl --classes $G/version_classes.jsonl \
      --buckets $E/buckets.jsonl --version-groups $E/version-groups.jsonl \
      --alias-map $ALIAS $EXTRA --label "$SET, release 2024, layer $L" \
      --out $E/scores-$L.json > $E/scores-$L.txt
  done
  # 4. Silver only: falcon against masked citematch on the entries falcon
  #    linked, by citing-paper year, identifier in the text and sample role.
  if [ $SET = silver-test ]; then
    uv run --frozen python tools/evaluation/FalconFocus.py \
      --released $E/released-decisions-unarxive2024_falcon.jsonl \
      --decisions $POS_DEC --labels $G/labels.jsonl \
      --classes $G/version_classes.jsonl --buckets $E/buckets.jsonl \
      --version-groups $E/version-groups.jsonl --alias-map $ALIAS \
      --strata $G/../strata.jsonl --entry-years $G/../entry-years.jsonl \
      --meta $DATA/$F/silver/silver_meta.jsonl \
      --out $E/falcon-focus.json > $E/falcon-focus.txt
  fi
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
