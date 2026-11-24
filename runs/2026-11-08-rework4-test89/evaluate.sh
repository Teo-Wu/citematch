#!/bin/sh
# Final pipeline evaluation. Scores the four runs of run.sh as
# runs/2026-11-08-strict-same-version/evaluate.sh scores test89 (buckets of the
# same version plus version groups), with the extended corpus rebuilt over the
# decisions and candidates of this record. INDEX_CACHE must be set by the
# caller; the index is only read. Cache-only: no network and no LLM call. Run
# from the repository root after run.sh. Output: evaluation/ and
# step-analysis/ of this record.
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
N=runs/2026-11-08-rework4-test89
OLD=runs/2026-10-18-test89-final
E=$N/evaluation
D=data/test89
IDX=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
HASH=$N/pipeline/gemma/corpus_hash.txt
ALIAS=runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv
VERDICTS=$OLD/inputs/author-verdicts-2026-10-17/version_classes_adjudicated.jsonl
KEY=$OLD/evaluation/no-pending-pairs.jsonl
CT=chain_exact_title+title_bm25+biblio
ENTRIES=$(echo $N/pipeline/gemma/prep/*/test89/entries.jsonl)
mkdir -p $E
files() { echo $N/pipeline/$1/$2/*/test89/$3; }
RUNS="gemma/$CT gemma/exact_title grobid/$CT llama/$CT"
name() { case "$1" in
  gemma/$CT) echo H1-gemma-chain ;; gemma/exact_title) echo H2-gemma-exact_title ;;
  grobid/$CT) echo H3-grobid-chain ;;
  llama/$CT) echo H4-llama-chain ;; esac; }

# 1. Extended corpus over every run (empty gold corpus), buckets, version groups.
DEC=$(for r in $RUNS; do files ${r%%/*} ${r#*/} decisions.jsonl; done)
RET=$(for r in $RUNS; do files ${r%%/*} ${r#*/} retrievals.jsonl; done)
EMPTY=$(mktemp --suffix=.jsonl)
uv run python tools/openalex/ExtendCorpus.py --corpus $EMPTY \
  --index-dir $IDX --corpus-hash-file $HASH --from-index \
  --decisions $DEC --retrievals $RET --labels $D/gold/labels.jsonl \
  --classes $D/gold/version_classes.jsonl --out $E/works-extended.jsonl
gzip -nf $E/works-extended.jsonl
uv run python tools/openalex-subset/BuildIdentityBuckets.py \
  --corpus $E/works-extended.jsonl.gz --labels $D/gold/labels.jsonl \
  --classes $D/gold/version_classes.jsonl \
  --gold-source $D/gold/source/gold_test_seed42.jsonl \
  --verdicts $VERDICTS --out $E/buckets.jsonl \
  --out-version-groups $E/version-groups.jsonl > $E/buckets.txt

# 2. Accuracy and recall per run.
SCORE="--labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
  --buckets $E/buckets.jsonl --version-groups $E/version-groups.jsonl \
  --alias-map $ALIAS"
for r in $RUNS; do
  n=$(name $r)
  uv run python tools/evaluation/Evaluate.py --entries $ENTRIES \
    --decisions $(files ${r%%/*} ${r#*/} decisions.jsonl) $SCORE --out $E/metrics-$n.json
  uv run python tools/evaluation/EvaluateRecall.py --entries $ENTRIES \
    --retrievals $(files ${r%%/*} ${r#*/} retrievals.jsonl) \
    --decisions $(files ${r%%/*} ${r#*/} decisions.jsonl) $SCORE --out $E/recall-$n.json
done

# 3. The table (SummarizeTest89.py of the strict record, reading this record).
uv run python runs/2026-11-08-strict-same-version/SummarizeTest89.py $N $KEY \
  $E/buckets.jsonl $E/version-groups.jsonl > $E/results.txt

# 4. H1 against H2: exact McNemar and the discordant counts, no bootstrap.
res() { echo $(files "$1" "$2" decisions.jsonl) | tr ' ' ,; }
uv run python tools/evaluation/PairedStats.py --entries $ENTRIES $SCORE \
  --run H1=$(res gemma $CT) --run H2=$(res gemma exact_title) \
  --compare H1 H2 --out $E/paired.json > $E/paired.txt

# 5. Step analysis of H1.
uv run python tools/evaluation/StepAnalysis.py \
  --pipeline $N/pipeline/gemma --chain "$CT" \
  --steps exact_title title_bm25 biblio --split test89 \
  --labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
  --buckets $E/buckets.jsonl --version-groups $E/version-groups.jsonl \
  --alias-map $ALIAS --out $N/step-analysis
