#!/bin/sh
# Code commit: 6229cd4.
# Scores the four runs of run.sh with what is adjudicated so far, with the gold
# alias map and buckets built over every candidate and decision of all runs.
# PROVISIONAL: the 10 pairs of adjudication/sheet.csv carry the unanimous
# verdicts of the three blind judges (different_work), not yet the author's. A
# different_work verdict adds no member to a version class, so a link to such a
# work counts as wrong and no pair is pending in the table (empty key file).
# Run from the repository root after run.sh. Output: evaluation/.
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
R=runs/2026-10-18-test89-final
E=$R/evaluation
D=data/test89
IDX=<openalex-root>/index-cache/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
HASH=$R/pipeline/gemma/corpus_hash.txt
ALIAS=runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv
# The existing adjudication including the author's two verdicts of 2026-10-17.
VERDICTS=runs/2026-10-18-test89-final/inputs/author-verdicts-2026-10-17/version_classes_adjudicated.jsonl
# No pair is pending under the provisional judge verdicts: an empty key file.
KEY=$E/no-pending-pairs.jsonl
CT=chain_exact_title+title_bm25+biblio
ENTRIES=$(echo $R/pipeline/gemma/prep/*/test89/entries.jsonl)
mkdir -p $E
: > $KEY

files() { echo $R/pipeline/$1/$2/*/test89/$3; }
# extractor/tag of every scored run, and its name: H1, H2, H3, H4.
RUNS="gemma/$CT gemma/exact_title grobid/$CT llama/$CT"
name() { case "$1" in
  gemma/$CT) echo H1-gemma-chain ;; gemma/exact_title) echo H2-gemma-exact_title ;;
  grobid/$CT) echo H3-grobid-chain ;;
  llama/$CT) echo H4-llama-chain ;; esac; }

# 1. Extended corpus and identity buckets over every run (empty gold corpus).
: > $E/empty-corpus.jsonl
DEC=$(for r in $RUNS; do files ${r%%/*} ${r#*/} decisions.jsonl; done)
RET=$(for r in $RUNS; do files ${r%%/*} ${r#*/} retrievals.jsonl; done)
uv run python tools/openalex/ExtendCorpus.py --corpus $E/empty-corpus.jsonl \
  --index-dir $IDX --corpus-hash-file $HASH --from-index \
  --decisions $DEC --retrievals $RET --labels $D/gold/labels.jsonl \
  --classes $D/gold/version_classes.jsonl --out $E/works-extended.jsonl
rm $E/empty-corpus.jsonl
gzip -nf $E/works-extended.jsonl
uv run python tools/openalex-subset/BuildIdentityBuckets.py \
  --corpus $E/works-extended.jsonl.gz --labels $D/gold/labels.jsonl \
  --classes $D/gold/version_classes.jsonl \
  --gold-source $D/gold/source/gold_test_seed42.jsonl \
  --verdicts $VERDICTS --out $E/buckets.jsonl

# 2. Accuracy and recall per run.
SCORE="--labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
  --buckets $E/buckets.jsonl --alias-map $ALIAS"
for r in $RUNS; do
  n=$(name $r)
  uv run python tools/evaluation/Evaluate.py --entries $ENTRIES \
    --decisions $(files ${r%%/*} ${r#*/} decisions.jsonl) $SCORE --out $E/metrics-$n.json
  uv run python tools/evaluation/EvaluateRecall.py --entries $ENTRIES \
    --retrievals $(files ${r%%/*} ${r#*/} retrievals.jsonl) \
    --decisions $(files ${r%%/*} ${r#*/} decisions.jsonl) $SCORE --out $E/recall-$n.json
done

# 3. Provisional table with the pending column (needs the key file).
uv run python $R/evaluation/Summarize.py $R $KEY > $E/results.txt

# 4. H1 against H2: exact McNemar and the discordant counts, no bootstrap. The
# pending pairs are in H4 only, so they do not touch this comparison.
res() { echo $(files "$1" "$2" decisions.jsonl) | tr ' ' ,; }
uv run python tools/evaluation/PairedStats.py --entries $ENTRIES $SCORE \
  --run H1=$(res gemma $CT) --run H2=$(res gemma exact_title) \
  --compare H1 H2 --out $E/paired.json > $E/paired.txt

# 5. Step analysis of H1.
uv run python tools/evaluation/StepAnalysis.py \
  --pipeline $R/pipeline/gemma --chain "$CT" \
  --steps exact_title title_bm25 biblio --split test89 \
  --labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
  --buckets $E/buckets.jsonl --alias-map $ALIAS --out $R/step-analysis
