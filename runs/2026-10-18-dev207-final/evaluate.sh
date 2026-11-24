#!/bin/sh
# Code commit: 6229cd4.
# Scores the pipeline directories of run.sh, with the gold alias map and
# buckets built over every candidate and decision of all runs. Run from the
# repository root after run.sh. Output: evaluation/.
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
R=runs/2026-10-18-dev207-final
E=$R/evaluation
D=data/dev207
IDX=<openalex-root>/index-cache/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
HASH=$R/pipeline/gemma/corpus_hash.txt
ALIAS=runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv
RELEASED=runs/2026-10-18-dev207-final/inputs/released_ids.jsonl
CT=chain_exact_title+title_bm25+biblio
ENTRIES=$(echo $R/pipeline/gemma/prep/*/dev207/entries.jsonl)
mkdir -p $E

# The tag directories of a run, as comma-free lists of chunk files.
files() { echo $R/pipeline/$1/$2/*/dev207/$3; }
# Name and file list of every scored run: extractor/tag.
RUNS="gemma/exact_title gemma/title_bm25 gemma/biblio gemma/$CT llama/$CT grobid/$CT"
name() { echo "$1" | sed 's|/chain_exact_title.*|/chain|;s|/|-|'; }

# 1. The released links as decisions (mapped to the index, and raw).
uv run python $E/MakeReleasedDecisions.py $ENTRIES --released $RELEASED \
  --index-dir $IDX --corpus-hash-file $HASH --mapping-out $E/released-mapping.tsv \
  --out $E/released-mapped-decisions.jsonl > $E/released.txt
uv run python $E/MakeReleasedDecisions.py $ENTRIES --released $RELEASED \
  --out $E/released-raw-decisions.jsonl >> $E/released.txt

# 2. Extended corpus and identity buckets over every run.
DEC=$(for r in $RUNS; do files ${r%%/*} ${r#*/} decisions.jsonl; done)
RET=$(for r in $RUNS; do files ${r%%/*} ${r#*/} retrievals.jsonl; done)
uv run python tools/openalex/ExtendCorpus.py --corpus $D/corpus/works.jsonl \
  --index-dir $IDX --corpus-hash-file $HASH --from-index \
  --decisions $DEC $E/released-mapped-decisions.jsonl $E/released-raw-decisions.jsonl \
  --retrievals $RET --labels $D/gold/labels.jsonl \
  --classes $D/gold/version_classes.jsonl --out $E/works-extended.jsonl
gzip -nf $E/works-extended.jsonl
uv run python tools/openalex-subset/BuildIdentityBuckets.py \
  --corpus $E/works-extended.jsonl.gz --labels $D/gold/labels.jsonl \
  --classes $D/gold/version_classes.jsonl \
  --gold-source $D/gold/source/gold_dev_seed42.jsonl \
  --verdicts $D/gold/source/version_classes_final.jsonl --out $E/buckets.jsonl

# 3. Accuracy and recall per run, and of the released links.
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
for v in mapped raw; do
  uv run python tools/evaluation/Evaluate.py --entries $ENTRIES \
    --decisions $E/released-$v-decisions.jsonl $SCORE --out $E/metrics-released-$v.json
done

# 4. Paired statistics (10000 resamples, seed 42, resampling the citing papers).
res() { echo $(files "$1" "$2" decisions.jsonl) | tr ' ' ,; }
G=gemma
uv run python tools/evaluation/PairedStats.py --entries $ENTRIES $SCORE \
  --seed 42 --resamples 10000 \
  --run gemma_chain=$(res $G $CT) \
  --run gemma_exact=$(res $G exact_title) --run gemma_bm25=$(res $G title_bm25) \
  --run gemma_biblio=$(res $G biblio) \
  --run llama_chain=$(res llama $CT) --run grobid_chain=$(res grobid $CT) \
  --run released_mapped=$E/released-mapped-decisions.jsonl \
  --compare gemma_chain gemma_exact --compare gemma_chain gemma_bm25 \
  --compare gemma_chain gemma_biblio \
  --compare llama_chain gemma_chain --compare llama_chain grobid_chain \
  --compare gemma_chain released_mapped \
  --contrast gemma_chain gemma_exact gemma_exact gemma_exact \
  --contrast gemma_chain gemma_bm25 gemma_bm25 gemma_bm25 \
  --contrast llama_chain gemma_chain gemma_chain gemma_chain \
  --contrast llama_chain grobid_chain grobid_chain grobid_chain \
  --contrast gemma_chain released_mapped released_mapped released_mapped \
  --out $E/paired.json > $E/paired.txt

# 5. Outcome classes of the three chains (data/dev207/outcome-classes.json is
# not rewritten here: its figure and tests follow in a later chunk).
CT=chain_exact_title+title_bm25+biblio
uv run python tools/provenance/BuildOutcomeClasses.py \
  --run llama-3.3-70b=$R/pipeline/llama --run grobid-0.8.2=$R/pipeline/grobid \
  --run gemma-4-26b-a4b=$R/pipeline/gemma --retrieval $CT \
  --labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
  --buckets $E/buckets.jsonl --alias-map $ALIAS \
  --no-title $D/no-title.jsonl --out $E/outcome-classes.json

# 6. The results table; stops if the counts do not add up.
uv run python $E/summarize.py $E $R/pipeline > $E/results.txt

# 7. Step analysis of the Gemma chain.
uv run python tools/evaluation/StepAnalysis.py \
  --pipeline $R/pipeline/gemma --chain "$CT" \
  --steps exact_title title_bm25 biblio --split dev207 \
  --labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
  --buckets $E/buckets.jsonl --alias-map $ALIAS --out $R/step-analysis
