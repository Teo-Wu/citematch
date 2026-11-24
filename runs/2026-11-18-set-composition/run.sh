#!/bin/sh
# Make-up of the evaluation sets, from stored files only (no model call, no
# index, no network). F5B is the directory of the F5b silver record in the
# main checkout (its silver files are git-ignored); it is only read.
# Run from the repository root:
#
#   F5B=<f5b silver record directory> sh runs/2026-11-18-set-composition/run.sh
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
: "${F5B:?set F5B to the runs/2026-11-08-f5b-silver directory}"
N=runs/2026-11-18-set-composition
T=tools/dataset/DescribeSetComposition.py
S=runs/2026-11-08-synthetic
uv run --frozen python $T silver --silver "$F5B/silver" \
  --split-manifest "$F5B/split/manifest.json" --out $N/tables
uv run --frozen python $T synthetic --synthetic $S --silver "$F5B/silver" \
  --real-dev-gold runs/2026-11-15-synthetic-run/real-dev-gold --out $N/tables
for pair in dev207:dev:rework4-dev207 test89:test:rework4-test89; do
  set=${pair%%:*}; rest=${pair#*:}; split=${rest%%:*}; rec=${rest#*:}
  R=runs/2026-11-08-$rec/pipeline
  extra=""
  if [ "$set" = dev207 ]; then extra="--no-title data/dev207/no-title.jsonl"; fi
  uv run --frozen python $T real --name "$set" \
    --gold-source data/$set/gold/source/gold_${split}_seed42.jsonl \
    --extractions gemma=$R/gemma/extract llama=$R/llama/extract \
    grobid=$R/grobid/extract $extra --out $N/tables
done
