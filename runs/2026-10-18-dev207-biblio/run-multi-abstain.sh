#!/bin/sh
# Code commit: 683fff6 (the commit of the multi-location rule).
# Second variant of the record: the same lookup at the commit that makes a
# reference with two or more distinct volume and page locations abstain
# (T149). It reuses the extractions of the first variant (stored LLM answers,
# so no model call), and writes to multi-abstain/. Run from the repository root.
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
R=runs/2026-10-18-dev207-biblio
D=data/dev207
IDX=<openalex-root>/index-cache/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
W=$(mktemp -d)
python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['corpus_hash'])" \
    "$IDX/corpus_hash.txt" > "$W/corpus_hash.txt"
ENTRIES=
for year in 2005 2012 2018 2022; do
  mkdir -p "$W/$year"
  uv run python stages/Prep.py --chunk $D/in/$year/dev207.jsonl --out "$W/$year/entries.jsonl"
  ENTRIES="$ENTRIES,$W/$year/entries.jsonl"
done
res() { echo "$R"/extractions/"$1"/*.jsonl | tr ' ' ,; }
mkdir -p $R/multi-abstain
uv run python tools/evaluation/EvaluateTitleless.py \
  --model llama=$(res llama) --model gemma=$(res gemma) \
  --entries "${ENTRIES#,}" \
  --labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
  --buckets runs/2026-10-18-dev207-biblio/inputs/buckets.jsonl \
  --alias-map runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv \
  --index-dir "$IDX" --corpus-hash-file "$W/corpus_hash.txt" --out-dir $R/multi-abstain
