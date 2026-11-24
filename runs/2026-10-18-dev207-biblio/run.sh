#!/bin/sh
# Code commit: 3edcb37 (the tool at later commits holds the multi-location rule).
# Reruns the exact bibliographic lookup (volume and first page) on the dev207
# references without a title, from the LLM caches only, with the gold alias map.
# Run from the citematch repository root. Output: titleless.txt, titleless.json,
# extractions/. The index must be the one of the 2026-10-14 release.
# The Gemma cache is the committed one of the extraction-ablation record.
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
  : > "$W/$year/resolved.jsonl"   # identifier shortcut off: no resolved entries
  ENTRIES="$ENTRIES,$W/$year/entries.jsonl"
  for model in llama gemma; do
    mkdir -p "$R/extractions/$model"
    uv run python stages/Extract.py --config $R/config/$model.yaml \
      --entries "$W/$year/entries.jsonl" --resolved "$W/$year/resolved.jsonl" \
      --out "$R/extractions/$model/$year.jsonl"
  done
done

# A cache miss is an error row of another kind than the malformed cached answer.
if grep -h '"status": "error"' "$R"/extractions/*/*.jsonl | grep -v malformed_extraction; then
  echo "unexpected error rows in the extractions (cache miss?)" >&2
  exit 1
fi

res() { echo "$R"/extractions/"$1"/*.jsonl | tr ' ' ,; }
uv run python tools/evaluation/EvaluateTitleless.py \
  --model llama=$(res llama) --model gemma=$(res gemma) \
  --entries "${ENTRIES#,}" \
  --labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
  --buckets runs/2026-10-18-dev207-biblio/inputs/buckets.jsonl \
  --alias-map runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv \
  --index-dir "$IDX" --corpus-hash-file "$W/corpus_hash.txt" --out-dir $R
