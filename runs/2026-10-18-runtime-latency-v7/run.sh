#!/bin/sh
# Code commit: bc1baab.
# Per-reference latency of the three retrieval steps on the v7 index, dev207,
# Gemma extractions copied from the dev207 rerun (inputs/) (stored, not timed; no
# request, no API key). One worker per run, as the grid of the earlier record
# (the earlier record, removed). Run from the repository root.
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
R=runs/2026-10-18-runtime-latency-v7
P=runs/2026-10-18-runtime-latency-v7/inputs/gemma
INDEX=${INDEX:-<openalex-root>/index-cache/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538}
TAG=${TAG:-idle}  # suffix of the output files: idle (second run) or under-load (first run)
uptime > $R/load-before-$TAG.txt
mkdir -p $R/out-$TAG
for rt in exact_title title_bm25 biblio; do
  .venv/bin/python tools/evaluation/RuntimeLatency.py measure \
    --config runs/2026-10-18-runtime-latency-v7/inputs/config/gemma-$rt.yaml \
    --prep-root $P/prep --index-dir $INDEX --corpus-hash-file $P/corpus_hash.txt \
    --out-dir $R/out-$TAG --dataset dev207 \
    --extractor "label=gemma,kind=citations,path=$P/extract,model=gemma" \
    --retriever $rt --workers 1 > $R/out-$TAG/$rt.log 2>&1
done
uptime > $R/load-after-$TAG.txt
.venv/bin/python tools/evaluation/RuntimeLatency.py summarize --runs $R/out-$TAG/*.jsonl \
  --out $R/summary-$TAG.json
