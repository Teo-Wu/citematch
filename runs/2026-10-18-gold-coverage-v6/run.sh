#!/bin/bash
# Code commit: 568c296. NETWORK RUN: asks the public OpenAlex API (no key used).
set -euo pipefail
# Gold coverage of the refetched index (2026-10-18). Needs the index and its
# corpus hash. The index stamp holds the hash as JSON, so the hash file is
# written from it first. Calls the public OpenAlex API for every missing id.
IDX=<openalex-root>/index-cache/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
HASHFILE=$(mktemp)
python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['corpus_hash'])" \
    "$IDX/corpus_hash.txt" > "$HASHFILE"
uv run tools/evaluation/CheckGoldCoverage.py \
    --set dev207=data/dev207/gold/labels.jsonl,data/dev207/gold/version_classes.jsonl \
    --set test89=data/test89/gold/labels.jsonl,data/test89/gold/version_classes.jsonl \
    --index-dir "$IDX" --corpus-hash-file "$HASHFILE" \
    --out-dir runs/2026-10-18-gold-coverage-v6
