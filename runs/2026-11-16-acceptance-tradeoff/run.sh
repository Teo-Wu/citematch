#!/bin/sh
# Offline trade-off of acceptance rules on the links of the BM25 title step.
# Reads stored chain outputs only (no model call, no index, no network) and
# changes no pipeline result. Never reads test89 or the silver test split.
#
# F5B_GOLD is the F5b chain-dev gold directory (git-ignored there), set by the
# caller; it is only read. Run from the repository root:
#
#   F5B_GOLD=<f5b chain-dev gold directory> sh runs/2026-11-16-acceptance-tradeoff/run.sh
#   sh runs/2026-11-16-acceptance-tradeoff/run.sh figure
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
N=runs/2026-11-16-acceptance-tradeoff
CT=chain_exact_title+title_bm25+biblio
T=tools/evaluation/AcceptanceTradeoff.py
O=$N/tables
if [ "$1" = figure ]; then
  uv run --frozen --group plots python tools/plots/PlotAcceptance.py \
    --tables $O --out $N/figures --palette crest
  exit 0
fi
: "${F5B_GOLD:?set F5B_GOLD to the F5b chain-dev gold directory}"
# Silver dev: Gemma chain of F5c; the kept positives of F5b only.
uv run --frozen python $T --name silver-dev \
  --pipeline runs/2026-11-08-f5c-silver/chain-dev/pipeline \
  --labels $F5B_GOLD/labels.jsonl --classes $F5B_GOLD/version_classes.jsonl \
  --buckets runs/2026-11-08-f5c-silver/chain-dev/evaluation/buckets.jsonl \
  --version-groups runs/2026-11-08-f5c-silver/chain-dev/evaluation/version-groups.jsonl \
  --out $O
# dev207: the rework-4 record, scored as its evaluate.sh does.
D=data/dev207
R=runs/2026-11-08-rework4-dev207
for x in gemma llama; do
  uv run --frozen python $T --name dev207-$x --pipeline $R/pipeline/$x \
    --labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
    --buckets $R/evaluation/buckets.jsonl \
    --version-groups $R/evaluation/version-groups.jsonl \
    --alias-map runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv --out $O
done
# Synthetic set (entries synth-*, the twins are left out), scored as the
# synthetic run scores it. Gemma has the metadata step alone as fall-through.
S=runs/2026-11-15-synthetic-run
G=runs/2026-11-08-synthetic/generated/gold
for x in gemma llama grobid; do
  FB=""
  [ $x = gemma ] && FB="--fallback-pipeline $S/gemma/pipeline"
  uv run --frozen python $T --name synthetic-$x --pipeline $S/$x/pipeline \
    --labels $G/labels.jsonl --classes $S/real-dev-gold/version_classes.jsonl \
    --buckets $S/evaluation/buckets.jsonl \
    --version-groups $S/evaluation/version-groups.jsonl \
    --entry-prefix synth- $FB --out $O
done
