#!/bin/sh
# Silver test results split by sample role (M, pool-only, all): an offline
# recount of the stored decisions with the per-entry scoring of
# tools/plots/JudgingModes.py. No run, no model call, no network. The `all`
# group is asserted to equal the committed judging-modes.json of the two
# records. G is the directory of the regenerated F5b gold files (labels.jsonl,
# version_classes.jsonl); run from the repository root:
#
#   G=runs/2026-11-08-f5b-silver/chain-test/gold sh runs/2026-11-18-silver-m-only/run.sh
set -e
G=${G:?set G to the F5b chain-test gold directory}
F=runs/2026-11-08-f5b-silver
X=runs/2026-11-08-silver-extractors-full
GEMMA=runs/2026-11-08-f5c-silver/chain-test/pipeline
PYTHONPATH=module .venv/bin/python tools/plots/JudgingModes.py roles \
  --out runs/2026-11-18-silver-m-only \
  --meta $F/silver/silver_meta.jsonl \
  --weights runs/2026-11-04-silver-hpc/weights.tsv \
  --labels $G/labels.jsonl --classes $G/version_classes.jsonl \
  --entry-classes $F/silver/strata.jsonl \
  --steps-record runs/2026-11-08-silver-ablations-final \
  --extractors-record $X --production $GEMMA \
  --bar "gemma=$GEMMA" --bar "llama=$X/llama/pipeline" \
  --bar "grobid=$X/grobid/pipeline"
