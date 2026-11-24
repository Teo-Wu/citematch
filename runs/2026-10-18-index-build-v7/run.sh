#!/bin/sh
# Code commit: 7e828e2 (schema v7).
# Rebuilds the full OpenAlex index on the refetched works-v6 corpus (schema v7).
# Run from the citematch repository root with an empty work directory:
#   sh runs/2026-10-18-index-build-v7/run.sh <workdir>
# The index goes to the index cache named in config.yaml (index_cache_dir).
set -e
HERE=runs/2026-10-18-index-build-v7
WORK=${1:?usage: run.sh <workdir>}
mkdir -p "$WORK"
cp "$HERE/config.yaml" "$WORK/config.yaml"
.venv/bin/snakemake -c 15 results/index -d "$WORK" --configfile "$WORK/config.yaml"
