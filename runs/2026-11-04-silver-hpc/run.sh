#!/usr/bin/env bash
# Record of stage H2 (silver set and judged stratum from the HPC sample).
# Run from the repository root root. Cache only: SCADS_API_KEY must be unset; no step
# here calls a model.
set -euo pipefail
unset SCADS_API_KEY
R=runs/2026-11-04-silver-hpc
IDX=${INDEX_CACHE:?set INDEX_CACHE to the OpenAlex index cache directory}/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
H=$(tr -d '[:space:]' < $R/inputs/corpus_hash.txt)

# 1. Frozen split (seed 42) into split/<split>/<year>/hpc.jsonl (regenerable,
#    not committed; hashes in split/manifest.json).
uv run --frozen python $R/SplitSample.py $R/sample/unarxive_sample.jsonl.gz \
    $R/split --seed 42

# 2. Labels: resolve_ids per split, Snakemake --until resolve_ids, fresh mktemp
#    workdir; inputs/config.<split>.yaml as in the POC with in_dir, out_dir and
#    cache_dir changed. Results copied to resolve_ids/<split>/ (SHA256SUMS).
for s in dev test; do
    W=$(mktemp -d)
    (cd "$W" && "$OLDPWD/.venv/bin/snakemake" -c 15 \
        --snakefile "$OLDPWD/Snakefile" \
        --configfile "$OLDPWD/$R/inputs/config.$s.yaml" --until resolve_ids)
done

# 3. Classification shares: role M only, design weights, 1998 excluded.
uv run --frozen python tools/dataset/ClassifyEntries.py \
    --chunks $R/split/dev/*/hpc.jsonl $R/split/test/*/hpc.jsonl \
    --out-dir $R/classify/M --seed 42 --design-role M --exclude-years 1998
gzip -9 -f $R/classify/M/entries.jsonl

# 4. Silver set: all classes, era in the stratum, no cap, leakage check with
#    the index.
uv run --frozen python tools/dataset/BuildSilverSet.py --sample $R/split \
    --resolved $R/resolve_ids/*/*/*/resolved.jsonl --out $R/silver --seed 42 \
    --per-stratum 1000000 --by-target --by-era --index $IDX --corpus-hash $H

# 5. Judged stratum, phase 1: per-era quotas, dev papers and resolved entries
#    left out.
uv run --frozen python tools/dataset/HandStratum.py select $R/split/dev \
    $R/split/test --out $R/hand --seed 42 --era-quotas \
    --resolved $R/resolve_ids/*/*/*/resolved.jsonl
