#!/usr/bin/env bash
# Thin wrapper: run ExportUnarxiveSample.py with all CPUs of the machine.
# Usage: export_unarxive_sample.sh FLAT_DIR PAPERS_TSV CORPUS_ROOT OUT_DIR [options]
# FLAT_DIR directly contains the arXiv_src_*.jsonl files, PAPERS_TSV is the
# release manifest papers.tsv, CORPUS_ROOT is the release corpus directory with
# the files <YYYY>/<YYMM>.jsonl. Extra options (such as --accept-gaps) follow.
# On a cluster, submit export_unarxive_sample.sbatch instead of running this
# on a login node.
set -euo pipefail
if [ "$#" -lt 4 ]; then
    sed -n '2,8p' "$0" >&2
    exit 2
fi
here="$(cd "$(dirname "$0")" && pwd)"
flat="$1"
frame="$2"
corpus="$3"
out="$4"
shift 4
workers="${SLURM_CPUS_PER_TASK:-$(nproc)}"
if [ "$workers" -lt 1 ]; then
    workers=1
fi
exec python3 "$here/ExportUnarxiveSample.py" "$flat" --papers-tsv "$frame" \
    --corpus-root "$corpus" --out-dir "$out" --workers "$workers" "$@"
