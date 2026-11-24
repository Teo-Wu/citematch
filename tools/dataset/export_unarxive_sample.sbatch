#!/usr/bin/env bash
#SBATCH --job-name=unarxive-export
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=unarxive-export-%j.log
# No partition is named here. Set it with the environment variable
# SBATCH_PARTITION, which sbatch reads, or with sbatch --partition=<name>;
# without either the cluster's default partition is used. Submit from the
# directory that holds this file and the other bundle files:
#   FLAT_DIR=<dataset>/dataset PAPERS_TSV=<release>/papers.tsv \
#   CORPUS_ROOT=<release>/corpus OUT_DIR="$PWD/export" \
#   EXPORT_ARGS="--remote <user>@<login-node>" sbatch export_unarxive_sample.sbatch
# CORPUS_ROOT holds <YYYY>/<YYMM>.jsonl. The export stops with exit code 3 if
# months of the frame have no readable record; add --accept-gaps to
# EXPORT_ARGS only if those gaps are known and wanted.
# The output does not depend on --cpus-per-task or --time.
set -euo pipefail
: "${FLAT_DIR:?set FLAT_DIR to the directory with the arXiv_src_*.jsonl files}"
: "${PAPERS_TSV:?set PAPERS_TSV to the release manifest papers.tsv}"
: "${CORPUS_ROOT:?set CORPUS_ROOT to the directory of the release corpus}"
OUT_DIR="${OUT_DIR:-$PWD/export}"
here="${SLURM_SUBMIT_DIR:-$PWD}"
python3 --version
exec "$here/export_unarxive_sample.sh" "$FLAT_DIR" "$PAPERS_TSV" "$CORPUS_ROOT" \
    "$OUT_DIR" ${EXPORT_ARGS:-}
