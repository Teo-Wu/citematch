#!/bin/sh
# Recomputes the table of README.md and draws the audit figure from the four
# audit files of this record. The files themselves are copied unchanged from
# the audit of 2026-09; nothing is rerun. Run from the repository root.
set -e
OUT=${OUT:-<workdir>/audit.pdf}
.venv/bin/python tools/plots/PlotThesis.py audit \
  --record runs/2026-09-24-preliminary-error-audit --out "$OUT"
