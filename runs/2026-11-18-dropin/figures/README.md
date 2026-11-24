# Figures of the drop-in record

## `realuse-dev207.pdf`

The headline figure: citematch in real use (identifiers kept) beside the links
released by unarXive 2024 and 2022, as stacked counts of the 207 references of
dev207: correct (version-aware), wrong link, unlinked. Same style as
`steps-dev207.pdf` of `runs/2026-10-18-dev207-final/figures`. Every count is
read from `evaluation/dev207/metrics.json` of this record and from
`scores-combined.json` and `scores-unarxive2022.json` of
`runs/2026-11-18-silver-released/evaluation/dev207` (200 / 3 / 4,
164 / 4 / 39, 106 / 4 / 97; test: `tests/test_tools_plot_thesis.py`).
5.4 in wide before the crop, about 1.9 in high, font 9 pt, numbers 8 pt.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotThesis.py realuse \
  --dropin runs/2026-11-18-dropin \
  --released runs/2026-11-18-silver-released \
  --width 5.4 --font 9 --number-font 8 \
  --out runs/2026-11-18-dropin/figures/realuse-dev207.pdf
```

sha256 of the PDF: `14832f253c1fd2be15065a28e9fc187f36bc54e1cd8f808152059fecdab5f630`
