# Figures of the dev207 record

Drawn on 2026-11-18 by `tools/plots/PlotThesis.py` from the files of this
record (`evaluation/metrics-*.json`, the pipelines under `pipeline/`) and the
dev207 gold files; nothing is recomputed except the scoring of the production
chains of the three extractors (version-aware, with the gold alias map, as
`Evaluate.py`). Install the plot dependencies with `uv sync --group plots`,
then run the commands from the repository root (`PYTHONPATH=module`). Both
figures are drawn at text width (about 5.5 in; the text is 5.9 in wide), with
the names of the thesis: base font 9 pt, counts inside the bars 8 pt. Compacted
2026-11-18: `outcomes.pdf` is 2.6 in high, `extractors.pdf` 2.0 in.

## `outcomes.pdf` (superseded by `steps-dev207.pdf`)

This figure does two jobs (the steps and the comparison with the released
links); the steps are now in `steps-dev207.pdf`. The file stays as it was drawn.

Correct (version-aware, with the gold alias map), wrong link, unlinked and
error (not drawn, there is none) for the unarXive released links, each retrieval
step alone and the full chain, all on the 207 references. The counts are those
of `evaluation/metrics-*.json` (checked by `tests/test_tools_plot_thesis.py`).

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotThesis.py outcomes \
  --record runs/2026-10-18-dev207-final --width 5.0 --font 9 --number-font 8 \
  --out runs/2026-10-18-dev207-final/figures/outcomes.pdf
```

## `steps-dev207.pdf`

Each step alone and the full chain on the 207 references, as stacked counts:
the four lower bars of `outcomes.pdf` (same counts, colours, hatches), without
the released-links bar. The dev207 twin of `steps-silver.pdf` (same bar order and
labels); 5.4 in wide before the crop, 2.2 in high, font 9 pt.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotThesis.py outcomes \
  --record runs/2026-10-18-dev207-final --without-released \
  --width 5.4 --font 9 --number-font 8 \
  --out runs/2026-10-18-dev207-final/figures/steps-dev207.pdf
```

## `extractors.pdf`

The outcome of the production chain per extractor on the 207 references: the
correct links by the step that decided them (exact-title, BM25 title, metadata),
then wrong link and unlinked.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotThesis.py extractors \
  --record runs/2026-10-18-dev207-final --thesis-names \
  --width 5.0 --font 9 --number-font 8 \
  --out runs/2026-10-18-dev207-final/figures/extractors.pdf
```

Redrawn 2026-11-18 (label placement): a count or share is written inside its
segment only if its label takes at most 60 % of the segment; otherwise it is
written next to the bar with a short arrow that points at the segment
(`citematch.evaluation.plotting.label_segments`; one-bar-per-type figure:
right of the bar for the last segment, else inside the segment to its left).
Bar rows are 0.46 in high with room above the first bar; the latency figure
is 0.32 in per row plus 0.75 in. Values unchanged.

## Checksums (SHA-256)

- `outcomes.pdf`:
  `9b6c6c2d652305d4e149ce9d54bcc1d0b63d50438a4d22e3c17bf7c7940011e7`
- `extractors.pdf`:
  `0a5a3380bf2b442789693bd200b132b3a9ec3546052b1680a6ea5fa152af8339`
- `steps-dev207.pdf`:
  `b8c367a5a78aba218c156ae362444b22b1355cb345a4182231064ac4bff2a46f`
