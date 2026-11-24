# Figure of the runtime record

Drawn on 2026-11-18 by `tools/plots/PlotThesis.py` from the idle run files in
`out-idle/` of this record. Install the plot dependencies with
`uv sync --group plots`, then run the command from the repository root
(`PYTHONPATH=module`). The figure is drawn at text width (about 5.4 in; the
text is 5.9 in wide), with the step names of the thesis and a base font of 9 pt.

## `latency.pdf`

The per-reference latency (median, 10th to 90th percentile) of the exact-title,
BM25 title and metadata step, over the references each step executed.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotThesis.py latency \
  --record runs/2026-10-18-runtime-latency-v7 \
  --out runs/2026-10-18-runtime-latency-v7/figures/latency.pdf
```

Redrawn 2026-11-18 (label placement): a count or share is written inside its
segment only if its label takes at most 60 % of the segment; otherwise it is
written next to the bar with a short arrow that points at the segment
(`citematch.evaluation.plotting.label_segments`; one-bar-per-type figure:
right of the bar for the last segment, else inside the segment to its left).
Bar rows are 0.46 in high with room above the first bar; the latency figure
is 0.32 in per row plus 0.75 in. Values unchanged.

## Checksums (SHA-256)

- `latency.pdf`:
  `a060fa39c47a83572ee678237dea2b6e612fca6b8d041988fbbb79829f8e05b1`
