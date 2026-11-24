# tools/plots

`PlotRun.py` renders the evaluation figures from recorded runs. It is a
by-hand tool, outside the pipeline, and self-contained.

Install the figure dependencies once with `uv sync --group plots`. The default
suite and the scoring run without them; without matplotlib the tool still
writes `summary.json` and exits with code 1.

## Inputs

- `--run NAME=DIR` (repeatable): a pipeline directory with
  `<tag>/<year>/<chunk>/decisions.jsonl` and, for the recall figures,
  `<tag>/<year>/<chunk>/retrievals.jsonl`. NAME is the extractor. Tags
  (retrieval variants) are discovered from the layout.
- `--overlay NAME=DIR` (repeatable): replaces the decisions and retrievals of
  the tags it contains in the run NAME. Use it for a rerun of one variant. It
  may be given several times for one run, and an overlay laid out like a run
  also adds the retrieval variants it holds.
- `--entries`: prep files; default is `prep/*/*/entries.jsonl` of each run.
- `--labels`, `--classes`, `--buckets`: gold labels, version classes and one
  identity-bucket file. Scoring is the rule of `tools/evaluation/Evaluate.py`.
- `--benchmarks NAME=DIR` (optional): a `benchmarks/` directory with
  `retrieve/<tag>/<year>/<chunk>.tsv`; time per tag is the sum and the maximum
  of column `s` over the chunks.
- `--out DIR` (optional; by default the `plots/` directory of the record of the
  first `--run`): every figure as PNG and PDF, plus `summary.json`.

- `--palette {default,crest}` (also in `PlotRuntime.py`): `default` keeps the
  colours of the plotting style; `crest` uses the seaborn crest palette of the
  thesis (`citematch.evaluation.palette`).

## Figures

`recall`, `accuracy`, `ablation` (needs two runs), `quality_time` (needs
`--benchmarks`) and `outcomes`. Figures whose inputs are missing are skipped
and named under `skipped` in `summary.json`.

## PlotRuntime.py

`PlotRuntime.py` renders the runtime figures from the files of
`tools/evaluation/RuntimeLatency.py` and never times anything itself.

- `--runs FILE...`: run files of `RuntimeLatency.py measure` (every cell, that is
  every retriever and extractor, uses its records of the fewest workers it was
  measured at, so a slow cell run at 8 workers is not dropped; N is in the
  panel title and per cell in the summary).
- `--extract-from GRID=LIVE` (repeatable): take the extract layer of grid
  column GRID from the extractor LIVE of the given run files (live runs at
  their own worker count) and join it per entry with each cell's compute
  (`total = compute + extract`). The LIVE columns are not drawn. Entries
  without an ok extract record keep their compute but have no extract and no
  total; the counts are `n_left_out` in the summary.
- `--summary FILE`: the `summarize` output; its `scaling` entry gives the
  scaling figure.
- `--out DIR` (optional; by default the `plots/` directory of the
  `runs/<record>` that holds the first input).

Figures: `latency_grid` (3 x 3, retriever by extractor; compute, extract and
total per reference on one shared log axis; only steps that ran are drawn, the
counts of the rest are in the summary) and `scaling` (`S(N)` with the ideal
line, the Amdahl curves of the measured and of the fitted serial fraction, and
`L(N)`). Each is written as PNG and PDF, and `runtime_summary.json` holds every
plotted number.

```
.venv/bin/python tools/plots/PlotRuntime.py --runs runs/<record>/latency/*.jsonl \
    --summary runs/<record>/latency/summary.json
```

## PlotThesis.py

`PlotThesis.py` draws the data figures of the thesis, one command each, from
committed records: `audit` (`runs/2026-09-24-preliminary-error-audit`),
`latency` (`runs/2026-10-18-runtime-latency-v7`, idle measurement),
`outcomes` (`metrics-*.json` of `runs/2026-10-18-dev207-final`),
`extractors` (the production chain of each extractor in that record) and
`index-build` (`phases.json` of `runs/2026-10-18-index-build-v7`). The
commands are in the section Thesis figures of the repository `README.md`. It
reads no gold labels, except `extractors`, which scores the chains again to
split the correct links by deciding step (`--labels`, `--classes`,
`--alias-map` default to the gold files of the repository).

The same `extractors` figure is drawn for another record with these options
(defaults give the dev207 figure unchanged): `--bar LABEL=DIR` (repeatable)
names the pipeline directory of each bar, `--split` the split directory of the
chunks, `--labelled-only` counts only the entries with a gold label (the kept
positives of the silver set), `--no-alias-map` scores without the alias map,
`--thesis-names` writes the segment names of the thesis, and `--axis-label`,
`--min-label` and `--label-offset` set the axis label, the narrowest segment
labelled inside and the height of the labels above narrow segments.

## PlotSilver.py

`PlotSilver.py` draws the figures of the larger-scale evaluation from the
strata files of `tools/evaluation/EvaluateStrata.py`. `extractor-types` takes
one strata file per extractor (`--strata LABEL=FILE`, repeatable, scored on
the same entries) and draws the version-aware accuracy per citation type with
the paper-cluster bootstrap interval, and the version-aware accuracy
standardised over the era bins below them. `steps --plain` and
`extractor-types --plain` draw plain percentages instead (correct links over
all references of the silver test split, no intervals, no standardisation);
the type figure then uses the thesis class names and ends with the row
"all references".
