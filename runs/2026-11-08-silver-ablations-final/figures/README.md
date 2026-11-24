# Figures of the step ablation on the silver test split

Install the plot dependencies with `uv sync --group plots`, then run the
commands from the repository root.

## `ablation-steps.pdf`

Each step alone against the full chain, era-standardised version-aware and
strict accuracy with bootstrap intervals.

```
.venv/bin/python tools/plots/PlotSilver.py steps \
  --record runs/2026-11-08-silver-ablations-final \
  --out runs/2026-11-08-silver-ablations-final/figures/ablation-steps.pdf
```

## `ablation-steps-plain.pdf` (superseded by `steps-silver.pdf`)

Superseded 2026-11-18: it shows the share of correct links only and mixes
strict with version-aware. Use `steps-silver.pdf`. The file stays as it was
and `PlotSilver.py steps` no longer has the `--plain` mode that drew it
(commit before 2026-11-18). It showed the same rows in plain percentages without intervals: the correct links over
all 28,432 references of the silver test split, version-aware and strict
(full chain 19,462 of 28,432 = 68.5 % version-aware; exact-title step alone
13,886, BM25 title step alone 15,194, metadata step alone 8,853; the counts
are those of `evaluation/paired.txt`, checked by
`tests/test_tools_plot_silver.py`). The legend sits below the x-axis label
(redrawn 2026-11-16, it overlapped the label before).


## `steps-silver.pdf`

Each step alone and the full chain, all on the same 28,432 references of the
silver test split, as stacked counts (version-aware): correct, wrong link,
unlinked, and error only if non-zero (none here). Same colours and hatches as
`outcomes.pdf`; drawn 5.4 in wide and, since 2026-11-18, 2.2 in high (text width 5.9 in), font 9 pt. Full chain 19,462 / 1,770 / 7,200; exact-title step alone
13,886 / 1,040 / 13,506; BM25 title step alone 15,194 / 1,762 / 11,476;
metadata step alone 8,853 / 201 / 19,378. The counts are scored per entry, not
read back from rates: the F5c entries and each variant's decisions are scored
with the version-aware judge (gold labels, version classes, bucket sidecar and
version groups of this record, no alias map). `tests/test_tools_plot_silver.py`
checks the correct count against `evaluation/paired.txt` and correct plus
wrong against the linked entries of `evaluation/strata-*.json`. It needs the
regenerated F5b gold files (`sh runs/2026-11-08-f5b-silver/run.sh silver`) and
takes about 30 s.

```
A=runs/2026-11-08-silver-ablations-final
G=runs/2026-11-08-f5b-silver/chain-test/gold
PYTHONPATH=module .venv/bin/python tools/plots/PlotSilver.py steps-outcomes \
  --record $A --production runs/2026-11-08-f5c-silver/chain-test/pipeline \
  --labels $G/labels.jsonl --classes $G/version_classes.jsonl \
  --entry-classes runs/2026-11-08-f5b-silver/silver/strata.jsonl \
  --buckets $A/evaluation/buckets.jsonl \
  --version-groups $A/evaluation/version-groups.jsonl \
  --out $A/figures/steps-silver.pdf
```

## Strict counts

The figures show the version-aware judgement only. The strict counts of the
same variants (in total and per citation type) are in
`evaluation/judging-modes.{json,txt}`, written by `tools/plots/JudgingModes.py`
with the same per-entry scoring: full chain 19,349 strict of 28,432 (68.05 %)
against 19,462 version-aware (68.45 %).

```
G=runs/2026-11-08-f5b-silver/chain-test/gold
PYTHONPATH=module .venv/bin/python tools/plots/JudgingModes.py steps \
  --record runs/2026-11-08-silver-ablations-final \
  --production runs/2026-11-08-f5c-silver/chain-test/pipeline \
  --labels $G/labels.jsonl --classes $G/version_classes.jsonl \
  --entry-classes runs/2026-11-08-f5b-silver/silver/strata.jsonl
```

Redrawn 2026-11-18 (label placement): a count or share is written inside its
segment only if its label takes at most 60 % of the segment; otherwise it is
written next to the bar with a short arrow that points at the segment
(`citematch.evaluation.plotting.label_segments`; one-bar-per-type figure:
right of the bar for the last segment, else inside the segment to its left).
Bar rows are 0.46 in high with room above the first bar; the latency figure
is 0.32 in per row plus 0.75 in. Values unchanged.

## Checksums (SHA-256)

- `ablation-steps.pdf`:
  `5053fbd88aecca017dbb77c0b398ffed1473d22d687c05d91d615379f7649fbb`
- `ablation-steps-plain.pdf` (superseded):
  `34ff066ca4d0d2541378d8da7c600a77735809ede11accabee91eac88a562488`
- `steps-silver.pdf`:
  `e6cba4b9cb3e7453f46467552292f200bbbeb7f81da7cd7689bb86cac7f562c8`
