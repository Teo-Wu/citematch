# Figures of the released-links comparison

## `matching-released.pdf`

Headline matching comparison on both gold sets, `test89` ($n=89$) on top and
`dev207` ($n=207$) below, as 100 %-stacked percentages: correct (version-aware),
wrong link, unlinked. Read directly from
`evaluation/{test89,dev207}/scores-unarxive2022.json`.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotThesis.py matching \
  --released runs/2026-11-18-silver-released \
  --width 5.4 --font 9 --number-font 8 \
  --out runs/2026-11-18-silver-released/figures/matching-released.pdf
```

sha256:
- `matching-released.pdf`:
  `80d85fe0e06f7cae59ea0e8fa8d927b168bfe9bf0f3665808728712b09d8f55d`
