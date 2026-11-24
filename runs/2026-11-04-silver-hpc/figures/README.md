# Figures of the HPC record

`accuracy-test.pdf`: accuracy per citation type on the silver test set of the
HPC sample (strict, duplicate-aware and lenient, paper-cluster bootstrap
intervals, standardised overall last, two dashed dev207 chain lines for
orientation only). The negative class N2 has no accuracy and is not drawn; its
false-link rate is in `chain-test/evaluation/strata-chain.txt`. Drawn by
`tools/plots/PlotSilver.py accuracy` from the committed
`chain-test/evaluation/strata-chain.json`; nothing is recomputed.

The tool expects the layout of the POC record (`<record>/chain/evaluation/`,
dev207 record next to it), so the command builds a temporary record with
links. Run from the repository root after `uv sync --group plots`:

```
T=$(mktemp -d); mkdir $T/rec
ln -s $PWD/runs/2026-11-04-silver-hpc/chain-test $T/rec/chain
ln -s $PWD/runs/2026-10-18-dev207-final $T/2026-10-18-dev207-final
.venv/bin/python tools/plots/PlotSilver.py accuracy --record $T/rec \
  --out runs/2026-11-04-silver-hpc/figures/accuracy-test.pdf
```

The other silver figures (robustness, synthetic, ablation steps and
extractors) need records that the HPC run does not hold.

## Figures added 2026-11-05

All are drawn by `tools/plots/PlotSilver.py` from committed record files
only; nothing is recomputed except the Wilson interval of the flags of the
judged stratum, which the strata file leaves out below 20 entries and which is
computed from the recorded value and entry count. Run from the repository root.

- `accuracy-dev.pdf`: as `accuracy-test.pdf` for the silver dev split, from
  `chain-dev/evaluation/strata-chain.json`, without dev207 reference lines.
  ```
  T=$(mktemp -d); mkdir $T/rec
  ln -s $PWD/runs/2026-11-04-silver-hpc/chain-dev $T/rec/chain
  .venv/bin/python tools/plots/PlotSilver.py accuracy --record $T/rec \
    --set-name "silver dev set" --out runs/2026-11-04-silver-hpc/figures/accuracy-dev.pdf
  ```
- `accuracy-era-test.pdf`, `accuracy-era-dev.pdf`: version-aware accuracy per
  class for entries of papers up to 2022 and from 2023, Wilson 95 % intervals,
  from `evaluation/strata-<split>-le2022.json` and `-ge2023.json`. Classes
  under 20 entries in either era are left out.
  ```
  .venv/bin/python tools/plots/PlotSilver.py era --split test \
    --record runs/2026-11-04-silver-hpc \
    --out runs/2026-11-04-silver-hpc/figures/accuracy-era-test.pdf
  ```
- `judged.pdf`: version-aware accuracy per flag and the false-link rate on the
  84 judge-verified negatives, Wilson 95 %, from
  `chain-hand/evaluation/strata-chain.json`. Quota sample, not the real mix.
  The false-link rate is also split into references with a title (29/41) and
  author or venue only (6/37), from `evaluation/judged-falselink-split.json`
  (made by `evaluation/JudgedFalseLinkSplit.py` with `classify_form` from the
  committed chain-hand inputs and decisions; it reproduces 37/84; the six
  title-less journal entries, 2 linked, are in the file but not drawn).
  The silver N2 link rate is not drawn.
  ```
  .venv/bin/python tools/plots/PlotSilver.py judged \
    --record runs/2026-11-04-silver-hpc \
    --out runs/2026-11-04-silver-hpc/figures/judged.pdf
  ```

`judged.pdf` is the committed figure as drawn before 2026-11-16. Redrawn, it
differs slightly in the interval whiskers, because `PlotSilver.py` now uses
`scoring.wilson` with its exact z (1.959963984540054) instead of 1.959964.
