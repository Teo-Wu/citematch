# Figures of the synthetic run

Drawn on 2026-11-16 with `tools/plots/PlotSilver.py` from
`evaluation/synthetic-score.json` of this record; nothing is recomputed. All
figures are counts or 100 %-stacked percentages, without error bars. Gemma is the
default extractor. Install the plot dependencies with `uv sync --group plots`,
then run the commands from the repository root (`PYTHONPATH=module`).
`tests/test_tools_plot_silver.py` checks that every drawn number equals the
score file.

```
N=runs/2026-11-15-synthetic-run
```

## `types-synthetic.pdf`

Added 2026-11-18; replaces `present-types.pdf` and `absent-links.pdf`
(superseded, files unchanged). Gemma only. Per citation type (both closeness
bins together) a group with two 100 %-stacked bars: "present" (correct,
wrong link, unlinked) and "absent" (wrong link, unlinked; every link of an
absent reference is wrong), the type and n (present / absent) are a two-line label left of the
small "present" and "absent" ticks, groups half a bar apart; the last group is
all references (present 1,006, absent 994). Same counts as the two
older figures, from `evaluation/synthetic-score.json`. 5.7 in wide, 3.8 in
high; a share is labelled only if its text fits into the segment.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotSilver.py types-synthetic \
  --record $N --out $N/figures/types-synthetic.pdf
```

## `present-types.pdf` (superseded by `types-synthetic.pdf`)

Redrawn 2026-11-18. Present references (1,006): per citation type (both
closeness bins together, n in the label) and extractor one 100 %-stacked bar of
correct (version-aware), wrong link, unlinked and error (only drawn if
non-zero), and the group "all present references" (Gemma 78.2, Llama 75.3,
GROBID 76.2 % correct). Drawn at text width (5.9 in), 4.5 in high (compacted 2026-11-18), type label above each
group. Shares under 3.5 % are not labelled: wrong link 2.1 % (Gemma) and
2.9 % (GROBID) for journal articles, unlinked 1.3 to 3.3 % for arXiv
preprints, conference papers (GROBID), theses and software, data and web. The groups have
different bases, hence percent.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotSilver.py synthetic-present \
  --record $N --out $N/figures/present-types.pdf
```

## `absent-links.pdf` (superseded by `types-synthetic.pdf`)

Redrawn 2026-11-18. Absent references (994): per citation type (both closeness
bins together, n in the label) and extractor one 100 %-stacked bar of wrong
link (every link of an absent reference is wrong), unlinked and error (only
drawn if non-zero), and the group "all absent references" (wrong link: Gemma
75.4, Llama 78.2, GROBID 74.6 %). The closeness bins differ little (Gemma 75.7
and 75.1 %); their numbers are in `evaluation/synthetic-score.json` only.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotSilver.py synthetic-absent \
  --record $N --out $N/figures/absent-links.pdf
```

## `composition-present.pdf` and `composition-absent.pdf`

One stacked bar per extractor. Present: correct links by deciding step
(exact-title, BM25 title, metadata), wrong link, unlinked, error. Absent: links
by deciding step (all wrong), unlinked, error. An error segment that no
extractor has is not drawn (there is none in this run). Redrawn 2026-11-18 at
5.4 to 5.5 in wide and 2.0 in high (text width 5.9 in): base font 9 pt, counts 10 pt.

```
PYTHONPATH=module .venv/bin/python tools/plots/PlotSilver.py synthetic-composition \
  --kind present --width 5.3 --font 9 --record $N --out $N/figures/composition-present.pdf
PYTHONPATH=module .venv/bin/python tools/plots/PlotSilver.py synthetic-composition \
  --kind absent --width 5.3 --font 9 --record $N --out $N/figures/composition-absent.pdf
```

## Strict counts

The figures show the version-aware judgement only. The strict counts per
extractor and type (equal to the version-aware ones on the present references
of this run: Gemma 787, Llama 758, GROBID 767 of 1,006) are in
`evaluation/judging-modes.{json,txt}`, from `evaluation/synthetic-score.json`:

```
PYTHONPATH=module .venv/bin/python tools/plots/JudgingModes.py synthetic \
  --record runs/2026-11-15-synthetic-run
```

Redrawn 2026-11-18 (label placement): a count or share is written inside its
segment only if its label takes at most 60 % of the segment; otherwise it is
written next to the bar with a short arrow that points at the segment
(`citematch.evaluation.plotting.label_segments`; one-bar-per-type figure:
right of the bar for the last segment, else inside the segment to its left).
Bar rows are 0.46 in high with room above the first bar; the latency figure
is 0.32 in per row plus 0.75 in. Values unchanged.

## Checksums (SHA-256)

- `types-synthetic.pdf`:
  `e406e2fe0a7e611839d9e12891930eb2fbac98f30319511495dc66b9f6e9e982`
- `present-types.pdf`:
  `34e41bc4764ce358ae705dc96d952bd98151f59d5f0e1164a24003a7205183e3`
- `absent-links.pdf`:
  `d5b32b8009a4d72f34f9faa93435fefeb00adc575ff9c7afec6e69ccf068f93d`
- `composition-present.pdf`:
  `c703ac01855b83f5b2e61f1052636e9101a3159a3ecb01b01db0dd33b4b03bec`
- `composition-absent.pdf`:
  `e78800998d2330923b3eff24f3f003df7c47519e7b8fb815ec28c900d49662fe`
