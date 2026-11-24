# Acceptance rules for BM25 title links, offline trade-off (2026-11-16)

The BM25 title step links its best candidate without a minimum score. This
record counts what an acceptance rule on these links would gain (wrong links
removed) and cost (correct links lost). It reads stored chain outputs only: no
model call, no index, no network. No pipeline code path and no earlier result
changed. test89 and the silver test split are not read.

## What was run

`run.sh` (stage `figure` draws the figure) calls
`tools/evaluation/AcceptanceTradeoff.py` once per data set and
`tools/plots/PlotAcceptance.py` once. The rules are in
`citematch.evaluation.acceptance`; scoring is `scoring.build_judge`,
version-aware.

- `silver-dev`: Gemma chain of `runs/2026-11-08-f5c-silver/chain-dev`, the 584
  BM25 links of the kept positives (F5b labels and version classes, read
  from a git-ignored directory; the buckets are those of the F5c record).
- `dev207-gemma`, `dev207-llama`: `runs/2026-11-08-rework4-dev207`, with its
  buckets and the alias map. 14 and 13 BM25 links: too few for a rate.
- `synthetic-gemma`, `-llama`, `-grobid`: `runs/2026-11-15-synthetic-run`,
  entries `synth-*` (the twins are left out). Group `present` (gold work in
  the index) and `absent` (every link is wrong).

A BM25 link is an entry whose deciding step in the chain's `steps.jsonl` is
`title_bm25`; the score is that of the chosen work in the stored retrieval.

## Rules

- R1: BM25 score at least `t`, `t` = 0, 5, ..., 120.
- R2: Jaccard similarity of the content words (the rule of `closeness.get_content_words`)
  of the extracted and the candidate title at least `s`, `s` = 0, 0.1, ..., 1.
- R3: the folded surname of the first extracted author is a surname of any
  candidate author (`core.text.get_surname_spellings`, as the metadata step).
- R4: extracted and candidate year differ by at most one.
- R3 or R4, R3 and R4.

R3 and R4 have no parameter. A datum missing on either side means the rule
accepts the link (nothing speaks against it).

Rejected links: for `synthetic-gemma` the outcome of the metadata step alone
for the same extraction (`gemma/pipeline/biblio`); everywhere else the entry
counts as unlinked, a slight underestimate of what a rejection gives back. The
`rejected` field of the JSON tables counts rejected links by `was>becomes`.

## Files

- `tables/<set>.json` and `.txt`: per rule and threshold, `correct_kept`,
  `correct_lost`, `wrong_kept`, `wrong_removed`, `rejected`.
- `figures/acceptance_tradeoff.{png,pdf}`: x = correct BM25 links lost on
  the silver development part (% of 385), y = wrong BM25 links removed on the
  synthetic absent references (% of 745, Gemma). Minimum BM25 score is a curve
  with 30, 40 and 50 marked; minimum title similarity is dashed and marked
  circular on the synthetic set; the four checks are single points with their
  own marker and label. Plain percentages, no error bars.
- `tables/thesis-table.md`: counts and percentages for the four checks and
  the minimum BM25 score 30, 40 and 50, all eight columns (silver development part of 385
  correct and 199 wrong links, dev207 of 13 and 1, synthetic present of 46
  and 13, synthetic absent of 745). `tables/thesis-table.tex` (updated 2026-11-18) has five data columns with
counts and percentages (`silver development part`: correct lost of 385, wrong
removed of 199; `synthetic, real works`: correct lost of 46, wrong removed of
13; `invented works`: wrong removed of 745) and two row blocks, the four
checks and the minimum BM25 score 30, 40 and 50; within each block the fewest
correct links lost and the most wrong links removed are bold. The 14 dev207
  links (13 correct, 1 wrong) belong in the thesis caption; the Markdown
  table keeps the dev207 columns. Both are
  written by `PlotAcceptance.py` from the JSON tables. The
  test `tests/test_tools_plot_acceptance.py` checks the values against the
  JSON tables.

## Commands

    F5B_GOLD=<f5b chain-dev gold directory> sh runs/2026-11-16-acceptance-tradeoff/run.sh
    sh runs/2026-11-16-acceptance-tradeoff/run.sh figure   # figures and thesis table

`figures/acceptance_score.{pdf,png}` (updated 2026-11-18) is the small thesis
figure: only the minimum BM25 score curve on the silver development part
(correct links lost of 385 vs wrong links removed of 199, in %), 3.6 x 2.3 in,
the floors 30, 40 and 50 marked; the checks are in the thesis table.

sha256 of the outputs (a repeated run gives the same bytes):

    f084d2a48bbb8f3667a5c5495bd7f80d71998d96338836ec9fe9dc0e137b3b57  figures/acceptance_tradeoff.pdf
    53312cfc51f38e0bafd2a014107c9401e1e6fae54d53690143eb6a3fe04250cb  figures/acceptance_tradeoff.png
    603a33e72775e0e0a882059cb6e826982478095131e16f5dac38471b84c21154  figures/acceptance_score.pdf
    eb99510814c40ca72b32f43dcd40ddd6261d6f6b293139d62fa9be942f5d6466  figures/acceptance_score.png
    a926a224873db35529e6a084fa53715f1e0fd6c6e09a960d694aab3b0c3be421  tables/thesis-table.md
    279d2141dd20399fd648478867df46b3c99dd9a4e229c1919947a0cca0e31abf  tables/thesis-table.tex

## Caveats

- R2 is circular on the synthetic set: the title of an absent reference was
  built to have a content-word overlap below 0.8 with every indexed title, so
  R2 at `s` = 0.8 removes every absent link by construction.
- The absent references carry the authors, year and venue of a donor work, so
  R3 and R4 reject their links largely by construction too.
- Synthetic present counts are small (59 BM25 links for Gemma).
