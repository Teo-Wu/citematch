# 2026-11-18 silver test results by sample role

Purpose: the silver test part (28,432 kept entries) split by the sample that
the entry comes from, so that the results on the proportional sample `M` stand
next to the pool and all entries. Offline recount of stored outputs: no run,
no model call, no network.

## The two samples

- `M`: 1,300 papers drawn proportionally to unarXive by year (2000 on); 9,550
  test entries (9,569 with the 19 entries that are also in the pool).
- `pool`: 2,423 papers of 2015 to 2024 only; 18,863 test entries that are in
  the pool only. The pool was drawn as the source of the synthetic set (export
  commit b922131c) and was later added to the silver set.
- 19 test entries are in both samples. Groups: `M` is every entry with the role
  `M` (9,569), `pool-only` every pool entry without the role `M` (18,863),
  `all` every entry (28,432). The role is `roles` of
  `runs/2026-11-08-f5b-silver/silver/silver_meta.jsonl`, joined by `entry_id`.

## Year shares (papers or entries from 2015 on)

| set | from 2015 |
|---|---|
| unarXive papers 2000 to 2024 (`frame_eligible`, role M of `runs/2026-11-04-silver-hpc/weights.tsv`) | 65.4 % |
| silver test entries | 94.3 % |
| `M` entries | 82.9 % |

The pool adds only recent papers, which is why the silver test part is
younger than unarXive and why M alone is closer to it.

## Scoring and inputs

The scoring is that of `tools/plots/JudgingModes.py`: version-aware and
strict, per entry, from the decisions and the F5b gold (the scoring of
`PlotSilver.py type-outcomes`). Correct is a linked entry that the judge
accepts; wrong is a linked entry that the judge rejects; unlinked is
`no_match`; error is a failed entry. Shares are of the entries of the group.
The new command is `JudgingModes.py roles` (tests in
`tests/test_tools_judging_modes.py`). Inputs are the records of the figure
READMEs: `runs/2026-11-08-silver-ablations-final`,
`runs/2026-11-08-silver-extractors-full` and the F5c chain test (Gemma), with
the F5b gold. The `all` group is asserted to equal the committed
`evaluation/judging-modes.json` of both records, in total and per citation
type, for every variant; the run stops otherwise. `run.sh` writes
`tables/m-only.{txt,json}` (all tables, including every citation type for each
group, and both modes).

## Result (version-aware; strict in the table files)

Full chain per extractor:

| extractor | group | n | correct | wrong | unlinked | error |
|---|---|---|---|---|---|---|
| Gemma | M | 9,569 | 68.54 % | 6.90 % | 24.56 % | 0 |
| Gemma | pool-only | 18,863 | 68.40 % | 5.88 % | 25.71 % | 0 |
| Gemma | all | 28,432 | 68.45 % | 6.23 % | 25.32 % | 0 |
| Llama | M | 9,569 | 64.05 % | 13.59 % | 22.33 % | 3 |
| Llama | pool-only | 18,863 | 64.60 % | 11.88 % | 23.50 % | 3 |
| Llama | all | 28,432 | 64.42 % | 12.45 % | 23.11 % | 6 |
| GROBID | M | 9,569 | 68.18 % | 7.87 % | 23.95 % | 0 |
| GROBID | pool-only | 18,863 | 67.80 % | 6.61 % | 25.59 % | 0 |
| GROBID | all | 28,432 | 67.93 % | 7.03 % | 25.04 % | 0 |

Each step alone (Gemma), correct / wrong / unlinked share:

| variant | M | pool-only | all |
|---|---|---|---|
| exact_title | 46.77 / 3.91 / 49.33 | 49.89 / 3.53 / 46.58 | 48.84 / 3.66 / 47.50 |
| title_bm25 | 52.04 / 6.76 / 41.20 | 54.15 / 5.91 / 39.94 | 53.44 / 6.20 / 40.36 |
| biblio | 30.35 / 0.87 / 68.78 | 31.54 / 0.63 / 67.84 | 31.14 / 0.71 / 68.16 |
| full chain | 68.54 / 6.90 / 24.56 | 68.40 / 5.88 / 25.71 | 68.45 / 6.23 / 25.32 |

Era inside M, Gemma full chain: 2000 to 2014 (1,634 entries) 57.16 % correct,
8.45 % wrong, 34.39 % unlinked; 2015 to 2024 (7,935 entries) 70.89 %, 6.58 %,
22.53 %. The per-type tables (Gemma, per group) are in `tables/m-only.txt`.
