# 2026-11-08 final test89 evaluation

Purpose: rerun every configuration of `runs/2026-10-18-test89-final` with the code
of the final pipeline (same-version strict
scoring, tolerant surname match, malformed-answer retry, title plausibility
check, fetch stage, Export check) and show what changes against
`runs/2026-11-08-strict-same-version/test89`.

## Commands

From the repository root, with `SCADS_API_KEY` and `OPENALEX_API_KEY` unset;
`OPENALEX` (works-v6), `INDEX_CACHE` (the index cache with entry 634d4392...)
and `WORKROOT` (scratch) set by the caller:

- `run.sh`: the run.sh of the 2026-10-18 record with the record path and the
  work directory name changed. Cache-only: the same LLM caches, GROBID TEI
  replies and OpenAlex data as before. A Snakemake dry run confirmed that the
  new fetch stage does not run while the OpenAlex directory exists.
- `evaluate.sh`: the scoring of the strict record (buckets of the same version
  plus version groups), with the extended corpus rebuilt from this record's
  decisions and candidates (index read-only), then the results table, paired
  statistics and the step analysis.
- `CompareEntries.py`: per-entry old -> new outcome and reason (`changed.tsv`).
- `DiffMetrics.py`: every changed number of the metrics and recall files.

Configs and logs are scrubbed: `<repo>`, `<openalex-root>`, `<tmp>`,
`<host>`, `<user>` replace local paths, the host name and the user name.

## Result

See `diff.txt`.
Only H4 (Llama chain) changes: two title check fires (both already recorded
in `runs/2026-11-08-rework4-llm-calls`) turn two wrong links into correct
ones: 73 -> 75 version-aware correct, 66 -> 68 strict, 6 -> 4 wrong. H4 now
equals H1 in every count. H1, H2, H3 and the H1-H2 comparison are unchanged.
