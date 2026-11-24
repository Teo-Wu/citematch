# 2026-11-08 final silver evaluation with the final code (F5c)

Purpose: the final silver record F5b (`runs/2026-11-08-f5b-silver`) scored
the decisions of RW4-M (`runs/2026-11-08-rework4-silver`), which the code of
the earlier pipeline made, before the fix F3d (a surname-first reading
needs a surname-shaped first word, so "Wei LIU" or "J. LIU" no longer give
"Wei" or "J." as a surname). F5c reruns the Gemma production chain of RW4-M
on chain-test and chain-dev with the final pipeline implementation, and scores the new decisions exactly as F5b
does: D1 labels, bucket sidecar and version groups, three era bins.

No model call: the extraction reads copies of the RW4-M answer stores with
`SCADS_API_KEY` and `OPENALEX_API_KEY` unset, and the script stops on any
error row. There were 0 error rows (0 cache misses) in both splits.

Code changes after the earlier run that can touch a decision: F3d (retrieval) only.
F3c (retry only empty or truncated answers) affects fresh answers only, so it
is inert on a cache-only run; the other changes are evaluation, dataset,
download and formatting work.

## Files and commands

From the repository root; `OPENALEX` (works-v6), `INDEX_CACHE` and `WORKROOT`
(scratch) are set by the caller, the index is only read. The regenerable F5b
inputs (gold labels, version classes, strata, entry years) must exist, from
`sh runs/2026-11-08-f5b-silver/run.sh silver`.

- `run.sh chain <split>`: cache-only extraction and the chain, results in
  `chain-<split>/pipeline/` (configs and logs scrubbed: `<repo>`,
  `<openalex-root>`, `<host>`, `<user>`).
- `run.sh evaluate <split>`: `MakeScored.py` (rows of the kept positives,
  checked against the entry rows that F5b scored), `ExtendCorpus.py`,
  `BuildIdentityBuckets.py`, `Evaluate.py`, `EvaluateRecall.py` and
  `EvaluateStrata.py` with the arguments of F5b, into `chain-<split>/evaluation/`.
  The duplicate classes are those of F5b.
- `Compare.py` writes `comparison.txt` (F5b -> F5c, and the decision diff
  against RW4-M) and `changed.tsv` (one row per changed decision, with the fix
  that explains it).

## Result (`comparison.txt`)

No decision changed. In both splits the extractions, decisions and retrievals
of the positive and the N2 chunks are byte-identical to those of RW4-M (test
28,857 + 339 entries, dev 10,829 + 162; only the timings in `steps.jsonl`
differ), so `changed.tsv` has only its header. Every F5b figure stands:

| figure (test) | F5b | F5c |
|---|---|---|
| version-aware headline | 70.44 [68.35, 72.34] | 70.44 [68.35, 72.34] |
| strict headline | 69.93 [67.86, 71.81] | 69.93 [67.86, 71.81] |
| 2000-2014 (n 1,634) | 56.05 / 55.00 | 56.05 / 55.00 |
| 2015-2022 (n 18,690) | 74.94 / 74.57 | 74.94 / 74.57 |
| 2023+ (n 8,108) | 78.04 / 77.88 | 78.04 / 77.88 |

Dev: 65.68 [62.47, 74.44] version-aware, 65.38 strict, unchanged. The
evaluation outputs equal those of F5b byte for byte, except that
`metrics-chain.json` names the input files of this record.

Why F3d changes nothing here: 46 test and 22 dev entries have an extracted
author name of the shape that F3d affects (no comma, last word two or three
capitals, first word not surname-shaped), and all of them are decided by
`exact_title` (test 38, dev 22) or `title_bm25` (test 8) before the `biblio`
step, the only step that compares surnames. Names on the candidate side
were not counted; they cannot have mattered, as no decision changed.
