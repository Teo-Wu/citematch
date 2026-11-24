# dev207 final runs without the title guardrail (2026-10-18)

The production results of the dev207 benchmark after the title guardrail was
removed and after the answer `{}` became NO_RESULT (commit `4b3ab03`) instead of
a malformed extraction. The new records of the runs of
the earlier dev207 rerun (guard on, one Gemma error; that record was removed on
2026-10-18, its needed inputs are in `inputs/`). Cache only: `SCADS_API_KEY` is unset and no config has an endpoint,
so a cache miss fails the run. Nothing here is input to the pipeline; it is a
record.

## What was run

- Code: citematch main at `6229cd4` (`run.sh`, `evaluate.sh`), where the decision
  status ABSTAIN is merged into NO_MATCH. The first run of this record was at
  `3899386`; the rerun on `6229cd4` has the same correct and wrong counts and
  every former abstained count is now "not linked" (abstained + no_match of the
  first run, checked per row). Index
  `index-cache/634d4392...` (works-v6, release 2026-10-14), cache hit.
  `use_resolve_ids: false` (masked text), `max_error_ratio: 0.0` for all three
  extractors, so any error row of an extraction stops the run.
- Extractions, stored answers only: Gemma-4-26B-A4B (production) from
  `runs/2026-10-18-dev207-final/inputs/llm-cache-gemma`; Llama-3.3-70B
  from `data/dev207/llm-cache`; GROBID 0.8.2 rebuilt by
  `tools/ablation/GrobidExtract.py` from the TEI replies in
  `runs/2026-10-18-dev207-final/inputs/grobid-cache` (no server).
- Runs (`config/`): Gemma `exact_title`, `title_bm25` and `biblio` alone and the
  chain `exact_title`, `title_bm25`, `biblio` (production); the chain for
  Llama and for GROBID.
- Scoring (`evaluate.sh`): identity buckets over every decision and candidate of
  all runs and the released links (`ExtendCorpus.py --from-index`), gold alias
  map `runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv`,
  version-aware headline. Paired statistics: 10000 resamples of the citing
  papers, seed 42. Released links as in the 2026-10-18 rerun record
  (`evaluation/MakeReleasedDecisions.py`).

## Layout

`run.sh`, `evaluate.sh`, `config/`, `logs/`; `pipeline/<extractor>/` (prep,
extract, per tag `<tag>/<year>/dev207/{decisions,retrievals,steps}.jsonl`,
benchmarks; tags `exact_title`, `title_bm25`, `biblio` and
`chain_exact_title+title_bm25+biblio`); `evaluation/` (metrics and recall per
run, `paired.txt`/`paired.json`, `outcome-classes.json`, `results.txt` made by
`summarize.py`, extended corpus, `buckets.jsonl`, released links);
`step-analysis/` (`StepAnalysis.py` on the Gemma chain).

## Result (of 207, version-aware, 95 % Wilson interval in entries)

| Run | correct | interval | strict | wrong | not linked | error | steps (decided) |
|---|---|---|---|---|---|---|---|
| Gemma chain (production) | 164 | 152-174 | 147 | 11 | 32 | 0 | et 152, bm25 14, biblio 9 |
| Gemma exact_title | 145 | 131-157 | 130 | 7 | 55 | 0 | |
| Gemma title_bm25 | 158 | 145-169 | 141 | 8 | 41 | 0 | |
| Gemma biblio alone | 25 | 17-36 | 24 | 3 | 179 | 0 | |
| Llama chain | 165 | 153-175 | 149 | 12 | 30 | 0 | et 156, bm25 13, biblio 8 |
| GROBID chain | 159 | 146-170 | 144 | 16 | 32 | 0 | et 142, bm25 25, biblio 8 |
| Released links, mapped | 106 | 92-120 | 86 | 4 | 97 | 0 | |
| Released links, raw | 95 | 81-109 | 75 | 15 | 97 | 0 | |

Not linked is the status NO_MATCH (before the merge: abstain and no_match). Plausibility, checked by `summarize.py` (it stops
otherwise): every run sums to 207 (correct + wrong + not linked + error); the
decided counts of the steps add up to the links of the chain (Gemma 175 = 152 +
14 + 9, Llama 177 = 156 + 13 + 8, GROBID 175 = 142 + 25 + 8; also the step
analysis: chain row 175 resolved, 164 correct, 11 wrong, 32 left). The Gemma
error count is 0, as expected: no run has an error row.

Paired (exact McNemar, only-first / only-second discordant counts; difference
with bootstrap 95 % interval, in entries):

- Gemma chain against exact_title alone: 19 and 0, p = 3.8e-6, difference 19
  (11 to 28). Against title_bm25 alone: 6 and 0, p = 0.031, 6 (1 to 12). Against
  biblio alone: 139 and 0.
- Llama chain against Gemma chain: 1 and 0, p = 1.0, 1 (0 to 3). Llama chain
  against GROBID chain: 6 and 0, p = 0.031, 6 (2 to 11).
- Gemma chain against the mapped released links: 69 and 11, p = 3.9e-12,
  difference 58 (45 to 77).

Outcome classes (`evaluation/outcome-classes.json`, counts of 207, correct /
no_title / container / unlinked_duplicate / questionable_label /
extraction_failure): Llama 165 / 32 / 5 / 4 / 1 / 0, GROBID 159 / 32 / 5 / 4 /
1 / 6, Gemma 164 / 32 / 5 / 4 / 1 / 1. `extraction_failure` is the class of a
wrong link that another extractor links correctly, not an error status.

## Change against the 2026-10-18 guard-on records, per entry

Every other decision is the same as in the earlier guard-on dev207 rerun
(compared entry by entry: status and decided work).

- Gemma, all tags: `1802.05996#2358634986da8c8cc99f95c2824494af90ce633b` was the
  one error (the cached answer `{}`, then malformed); it is now NO_RESULT and
  every tag leaves it not linked (`biblio` finds no candidate that it decides). This
  is the only change in `exact_title` and `biblio` alone and in the chain
  against the guard-off chain of the old record. Error 1 to 0, not linked +1,
  correct and wrong unchanged.
- Gemma chain and `title_bm25` alone, additionally `1207.1653#4a728ffb...`:
  not linked under the guard, now linked to `W6984474966`, a wrong link (the
  reference names lecture notes; the guard had rejected it). The chain: wrong
  10 to 11, not linked 32 to 32 (the one lost to the `{}` entry is the one gained
  here), correct 164 as before. The old guard-off chain had exactly these 164 /
  11 and the same decisions apart from the error entry.
- Llama chain: `1207.1653` as for Gemma, wrong 11 to 12, not linked 31 to 30,
  correct 165.
- GROBID chain: three entries the guard had turned into non-links are now
  linked, all wrong: `1212.1945#17c6cb08...` (`W7095555811`),
  `quant-ph/0504177#1028a3e0...` (`W6910499474`), `quant-ph/0511065#085dead4...`
  (`W4241251112`). Wrong 13 to 16, not linked 35 to 32, correct 159 as before.
- So the guard never rejected a correct link on dev207, in any extractor: no
  correct count changed anywhere. The selection bias (every dev207 reference
  has a gold work in the index) limits what this says about references whose
  work is absent.
