# test89 final runs without the title guardrail (2026-10-18)

The hypotheses of the test-set protocol section 20 that remain after the
title guardrail was removed (the guardrail-off chain of the earlier record no longer exists), run
on commit `6229cd4` (the answer `{}` is NO_RESULT, commit `4b3ab03`; ABSTAIN is
merged into NO_MATCH; the first run was at `3899386` and has the same correct and
wrong counts, with not linked = its unlinked + abstained, checked per row), from stored
extractions only: `SCADS_API_KEY` is unset and no config has an endpoint, so a
cache miss fails the run. New records; the earlier test89-v7 record was removed on 2026-10-18.
Index `634d4392...` (works-v6, release 2026-10-14), `use_resolve_ids: false`,
masked text, `max_error_ratio: 0.0`, gold alias map
`runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv` in scoring only.
Nothing here is input to the pipeline; it is a record. The scores of H4 are
initial: the 10 new pairs were adjudicated before final scoring (see `runs/2026-11-08-rework4-test89/README.md` for the final thesis scores of 75/4/10).

## What was run

| Id | Extraction (cache) | Retrieval |
|---|---|---|
| H1 | Gemma-4-26B-A4B (`data/test89/llm-cache`) | chain `exact_title`, `title_bm25`, `biblio` |
| H2 | same | `exact_title` alone |
| H3 | GROBID 0.8.2, rebuilt from the TEI replies of `runs/2026-10-18-test89-final/inputs/grobid-cache` (no server) | the chain |
| H4 | Llama-3.3-70B (`data/test89/llm-cache-llama`) | the chain |

`run.sh` makes the configs (`config/`) and writes
`pipeline/<extractor>/<tag>/<year>/test89/{decisions,retrievals,steps}.jsonl`.
It stops on any error row of an extraction; there was none. `run.sh steps`
also ran `title_bm25` and `biblio` alone on the Gemma extraction, the
input of the step analysis of H1 (not a hypothesis of section 20).
`evaluate.sh` scores (buckets over every candidate and decision of the four
runs, with the existing adjudication including the author's two verdicts of
2026-10-17 as in the v7 record), makes `evaluation/results.txt`, the paired
statistic and the step analysis.

## New pairs and the judges' verdicts

`adjudication/ListPendingPairs.py` pools the decided work and the first 5
candidates of every decision of the four runs (99 distinct pairs of gold work
and candidate) and drops the pairs covered by the existing test89 adjudication
(`runs/2026-10-18-test89-final/inputs/adjudication-test89/key.jsonl`), the author's two verdicts
of 2026-10-17, the gold alias map, and the 14 pairs that the blind judges of
the earlier test89-v7 record judged (all `different_work`). Result: 10 pairs are
not covered (`adjudication/pending-pairs.tsv`), all proposed by H4 (Llama), in 2
entries:

- `2205.03910#89ada187...`, gold `W1816400090`: H4 now links `W4232295366`
  (decided work, also rank 2 of the list); the other pairs are ranks 1, 3, 4, 5.
- `1204.5299#c092a1c4...`, gold `W6948087769`: H4 now links `W7048073190`
  (decided work, also rank 1); the other pairs are ranks 2 to 5.

`adjudication/sheet.csv` is the blind sheet of the 10 pairs (2 groups; key file
kept out of the repository, see `adjudication/README.md`). Three blind LLM
judges filled it: `judgeA.csv` (LLM judge A), `judgeB.csv` (LLM judge B),
`judgeC.csv` (LLM judge C); `review.csv` is the review sheet of the author
(`tools/provenance/BuildReviewSheet.py`).

| Pairs | judge A | judge B | judge C | flag |
|---|---|---|---|---|
| 10 | different_work 10 | different_work 10 | different_work 10 | agree 10, disagree 0, unsure 0 |

Raw agreement is 1.0 for every pair of judges; Cohen's kappa is undefined
(every judge uses one category). The scores below use these verdicts
provisionally. Author verdicts 2026-10-18: agrees with the judges on all 24 pairs
the author column (`final_verdict`) of both
`review.csv` files holds `different_work`. A
`different_work` verdict adds no member to a version class, so a link to such
a work is wrong and no bucket changes; if the author overturns a verdict, only
the entry of that link can change. H1, H2 and H3 have no new pair.

The two H4 links are the cost of removing the guardrail: Llama extraction
errors (a title that is a stray token or a fragment) matched to junk records
that share that token, which the guardrail had rejected (v7: not linked).

## Initial result (superseded by `runs/2026-11-08-rework4-test89/README.md`, 75/4/10) (of 89, version-aware, 95 % Wilson interval in entries)

| Run | correct | interval | strict | wrong | pending (none left) | not linked | error | sum | links | steps (decided) |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 full chain | 75 | 67-80 | 68 | 4 | 0 | 10 | 0 | 89 | 79 | et 72, bm25 4, biblio 3 |
| H2 exact_title alone | 70 | 61-76 | 64 | 2 | 0 | 17 | 0 | 89 | 72 | |
| H3 GROBID chain | 72 | 63-78 | 65 | 2 | 0 | 15 | 0 | 89 | 74 | et 67, bm25 4, biblio 3 |
| H4 Llama chain | 73 | 65-79 | 66 | 6 | 0 | 10 | 0 | 89 | 79 | et 74, bm25 5, biblio 0 |

Plausibility, checked by `evaluation/Summarize.py` (it stops otherwise): every
run sums to 89; the decided counts of the steps add up to the links (H1 79 = 72
+ 4 + 3, H3 74 = 67 + 4 + 3, H4 79 = 74 + 5 + 0; the step analysis agrees: chain
row 79 resolved, 75 correct, 4 wrong, 10 left). No run has an error row.
`not linked` is the status NO_MATCH.

H1 against H2 (`evaluation/paired.txt`, exact McNemar, no bootstrap): 5 entries
only the chain has correct, 0 only `exact_title` alone, two-sided p = 0.0625.
Neither run has a new pair, so the comparison does not depend on the open verdicts.

## Change against the v7 guard-on records (2026-10-18), per entry

Every other decision of each run equals the v7 record (compared entry by entry:
status and decided work); H2 is identical.

- H1: `1212.0135#f2129e62...` not linked under the guardrail and now links
  `W1555674187`, a wrong link. Correct 75 as before, wrong 2 + 1 pending to 4
  (this link, and `quant-ph/0510194`, whose `biblio` link `W2124498007` was
  pending in v7 and is now a different-work pair judged by the v7 blind
  judges, so wrong), not linked 10 to 9. The decisions equal the earlier guardrail-off run exactly.
- H3: `1802.00281#041e4f17...` not linked and now links `W2806666988`, a correct
  link: correct 71 to 72, not linked 15 to 14, wrong 1 + 1 pending to 2 (the
  same `W2124498007` pair).
- H4: the two entries above; not linked 11 to 9, wrong 4 to 6, correct
  unchanged (the new links are wrong under the judges' verdicts).
- The guardrail therefore cost one correct link on test89 (H3) and rejected one
  wrong link in H1 and two wrong links of H4.
