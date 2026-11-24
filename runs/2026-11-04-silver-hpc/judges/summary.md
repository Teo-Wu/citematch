# Judge verdicts of stage H5b

Three blind judges (judge A, judge B, judge C) answered both sheets;
every ABSENT verdict rests on at least three searches. Verdict files:
`judges/{A5,B5,C5}/{hand288,silvercheck100}.jsonl`.

## hand288 (judged stratum)

Merge: `HandStratum.py merge` with the rule of the POC (R7): unanimous
verdicts are kept, disagreements are excluded and listed in
`hand/merged/disagreements.jsonl`, work ids of one version class agree. The
tool needs three different file names, so the files are copied to
`hand/judges/judge{A,B,C}.jsonl` (A5 to A, B5 to B, C5 to C).

288 items: 252 unanimous (87.5 %); kept 164 positives and 84 verified
negatives (N2); 4 unanimous UNSURE dropped; 36 disagreements dropped.
(The POC had 78.3 % unanimous of 300.)

Pairwise agreement (verdict strings): A-B 90.6 %, A-C 93.4 %, B-C 89.6 %.
Fleiss' kappa 0.901 over the verdicts, 0.828 over the categories
{work, ABSENT, UNSURE}.

Per flag (items, kept, kappa verdicts / categories, pairwise A-B, A-C, B-C):

| flag | items | kept | kappa | kappa cat. | A-B | A-C | B-C |
|---|---|---|---|---|---|---|---|
| old_style | 100 | 82 | 0.878 | 0.308 | 84 % | 94 % | 86 % |
| negative_cue | 59 | 56 | 0.882 | 0.871 | 94.9 % | 96.6 % | 96.6 % |
| book_chapter | 50 | 37 | 0.841 | 0.733 | 90 % | 84 % | 82 % |
| report | 29 | 24 | 0.874 | 0.816 | 89.7 % | 93.1 % | 86.2 % |
| thesis | 30 | 29 | 0.974 | 0.955 | 100 % | 96.7 % | 96.7 % |
| web | 20 | 20 | 1.0 | 1.0 | 100 % | 100 % | 100 % |

The category kappa of old_style is low because 94 of 100 items are WORK
for nearly all judges, so chance agreement is high; the verdict kappa and
the pairwise shares are the better figures there.

Per flag and era bin (kept / excluded by disagreement / unanimous UNSURE):

| flag | 2000-2009 | 2010-2022 | 2023-2024 |
|---|---|---|---|
| old_style | 27 / 7 / 0 | 27 / 6 / 0 | 28 / 5 / 0 |
| negative_cue | 19 / 1 / 0 | 20 / 0 / 0 | 17 / 2 / 0 |
| book_chapter | 13 / 2 / 2 | 13 / 3 / 1 | 11 / 5 / 0 |
| report | 5 / 3 / 1 | 10 / 0 / 0 | 9 / 1 / 0 |
| thesis | 10 / 0 / 0 | 9 / 1 / 0 | 10 / 0 / 0 |
| web | - | 10 / 0 / 0 | 10 / 0 / 0 |

Kept classes: N2 84, journal 77, book_chapter 29, thesis 18,
software_data_web 15, report 13, unpublished 9, no_venue 2, conference 1.

Chain input: `chain-hand/run.sh prepare` rebuilt `chain-hand/input` from
`hand/merged` (164 positives, 84 negatives, 248 entries). All 248 raw
strings are in the answer store (0 misses against 11130 answers, checked by
computing the cache keys; no key in the environment, no call made).

## silvercheck100 (label error of the silver set)

100 entries, 71 from `<=2022` and 29 from `>=2023`, proportional to the
silver set, so no era reweighting is needed. Verdicts: correct, version-of,
wrong, unsure. Majority = at least two of three judges.

| share | all (n=100) | `<=2022` (n=71) | `>=2023` (n=29) |
|---|---|---|---|
| unanimous wrong | 1 = 1.0 % [0.2, 5.4] | 0 = 0 % [0, 5.1] | 1 = 3.4 % [0.6, 17.2] |
| majority wrong | 1 = 1.0 % [0.2, 5.4] | 0 = 0 % [0, 5.1] | 1 = 3.4 % [0.6, 17.2] |
| any judge wrong | 2 | 0 | 2 |
| majority version-of | 6 = 6 % | 2 | 4 |
| majority unsure | 3 = 3 % | 2 | 1 |
| majority correct | 90 | 67 | 23 |

(Wilson 95 % intervals in brackets.) Per judge: A 90 correct, 6 version-of,
3 unsure, 1 wrong; B 94, 2, 2, 2; C 88, 6, 5, 1. Fleiss' kappa over the four
verdicts 0.694. The version-of verdicts are all `>=2023` arXiv-preprint
entries whose claimed work is the published version (S034, S038, S069, S082)
scoring is version-aware, so they count as right.

Sensitivity to the corrupted OpenAlex records: S044 (record W3168867926 has
the LoRA arXiv id but a corrupted title; A and C correct, B wrong) and S066
(DistilBERT record with garbled authors and venue; A and B correct, C
unsure) are errors of the OpenAlex record, not of the label. S044 does not
enter the majority-wrong count, so the figures stand; counting it as wrong
would give 2 of 100.

The only majority-wrong item is S078 (all three judges wrong): the entry
cites Budinger, Furusawa and van Loock, "All-optical quantum computing
using cubic phase gates"; the label W4376865104 is a different paper
(Yanagimoto et al.); the judges give W4400110714. The label source was
`contained_arxiv`, auto check `validated`.

Disputed items (verdict A / B / C; every item with a differing verdict or a
wrong vote):

| item | era | verdicts | remark |
|---|---|---|---|
| S034 | >=2023 | version-of / correct / version-of | Voicebox, NeurIPS version of the preprint |
| S038 | >=2023 | version-of / correct / version-of | HyperGraphDis, ICWSM 2024 version |
| S044 | >=2023 | correct / wrong / correct | LoRA, corrupted title in the record |
| S050 | >=2023 | unsure / correct / unsure | authors and year only |
| S066 | >=2023 | correct / correct / unsure | DistilBERT, garbled record |
| S069 | >=2023 | version-of / correct / version-of | SAM for medical images, journal version |
| S078 | >=2023 | wrong / wrong / wrong | different paper, see above |
| S082 | >=2023 | version-of / correct / version-of | EMNLP 2023 version |
| S089 | >=2023 | correct / correct / unsure | authors and year only |

All disputed items are `>=2023`; the `<=2022` bin has no wrong vote.
Conclusion: the label error rate of the sample is 1 % (95 % CI 0.2 to
5.4 %), at most 2 % with S044 counted.
