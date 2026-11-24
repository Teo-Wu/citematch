# 2026-11-18 make-up of the evaluation sets

Purpose: a committed record of what the silver set, the synthetic set, dev207
and test89 consist of, so that the thesis can describe them with sourced
numbers. Offline: stored files only, no pipeline run, no model call, no index,
no network. Code: `tools/dataset/DescribeSetComposition.py` (tests:
`tests/test_tools_describe_set_composition.py`), started by `run.sh`.

## Command

From the repository root; `F5B` is the F5b record directory of the main
checkout, whose silver files are git-ignored (read only):

```
F5B=<runs/2026-11-08-f5b-silver directory> sh runs/2026-11-18-set-composition/run.sh
```

Output: `tables/{silver,synthetic,dev207,test89}.{json,md,txt}`. The JSON files
hold every count (per year too); `.md` and `.txt` show the same tables.
Rerunning gives the same bytes. Every figure below is read from the file named
in brackets; the tool asserts the silver totals (10,694 development and 28,432
test references, 3,721 papers).

## 1. Silver set (`tables/silver.*`)

Sources: `runs/2026-11-08-f5b-silver/silver/silver_meta.jsonl` (part, role, year
per kept reference), `silver/strata.jsonl` (type `class`, `axes.discipline`,
`axes.form`, `axes.identifier`) and `split/manifest.json` (papers). The type is
the rule class of `citation_type_rules` (the classifier, not a hand label).

- References: 39,126 = development 10,694 + test 28,432.
- By role (references): development M 3,457, pool 7,236, both 1; test M 9,550,
  pool 18,863, both 19 (`silver.json`, `references.by_part_role`).
- Papers (`split/manifest.json`, all papers of the split): 3,721 = development
  1,098 + test 2,623. Role: development M only 347, pool only 750, both 1; test
  M only 951, pool only 1,671, both 1. 668 development and 1,599 test papers
  have at least one kept reference (the others lost all entries to the label
  rules).
- Era of the citing paper, development / test: 2000-2004 35 / 176, 2005-2009
  93 / 489, 2010-2014 498 / 969, 2015-2019 2,624 / 8,503, 2020-2024 7,444 /
  18,295 (per year: `by_year`). Roles M hold nearly all early papers: the pool
  role starts in 2015.
- Type, development / test (shares in percent): journal article 6,046 (56.5) /
  16,358 (57.5), arXiv preprint 3,101 (29.0) / 9,029 (31.8), conference paper
  873 (8.2) / 1,444 (5.1), no venue 274 / 742, book chapter 179 / 256,
  software/data/web 107 / 342, thesis 60 / 121, report 44 / 132, unpublished
  10 / 8.
- Form, development / test: titled 7,208 (67.4 %) / 17,038 (59.9 %), title-less
  journal 2,996 (28.0 %) / 9,829 (34.6 %), identifier only 405 / 1,373,
  several references merged 48 / 120, author or venue only 37 / 72. Identifier
  kind and discipline (Physics 7,326 / 22,135 of the two parts, Computer
  Science 2,717 / 4,701) are in the tables.
- The 501 N2 negatives (`strata.jsonl`, class N2) are not part of the 39,126.

## 2. Synthetic set (`tables/synthetic.*`)

Sources: `runs/2026-11-08-synthetic/{targets,fabricated,generated,profiles,
twins}/` (targets.jsonl, pool.jsonl, fabricated.jsonl, records.jsonl,
profiles.jsonl, twins/records.jsonl, twins/sources.jsonl), their READMEs and
`runs/2026-11-15-synthetic-run/real-dev-gold/labels.jsonl`. The set was
regenerated on 2026-11-15; the files read are the final ones.

- 2,000 references: 1,006 present, 994 absent; ten per paper (200 papers,
  `targets/README.md`, entry ids `synth-NNNN#bK`).
- Per type (present / absent): journal article 522 / 520, conference paper 90 /
  90, arXiv preprint 90 / 88, book chapter 76 / 74, thesis 76 / 74, report 76 /
  74, software/data/web 76 / 74. Per closeness bin: B0 503 / 497, B1 503 / 497
  (B0: closeness below 0.5, B1: 0.5 up to below 0.8; closeness is the highest
  content-word Jaccard of the title with any other work, `targets/README.md`).
- Absent titles (`fabricated.jsonl`, key `path`): 766 by the language model
  (first request 594, second request 172) and 228 by word substitution
  (fallback). B0 / B1: first 317 / 277, second 62 / 110, substitution 118 / 110.
- What an absent reference carries (`fabricated.jsonl`, `fabricated/README.md`):
  authors, year, venue and volume of another real work of the same class (the
  donor work, never the target; 994 of 994 are in `pool.jsonl` with the same
  class and no target; 905 distinct works). Pages and identifiers are new:
  of the 994, 573 have a first page, 527 a volume, 666 a venue, 837 a DOI and
  202 an arXiv id.
- Noise (`generated/records.jsonl`, `profiles/`): every string is written with
  the profile of one real string of the silver development part, a donor of
  the same class. 1,508 distinct donors, each used at most 10 times; the
  profiles were measured on 10,293 development strings (titled 7,268,
  title-less journal 3,025; `profiles/README.md`). The profiles predate the D1
  rule: 19 of the 1,508 donors (and 89 of the 10,293 profiles) are no longer
  in the F5b development part. Fields that can go missing or change
  (`applied`): title (missing 508, verbatim 821, case changed 570, formula 45,
  word edits 41, truncated 10, subtitle dropped 5), venue (dropped 211, lost
  to a macro 175, abbreviated 618, full 339, none in OpenAlex 657), year
  missing 201, volume missing 950, pages missing 893, author list cut short
  255, "et al." 179, identifier written and masked away 879. Donor era: 1,092
  up to 2022, 908 from 2023; discipline: Physics 1,342, Computer Science 544,
  Mathematics 69, others 45. Styles: IEEE 594, APS 451, title-less 270,
  title-less year-first 238, ACM 207, Harvard 124, APA 116.
- Share without a title: 508 of 2,000 (25.4 %; present 260, absent 248). By
  type: journal article 451 of 1,042 (43.3 %), report 22 of 150 (14.7 %), the
  other types 1 to 6 %.
- Twins (`twins/`): 300 references of the silver development part, drawn per
  type in the shares of the synthetic targets (journal article 156, conference
  paper 27, arXiv preprint 27, book chapter 23, report 23, thesis 22,
  software/data/web 22). Each is written again from its gold work with the
  profile of another donor of the type (286 distinct donors, never the
  reference itself). 296 have a label in the F5b development gold and are
  scored; 4 were dropped by the D1 rule (`synthetic-run/README.md`).
- Excluded targets (`targets/pool.jsonl`): 7,957 works measured, 3 without
  title words left out. Of the other 7,954, B0 3,022, B1 3,815, B2 727 and B3
  390. The 1,117 with closeness 0.8 or more are not drawn. Reason
  (`targets/README.md`): a blind audit of 100 pairs (50 B2, 50 B3; three
  language models, once, as a diagnostic) found the target and its nearest
  neighbour to be the same work in 33 of 50 B3 and 11 of 50 B2 pairs, so such a
  neighbour is a correct answer, not a distractor, and no rule separates them
  reliably. The audit counts are quoted from that README (not recomputable here);
  the highest closeness drawn is 0.7895.

### How the synthetic set is built (feeds a thesis paragraph)

1. From 7,957 OpenAlex works of seven types, measure how close each title is
   to its nearest other work; keep the works below closeness 0.8 (B0, B1).
2. Draw 2,000 targets: about 1,000 per bin, split by type; 1,006 stay in the
   index as present, 994 become absent.
3. A present reference cites its target work (1,006) with OpenAlex metadata.
4. An absent reference cites a work that does not exist (994): authors, year,
   venue and volume of another work of the same type; new pages and
   identifiers; a new title from Gemma (766) or, if that stays too close, by
   word substitution (228).
5. Every string is written with the noise of one real silver-development
   string of the same type (1,508 donors; title, authors, venue, year, volume,
   pages, LaTeX), in one of seven citation styles.
6. Identifiers are written and masked away as in the silver set (879 strings);
   508 strings (25.4 %) end up without a title.
7. Ten references form a paper (200 papers); 300 further twins re-render real
   silver-development references (296 scored) to measure the gap to real
   strings.

## 3. dev207 and test89 (`tables/dev207.*`, `tables/test89.*`)

Sources: gold source files (`data/<set>/gold/source/gold_{dev,test}_seed42
.jsonl`, unmasked `bib_entry_raw`), the stored extractions of
`runs/2026-11-08-rework4-{dev207,test89}/pipeline/<extractor>/extract/`,
`data/dev207/no-title.jsonl`.

| | dev207 (207) | test89 (89) |
|---|---|---|
| no usable title, record list | 38 (18.4 %) | none exists |
| extraction gave no title, Llama | 38 (18.4 %), the same 38 as the list | 12 (13.5 %) |
| extraction gave no title, Gemma | 41 (19.8 %) | 13 (14.6 %) |
| extraction gave no title, GROBID | 40 (19.3 %) | 18 (20.2 %) |
| rule form without title (identifier only, title-less journal) | 37 (17.9 %) | 14 (15.7 %) |

Derivation for test89: the dev207 list is, by `BuildNoTitleList.py`, the set
of references that the Llama extraction gave no title; the same rule on the
stored test89 Llama extractions gives 12. The dev207 table checks it: the
Llama no-title entries equal the list entry for entry. The Llama figure is the
like-for-like one (13.5 % against 18.4 %: 4.9 points); Gemma gives 5.2 points (14.6 % against 19.8 %); GROBID does not
separate them. Five dev207
references that merge several references or name a book are in the rule form
"several references" and not counted as title-less by the rule.

Type mix (rule class of the unmasked text), dev207 / test89: arXiv preprint 142
(68.6 %) / 64 (71.9 %), journal article 38 (18.4 %) / 19 (21.3 %), conference
paper 9 / 2, book chapter 8 / 2, no venue 4 / 1, software/data/web 3 / 1,
thesis 2 / 0, unpublished 1 / 0. Identifier kind: arXiv 176 / 77, DOI 31 / 12.
Citing years: dev207 2005 26, 2012 47, 2018 65, 2022 69; test89 2005 11, 2012
20, 2018 28, 2022 30.

Reading: test89 has about five points fewer references without a usable title
for the two extractors that read titles (Llama, Gemma), and a slightly larger
share of the two commonest types (arXiv preprint and journal article: 180
of 207, 87.0 %, against 83 of 89, 93.3 %). With 89
references, five points are four references; the difference is real in the
files but not tested for significance here. The silver set has a far larger
share of title-less references (title-less journal 32.8 % plus identifier only
4.5 % over all 39,126), so both small sets are easier in this respect.

## 4. Uses of the silver development part

The part is a paper-level split of 30 % development and 70 % test, made
by a keyed hash when the sample was drawn (`tools/dataset/README.md`, "Order of
use"). Uses found:

1. Noise profiles of the synthetic set: `FitStringProfiles.py` reads only the
   development split and stops if a labelled entry is of the test split
   (`profiles/README.md`). 10,293 profiles, 1,508 donors used.
2. The twins: 300 development references (`twins/README.md`), 296 scored
   (`synthetic-run/README.md`).
3. The acceptance-rule trade-off: the cost of a rule (correct BM25 links lost)
   is counted on the 584 BM25 links of the silver development part, 385 correct
   and 199 wrong, so that the silver test part and test89 stay unread
   (`runs/2026-11-16-acceptance-tradeoff/README.md`).
4. A first check of the chain: the production chain ran on development and
   test; development gave 70.4 % standardised version-aware accuracy against
   70.7 % on test (old labels; superseded by F5b
   with the D1 labels, `runs/2026-11-08-f5b-silver/README.md`, `chain-dev`).
5. The field mix of the synthetic type sample: 300 gold works from the
   development and test labels, gold work ids only, no reference string
   (`type-sample/README.md`). This one touches the test labels; it uses the
   works, not the strings or any score.

Why it exists although no design decision uses it: the split was made before
any results, so that one part could be looked at, measured and used for
building things (profiles, twins, rule costs) while the test part stays
unseen for the headline figures. In the end the development part feeds
the synthetic set and the acceptance trade-off, and it is a second silver
figure that agrees with the test part. No design decision of the pipeline is
recorded as resting on it.
