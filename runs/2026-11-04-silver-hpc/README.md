# Silver-set HPC sample, 2026-11-04

Stage H1: ingest of the HPC export. The export is staging-only: the identity
test failed, so the corpus was skipped and every paper comes from the staging
files. Producer: `tools/dataset/ExportUnarxiveSample.py`, script version 4
(X16, month-based corpus file resolution). Seed 42.

## Files

- `sample/unarxive_sample.jsonl.gz`: 3,721 papers, 143,976 bib entries,
  sha256 `abd0e2722ceb8fc308ef8be62fb1225b7348cd4178827e08baf3a95e02560a7c`
  (verified against the manifest before ingest). Copied unchanged.
- `sample/unarxive_sample.jsonl.gz.manifest.json`: committed unchanged.
  Scrubbing (hostnames, user names, absolute paths) was planned, but the
  manifest holds none of them: no key contained a path, host or user name, and
  a grep for home, scratch, lustre and work path prefixes, `@` and cluster names
  found nothing. Scrubbed keys: none. (File names in `staging.files` are bare
  `arXiv_src_*.jsonl`.) The six `/home/` hits inside the sample are URLs of
  cited web pages, not local paths.
- `check_sample.py`, `checks.txt`: sanity checks and their output.
- `weights.tsv`: weights per (role, year).

## Frame decision

Frame: the id-years 2000-2024 of the pre-matching input of the 2024 build
(unarXive 2022 plus 2024 reparse), 25 strata. Sample M (main) holds 1,300
papers: 1,299 in 2000-2024 plus one 1998 paper, which falls in the excluded
stratum (the staging files hold 3,022 papers of 1998 and none of 1991-97 or
1999; 1998 is out of the frame and not weighted). Pool: 2,423
papers, years 2015-2024 (up to 250 per year). 2018 covers January to October
only (staging has 91,008 of the 121,882 frame papers; see weights). The
identity test compared staging with the released corpus on 150 papers (50 in
each of 2000-01, 2015-01, 2022-01): 33, 29 and 27 identical, so 34 to 46
percent mismatch per month. The release is therefore cited for counts only,
not as a source of paper content.

## Checks (all pass; see `checks.txt`)

- Paper count 3,721 and bib entry count 143,976 equal the manifest; paper
  ids unique.
- Written count per (year, role) equals the manifest for all 44 strata.
- Every `bib_entries` entry has no `ids` (0 of 143,976).
- None of the 631 ids of `tools/dataset/export_excluded_ids.txt` is present.
- `parse`, `source` and `weights` exist on every paper (parse:
  unarxive2022 2,969, unarxive2024_reparse 752; source: staging 3,721).
- Year from `month` equals the id year for every paper; the `year` field
  equals it too.
- Paper weights equal the manifest stratum weights.
- M is 1,300 (1,299 in 2000-2024) and pool is 2,423.

## Weights (`weights.tsv`)

Design weight (a record of the sampling only; the real mix of the results
below does not use it), every year and role: eligible papers present in staging over
written papers. Staging papers per year come from the manifest; the ids of
`export_excluded_ids.txt` are subtracted by id year (2018: only months 1801 to
1810, 76 ids). This assumes every excluded id of those months is present in
staging; the manifest does not record that. `poststrat_frame_weight` (manifest value,
eligible frame papers over written; it assumes that frame papers missing from staging are exchangeable with the present ones) is kept as a second column, with the
per-year gap `frame_eligible - staging_eligible`.

Gap per year (M, 2000-2024): 20 to 207 papers in 2000-2017 (733 in 2015), 260
in 2019, 568 in 2020, 1,143 in 2021, 1,360 in 2022, 0 in 2023 and 2024. These
are frame papers without a staging record (likely 2024-reparse-only papers).
The shortfall of written papers below target is therefore a staging
coverage effect, not a sampling flaw: the written papers are a random sample
of the staged papers.

2018: staging stops at `arXiv_src_1810_008`; all 57 M papers (and 182 pool
papers) have ids 1801 to 1810 (largest 1810.02880). The gap of 30,860 is the
missing November and December plus the usual gap. The shortfall cause is the
truncated staging input, not the 90 exclusions. Design weight for M is
90,932 / 57 = 1,595.30 (pool 499.63): it represents January to October. The
post-stratified weight 121,792 / 57 = 2,136.70 (pool 669.19, the manifest value)
represents the full year and assumes that November and December papers are
exchangeable with January to October papers; label it so wherever used. The
manifest weight therefore overstates the 2018 design weight by about 34
percent (2,136.70 against 1,595.30).

1998: staging holds only 9801 and 9802 (3,022 papers); excluded stratum, one
paper written.

Kish design effect for M, 2000-2024 (n = 1,299): 1.001 with the staging design
weights (effective n about 1,298), 1.004 with the frame weights. Both are
close to 1 because the strata are nearly proportional; only 2018 differs
noticeably.

Exchangeability assumption for the other gap years: the post-stratified
weights of 2019 to 2022 (gaps 260, 568, 1,143 and 1,360 papers) rest on the
same assumption as the 2018 weight. The frame papers without a staging record,
likely papers present only in the 2024 reparse, are assumed to be
exchangeable with the staged papers of the same year. The gaps are far
smaller relative to the year than in 2018, so the effect on the weights is
small, but the assumption is not checked and applies to every figure that
uses the frame weights.

## H5b: judge verdicts merged (2026-11-04)

Three blind judges (A5, B5, C5) answered `judges/hand288` and
`judges/silvercheck100`; details, tables and the disputed items are in
`judges/summary.md`. Hand stratum: 252 of 288 unanimous, kept 164 positives
and 84 verified negatives (`hand/merged`), Fleiss' kappa 0.901 (categories
0.828). `chain-hand/run.sh prepare` rebuilt the input from the merge; all 248
entries replay from the answer store (0 misses). Silver label check: 1 of 100
labels wrong by the majority (1.0 %, Wilson 95 % CI 0.2 to 5.4 %), 6 %
version-of, 3 % unsure.


## Results (2026-11-05)

Frame: the 2000-2024 papers of the 2024-build input (see Frame decision);
every figure below is about that frame. The real mix of the standardisation
uses the post-stratified frame weights of the manifest (2018: 2,136.7 per
paper), not the design weights. This assumes that frame papers missing from
staging are exchangeable with the staged ones, in particular the papers of
November and December 2018 with those of January to October. The production
chain (exact_title, title_bm25, biblio; Gemma extractor) was run on the silver
test split and the silver dev split with identifiers off. `evaluation/RunStrata.py`
and `SummarizeStrata.py` produce `evaluation/strata-summary.md`, which holds all
tables and intervals.

**Headline.** Standardised version-aware accuracy on silver test is 70.7 %
(<=2022: 68.8 [66.9, 70.7]; >=2023: 77.9 [75.8, 80.3]; class x form x era
cells combined with the era shares of the real mix). Dev replicates it with
70.4 %. The unweighted raw accuracy is 67.8 (test) and 72.0 (dev); coverage of
the standardisation is 99.2 % and 98.9 %.

Sensitivity to the era split (test, recomputed from the stored decisions): with
the bins 2000-2014, 2015-2022 and 2023+ the cell-standardised accuracies are
51.1, 74.5 and 77.9 and the combined figure is 69.2. The silver <=2022 set holds
only 8.3 % entries of 2000-2014 (1,725 of 20,696), against 34.4 % of the real
<=2022 weight, so the early years are carried by few papers and the two-era
figure rests on the 2015-2022 cells. Per-year rows in the summary are shown
only for years with at least 20 citing papers and are descriptive only.

**Judged stratum** (`chain-hand`, 164 judge-verified positives, 84
judge-verified negatives). Per flag, version-aware accuracy (Wilson 95 %):
old_style 58.8 [47.8, 68.9] (n 80), book_chapter 51.7 [34.4, 68.6] (29),
thesis 88.9 [67.2, 96.9] (16 of 18), report 84.6 [57.8, 95.7] (11 of 13),
web 73.3 [48.0, 89.1] (11 of 15), negative_cue 77.8 [45.3, 93.7] (7 of 9).
Pooled over the quota sample (the flags are quota strata, not the real mix),
the version accuracy is 65.2 % (bootstrap 57.4 to 72.9) and the link rate on
positives is 78.0 %. The quota pooling is not a population figure.

**Judged false links.** On the 84 judge-verified absent works the chain links a
wrong record in 37 (44 %, Wilson 33.9 to 54.7). Split by form: references with
a title 29 of 41 (71 %, Wilson 55.5 to 82.4); author or venue only 6 of 37
(16 %, Wilson 7.7 to 31.1); the six title-less journal entries 2 of 6. These
are rates on the judged negatives of the quota sample and never a population
precision.

**Silver N2: cue-entry link rate, unverified.** The silver N2 entries (test 234
of 339, dev 112 of 162, both 69 %) were built from a negative cue only, with no
check that the cited work is absent from OpenAlex. The 69 % is a cue-entry link
rate, not a false-link rate, and must not be reported as one. It is a form-mix
artefact: in test, 228 of 245 N2 entries with a title are linked, against 6 of
94 without (dev: 109 of 117 against 3 of 45; form by `classify_form`). The
judged 44 % above is the false-link figure.

**Title-less journal cell.** The journal x title-less cell scores 40.6 %
(test, 9,138 entries). Of its 5,359 abstentions, 2,292 (43 %) have an empty
venue slot from the extractor (a macro loss); the other 3,067 are matcher
abstentions with a venue present (dev: 1,022 of 1,746, 59 %). The extracted
title is empty in all of them, by definition of the form.

**Plausibility.** In every step resolved + abstained + error equals the
entries that entered it, with no errors. Test: exact_title 29,196 = 15,260 +
13,936 + 0, title_bm25 13,936 = 2,162 + 11,774 + 0, biblio 11,774 = 4,138 +
7,636 + 0. Dev: 10,991 = 6,860 + 4,131 + 0, 4,131 = 626 + 3,505 + 0, 3,505 =
1,134 + 2,371 + 0. The gap to the POC silver figure (76.2 class-only, 80.8
class x form) is the class mix, not a defect: the POC real mix has 13.0 %
title-less entries against 32.6 % here, and those score about 41 % in both
sets. The cross-application check confirms it: HPC cell accuracies at the POC
mix give 81.5, POC cell accuracies at the HPC mix give 70.5. Dev 2014 (7.0 %
version accuracy over 301 entries) is dominated by one paper, 1404.0670 (267
of those entries). Silver label check: 1 of 100 labels wrong by the majority.

### Thesis wording *(superseded by `runs/2026-11-08-f5b-silver/`, `runs/2026-11-08-f5c-silver/`, and `runs/2026-11-18-silver-m-only/` for the final thesis numbers)*

Two sentences are allowed in the thesis:

- A: "On identifier-stripped references of arXiv papers 2000-2024 whose cited
  work is in OpenAlex, the chain links 70.7 % correctly (version-aware; 68.8 %
  for citing papers up to 2022, 77.9 % from 2023), standardised to the measured
  class x form mix; 1 of 100 checked labels was wrong."
- B: "On judge-verified absent works it links a wrong record in 44 % (37 of 84);
  71 % when the reference carries a title."

The POC comparison stays in this record only.
