# 2026-11-08 final silver evaluation (F5b)

Purpose: the final silver set and label-check filtering. The silver set of
`runs/2026-11-04-silver-hpc` is rebuilt with the D1 rule, and the stored
decisions of `runs/2026-11-08-rework4-silver` (RW4-M, Gemma production chain,
final pipeline code) are scored against it with the bucket sidecar, the version
groups and the era headline over the three bins 2000-2014, 2015-2022 and
2023+. Code: final pipeline implementation.

No extraction and no model call: the D1 rule only drops entries, and
`MakeGold.py` checks that every kept positive is in the RW4-M run with the
same masked reference and the same label (0 cache misses, 0 new positives,
0 changed labels).

## D1 rule

`BuildSilverSet.py --index` now drops an entry whose identifiers, other than
the DOI or arXiv id of the gold record itself, name records outside the gold
work's version class (`ids_different_works`, 462) or are not in the index
(`ids_unresolved`, 99). Version classes are built from the gold record's own
identifiers only; identifiers of the citing strings no longer widen a class.
Effect on the set (`silver/manifest.json`, `silver-build.log`):

- positives 39,686 -> 39,126: test 28,857 -> 28,432 (-425), dev 10,829 ->
  10,694 (-135); residue rejections 10 -> 9 (one entry is now dropped by D1
  first);
- version classes 35,974 -> 35,482 works, with versions 2,646 -> 2,190; 48
  classes of kept gold works became narrower;
- strata rows of the kept entries, labels and the 501 N2 cue negatives are
  unchanged.

RW4-M decisions of the dropped entries: test 178 named the old gold work, 76
another work, 171 no link; dev 66, 21, 48. The set slightly under-represents
preprint and journal pairs whose records share no identifier (see
`tools/dataset/README.md`).

## Files and commands

From the repository root, with `INDEX_CACHE` set to the index cache directory
(`<openalex-root>/index-cache`; the index is only read):

- `run.sh silver`: regenerates the frozen split (seed 42; `split/manifest.json`
  equals the old one), builds `silver/` with the arguments of the old record,
  and runs `MakeGold.py test` and `MakeGold.py dev` (gold, strata, entry years
  and the RW4-M rows of the kept positives, in `chain-<split>/`).
- `run.sh evaluate <split>`: duplicate classes, `ExtendCorpus.py --from-index`,
  `BuildIdentityBuckets.py --out-version-groups` (sidecar
  `buckets.jsonl.meta.json`), `Evaluate.py`, `EvaluateRecall.py` and
  `EvaluateStrata.py --joint-entries --entry-years` into
  `chain-<split>/evaluation/`. The real mix is `classify/M` of the old record
  (role M, design weights, 1998 excluded); the N2 chunks are those of RW4-M.
- `run.sh baseline <split>`: the RW4-M scoring (old labels, buckets and
  groups) with the three-bin headline, into `baseline-<split>/`, so that the
  change of the bins and the change of the labels can be told apart.
- `Compare.py` writes `comparison.txt`.

Regenerable inputs (split, masked silver papers, filtered rows, extended
corpus) are not committed; see `.gitignore`.

## Result (`comparison.txt`, `chain-<split>/evaluation/strata-chain.txt`)

Headline, silver test, standardised over class x form cells within the three
era bins, the bins weighted by their real share (0.272, 0.517, 0.210), in
percent with bootstrap 95 % interval:

| figure | RW4-M (2 eras) | old labels, 3 bins | F5b |
|---|---|---|---|
| version-aware | 71.30 | 70.27 | 70.44 [68.35, 72.34] |
| strict | 70.93 | 69.69 | 69.93 [67.86, 71.81] |

Per era bin (test, cell figure, version-aware / strict): 2000-2014 56.05 /
55.00 (n 1,634), 2015-2022 74.94 / 74.57 (n 18,690), 2023+ 78.04 / 77.88
(n 8,108). The era bins cost about 1.0 points against the two-era figure,
because the early bin carries 27 % of the real weight and scores 56 %; the
D1 labels add 0.2 points (0.6 in the early bin).

Per class (test, version-aware / strict, n): journal 64.64 / 64.37 (16,358),
arxiv_preprint 71.88 / 71.21 (9,029), conference 81.86 / 81.65 (1,444),
no_venue 72.10 / 71.70 (742), software_data_web 89.18 / 89.18 (342),
book_chapter 65.62 / 65.62 (256), report 78.03 / 77.27 (132), thesis 84.30 /
82.64 (121), unpublished 50.00 / 50.00 (8, no interval).

Other test figures: plain unweighted accuracy (`metrics-chain.json`) 68.34
-> 68.45 % version-aware and 67.90 -> 68.05 % strict; cell figure
without era bins 71.15 / 70.83; N2 cue entries linked 234 of 339, unchanged
(a cue-entry link rate, not a false-link rate).

Dev replicates the bins of 2015-2022 (76.17) and 2023+ (79.48), but its early
bin scores 35.13 (n 626), dominated by one paper (1404.0670, see the old
record), so the dev headline is 65.68 [62.47, 74.44] version-aware and 65.38
strict; the wide interval comes from the same paper. Dev is a replication
check, not the headline.

Bootstrap note: in 1,998 of 2,000 test draws (all dev draws) at least one
sparse cell was empty and kept its full-sample rate (fixed estimand, E3).
