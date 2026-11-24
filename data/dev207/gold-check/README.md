# Manual check of 30 dev207 gold labels

The dev207 gold set was built automatically: every gold reference carried a
DOI or arXiv id, and the gold work was found through it and checked by
surname, title overlap and year. This sheet lets a human verify a random
sample of 30 of the 207 labels by hand, to measure how reliable that
automatic construction is.

## Files

- `gold-check-sheet.csv`: the sheet. UTF-8 with byte-order mark, comma
  separated, so that a spreadsheet opens it directly.
- Regenerate it from the repository root (the output is byte-identical on
  every run):

      uv run --frozen python tools/provenance/BuildGoldCheckSheet.py \
          --gold data/dev207/gold/source/gold_dev_seed42.jsonl \
          --labels data/dev207/gold/labels.jsonl \
          --corrections data/dev207/gold/source/dev_corrections.jsonl \
          --out data/dev207/gold-check/gold-check-sheet.csv

  Do not regenerate after filling in the sheet; save the filled copy under a
  different name.

## How the sample was drawn

- Population: the 207 entries of `data/dev207/gold/labels.jsonl`. The
  held-out set is not used.
- Seed: 42 (`random.Random(42)`).
- Strata: year of the citing paper times the way the gold target was found
  (`arxiv` or `doi`), 7 non-empty cells. The 30 draws are shared
  proportionally to the cell sizes (largest remainder), then drawn without
  replacement inside each cell. The sheet order is shuffled, so the row order
  does not reveal the stratum.
- Draws per stratum: 2005/arxiv 4, 2012/arxiv 6, 2018/arxiv 8, 2018/doi 2,
  2022/arxiv 7, 2022/doi 3 (2012/doi has no draw). The `stratum` column
  repeats this per row.
- Metadata of the gold work comes from the gold source file. The one dev
  correction (paper 1809.10617) is applied, as in `labels.jsonl`.

## Columns

Given: `row`, `entry_id` (`paper_id#bib_key`), `stratum`, `reference_raw`
(the reference text as in the paper, with identifiers still in it), then the
gold work: `gold_openalex_id`, `gold_title`, `gold_authors`, `gold_year`,
`gold_venue`, `gold_doi`, `gold_openalex_url`.

To fill in: `verdict`, `correct_openalex_id`, `note`.

The sheet shows no pipeline output.

## How to fill it in

For each row, compare the reference with the gold work (open the OpenAlex URL
if the fields are not enough) and enter one verdict:

- `correct`: the gold work is the cited work itself.
- `version-of`: the gold work is not the exact record the reference points to,
  but is another version of the same work, so the scoring would count it as
  right (the version-class rule of the evaluation: same work, for example the
  preprint of a journal article, the conference version of a journal article,
  a duplicate record, or a retitled version). Put the better record in
  `correct_openalex_id` if you know it.
- `wrong`: the gold work is a different work than the one cited. Enter the
  OpenAlex id of the right work in `correct_openalex_id` if you can find it.
- `unsure`: you cannot decide; say why in `note`.

`note` is free text for anything else (for example a reference that is too
garbled to read, or a book against one of its chapters).

## Result (filled 2026-10-13)

The author checked all 30 rows. The filled sheet is
`gold-check-filled.csv`; the empty sheet stays unchanged.

| verdict | rows | count |
|---|---|---|
| `correct` | the other 26 | 26 |
| `version-of` | 3, 14, 19, 25 | 4 |
| `wrong` | none | 0 |
| `unsure` | none | 0 |

- Version-aware gold (`version-of` counts as right, as in the evaluation):
  0 wrong of 30, Wilson 95% interval for the error rate 0.0% to 11.4%.
- Strict exact-record agreement (only `correct` counts): 26 of 30 = 86.7%,
  Wilson 95% interval 70.3% to 94.7%. The same four rows make up the
  4 of 30 = 13.3% disagreement (interval 5.3% to 29.7%).
- The intervals are for the 30-row sample, not a count over all 207 labels.
  The sample is stratified (see above), so they are approximate for the
  whole set.

### What `version-of` means for scoring

In all four rows the gold work is the arXiv or preprint record, while the
reference cites the journal or proceedings version and gives the arXiv id
as well. The gold work is therefore a true version of the cited work.
Version-aware scoring (a prediction in the identity bucket of the gold work
or of a member of its version class is correct) counts a prediction of
either record as correct. Strict scoring (identity bucket of the gold work
only) is stricter whenever the two records sit in different buckets.

Check against `data/dev207/gold/version_classes.jsonl` and
`data/dev207/corpus/buckets.jsonl`:

| row | gold work | journal or published work | version class | identity bucket |
|---|---|---|---|---|
| 3 | W2758471268 | W2993538439 (Algebraic Combinatorics) | same class | different buckets |
| 14 | W2149937451 | none in the corpus | class holds the gold work only | single bucket |
| 19 | W6929172801 | W2059823455 (Phys. Rev. Lett.) | same class | same bucket |
| 25 | W6891950266 | W2084137398 (Mod. Phys. Lett. A) | same class | same bucket |

So three of the four entries (3, 19, 25) already sit in the same version
class as the published work, and rows 19 and 25 even share the identity
bucket, so strict scoring counts either record as right there. Only row 3
differs between strict and version-aware scoring. Row 14 has no other record
in the corpus: the proceedings contribution is not a separate OpenAlex work
in the corpus, so the preprint record is the only matching target and both
scoring modes treat it alike. The class of row 14 needs no change. For
row 19 the reviewer's `correct_openalex_id` W2059823455 is a member of the
class and of the bucket of the gold work; no label is changed.
