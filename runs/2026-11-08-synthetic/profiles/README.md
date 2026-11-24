# Donor string profiles (SYN-c), 2026-11-08

The noise profile of every real donor string of the silver **dev** split, for
rendering synthetic references. A synthetic reference copies the profile of
one donor of the same class, era and discipline (picked by keyed hash), so
the features of one real string keep their correlations. The test split is
not read: the tool stops if a labelled entry is not of the dev split.

Producer: `tools/dataset/FitStringProfiles.py` (commit and input hashes in
`manifest.json`). No request, no language model.

```
uv run --frozen python tools/dataset/FitStringProfiles.py \
    --silver runs/2026-11-04-silver-hpc/silver \
    --resolved runs/2026-11-04-silver-hpc/resolve_ids/dev \
    --sample runs/2026-11-04-silver-hpc/sample/unarxive_sample.jsonl.gz \
    --out runs/2026-11-08-synthetic/profiles
```

## Files

- `profiles.jsonl`: one row per donor with the entry id, the gold work id,
  class, form, era, discipline, citing year and the feature values. Rows
  hold features only, never text of the string.
- `summary.json`: counts, rates over all donors, rates per class × era, and
  one entry per class × era × discipline cell with its fallback level.
- `manifest.json`: commit, input and output hashes.

## Bias: every donor carries an identifier

Read this before using the profiles. The silver labels come from
identifiers (DOI, arXiv id) found in the entry, so **every donor is a string
whose original carried an identifier**. Strings without any identifier,
which are the ones the matcher really has to solve, are not represented.
Their noise may differ (for example, arXiv-only references are
over-represented, and the strings are masked versions of identifier-bearing
originals). In 6,120 donors the masking cut one span from the original, in 992
two or more, and in 3,181 none (the identifier sat only in the contained links
or arXiv ids, not in the text). The profiles therefore describe the strings
as the pipeline sees them after masking, artefacts included. They do not
describe unarXive strings in general.

## Counts

10,829 labelled dev entries. Donors: 10,293 of the forms `titled` (7,268) and
`titleless_journal` (3,025). Skipped forms: `id_only` 407, `multi_reference`
92, `author_or_venue_only` 37. Era (of the citing paper): `<=2022` 7,003,
`>=2023` 3,290. Discipline (of the citing paper): Physics 6,989, Computer
Science 2,671, Mathematics 446, others 187.

| class | donors |
|---|---|
| journal | 6,042 |
| arxiv_preprint | 2,755 |
| conference | 873 |
| no_venue | 234 |
| book_chapter | 184 |
| software_data_web | 102 |
| thesis | 58 |
| report | 38 |
| unpublished | 7 |

Cells (class × era × discipline): 74. 28 have at least 20 donors and keep their
own rates, 41 fall back to class × era, and 5 fall back to the class (report
`>=2023` Physics and Computer Science, every unpublished cell). report (38),
thesis (58) and above all unpublished (7) are thin, so their rates are noisy.

## Rates per class × era (percent)

T = title, V = venue, A = author format of the first author found (I. S =
initials before the surname, S, I. = surname then initials, full = full given
name). Year, vol and page give the share present in the string among donors
whose gold work has the value. LaTeX = any LaTeX residue. arXiv w. and empty
slot are masking artefacts.

| class | era | n | T verb | T case | T miss | T edit | T form | V full | V abbr | V drop | V macro | A I. S | A S, I. | A full | et al | year | vol | page | LaTeX | arXiv w. | empty slot |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| arxiv_preprint | <=2022 | 1772 | 38 | 44 | 10 | 6 | 2 | 1 | 33 | 30 | 0 | 66 | 12 | 19 | 7 | 73 | 63 | 49 | 3 | 35 | 0 |
| arxiv_preprint | >=2023 | 983 | 36 | 50 | 6 | 6 | 1 | 0 | 3 | 32 | 0 | 19 | 8 | 72 | 13 | 78 | 19 | 8 | 1 | 79 | 0 |
| book_chapter | <=2022 | 141 | 57 | 30 | 9 | 3 | 0 | 14 | 22 | 46 | 0 | 42 | 33 | 19 | 16 | 74 | 52 | 77 | 1 | 9 | 0 |
| book_chapter | >=2023 | 43 | 60 | 35 | 2 | 0 | 2 | 14 | 16 | 37 | 0 | 28 | 9 | 58 | 0 | 84 | 20 | 50 | 2 | 26 | 0 |
| conference | <=2022 | 505 | 41 | 50 | 6 | 2 | 1 | 32 | 32 | 16 | 0 | 31 | 20 | 47 | 3 | 93 | 71 | 91 | 1 | 1 | 0 |
| conference | >=2023 | 368 | 49 | 48 | 2 | 1 | 0 | 21 | 42 | 14 | 0 | 19 | 6 | 73 | 3 | 95 | 86 | 88 | 0 | 1 | 0 |
| journal | <=2022 | 4289 | 30 | 15 | 52 | 2 | 1 | 18 | 60 | 5 | 16 | 61 | 32 | 5 | 11 | 92 | 99 | 97 | 2 | 0 | 11 |
| journal | >=2023 | 1753 | 44 | 13 | 37 | 2 | 3 | 39 | 41 | 2 | 18 | 63 | 30 | 6 | 14 | 92 | 99 | 96 | 3 | 0 | 18 |
| no_venue | <=2022 | 162 | 55 | 22 | 19 | 2 | 1 | 42 | 32 | 10 | 10 | 60 | 28 | 6 | 10 | 81 | 88 | 81 | 2 | 0 | 10 |
| no_venue | >=2023 | 72 | 33 | 42 | 24 | 1 | 0 | 36 | 1 | 18 | 14 | 25 | 26 | 47 | 8 | 88 | 72 | 55 | 0 | 0 | 14 |
| report | <=2022 | 23 | 57 | 17 | 13 | 0 | 4 | 43 | 30 | 4 | 0 | 61 | 35 | 0 | 26 | 96 | 100 | 100 | 4 | 13 | 0 |
| report | >=2023 | 15 | 47 | 27 | 20 | 0 | 7 | 33 | 27 | 0 | 0 | 60 | 20 | 20 | 20 | 100 | 100 | 100 | 0 | 20 | 0 |
| software_data_web | <=2022 | 76 | 61 | 34 | 4 | 1 | 0 | 64 | 13 | 12 | 0 | 59 | 18 | 20 | 3 | 82 | 88 | 87 | 0 | 3 | 0 |
| software_data_web | >=2023 | 26 | 62 | 23 | 4 | 8 | 4 | 65 | 8 | 8 | 0 | 31 | 8 | 62 | 0 | 88 | 72 | 64 | 4 | 8 | 0 |
| thesis | <=2022 | 29 | 31 | 52 | 3 | 10 | 0 | 10 | 21 | 14 | 0 | 62 | 14 | 24 | 0 | 72 | 82 | 69 | 3 | 21 | 0 |
| thesis | >=2023 | 29 | 52 | 45 | 3 | 0 | 0 | 45 | 7 | 14 | 0 | 59 | 14 | 28 | 0 | 90 | 94 | 79 | 0 | 31 | 0 |
| unpublished | <=2022 | 6 | 17 | 50 | 17 | 17 | 0 | 0 | 50 | 17 | 0 | 83 | 0 | 17 | 17 | 67 | 50 | 50 | 0 | 0 | 0 |
| unpublished | >=2023 | 1 | 0 | 100 | 0 | 0 | 0 | 100 | 0 | 0 | 0 | 100 | 0 | 0 | 0 | 100 | - | 100 | 0 | 0 | 0 |
| all | all | 10293 | 37 | 27 | 31 | 3 | 1 | 19 | 42 | 13 | 10 | 55 | 24 | 20 | 10 | 87 | 91 | 86 | 2 | 14 | 8 |

The venue shares that the table leaves out are `no_gold` (the gold work has
no venue; 16 percent overall, 36 and 64 percent for arxiv_preprint). Title
truncated 0.4 percent and subtitle dropped 0.1 percent overall. Any title typo
1.2 percent of the found titles, mean typo rate 0.03 percent of the title
letters. On average 90 percent of the gold authors are found by surname.
`summary.json` has all rates, including the other artefacts (`preprint_word`
14 percent, `url_word` 3, `doi_word` 2, `trailing_colon` 0.7, `archive_prefix`
0.4, `available_at` 0.25) and the share with a formula placeholder (0.3).

## What was measured, and how

Every feature is measured on the masked string against the gold work of the
resolved identifiers. A word is a run of letters and digits, compared after
`fold_text` (case, accents, Greek letters). A formula placeholder
(`{{formula:<uuid>}}`) is blanked out before the words are taken.

- **Title.** `difflib` matches the gold title words against the string words.
  Matched runs at most 4 words apart form a span, the span with the most
  matched words wins, and it grows over typo words at its ends. Missing if
  the span covers less than half the gold words (or fewer than 2). Verbatim =
  same words with the same case; case changed = same folded words; subtitle
  dropped = a leading part of the gold words that ends where the gold title
  has `:`, ` - `, `. `, `? ` or `! `; truncated = any other leading part;
  formula = the span holds a formula placeholder or LaTeX; word edits =
  anything else (`title_word_edits` counts the edited words). Typo rate =
  character edits in word pairs at distance at most a third of the longer word
  (both at least 3 letters), over the letters of the gold title.
- **Authors.** The last word of each gold surname (skipping Jr, Roman
  numerals and stray single letters) is searched in gold order, before the
  title span. `authors_listed` is the number found, `authors_gold` the gold
  count. `et_al` is set by "et al." or "and others". The format is read at the
  first surname found (hyphenated parts and particles such as "van der" are
  included): full given name before it, initials before it (with or without
  full stops), initials after it, a full given name after a comma, the
  surname alone before "et al.", a comma or a year, or other.
- **Venue.** Only the words outside the title span are searched, without the
  words that abbreviations drop (of, the, and, ...). Full = all venue words in
  a row, in any order. Abbreviated = two or more words in a row that are
  prefixes of the leading venue words (Phys. Rev. Lett.), the first venue word
  alone right before the volume (Physica A 412), or a word with two or more
  capitals built from the leading venue words (ApJ, MNRAS, JHEP). Lost to a
  macro = none of these, but volume and first page are present and the volume
  follows an empty slot (`1999, , 513, 805`) or the year directly
  (`: 2013, 57, 594`). Dropped = the rest. No gold = the gold work has no
  venue.
- **Year, volume, pages.** Present if the lookup form
  (`normalise_biblio_token`) is a word of the string; a series letter glued to
  the volume (`D58`) counts, a letter after the year (`2011b`) too. `None`
  when the gold work has no value.
- **LaTeX residue.** The number of LaTeX commands, `^{` or `_{`, and dollar
  signs; `formula_placeholders` counts the placeholders.
- **Masking.** `cuts` is the number of spans that the masking of the silver
  set cut from the original string of the sample (identifier rules, then the
  residue scrub), and `cut_kinds` the names of the rules that matched.
  `artefacts` are the patterns that match the masked string: `arxiv_word`,
  `preprint_word`, `url_word`, `doi_word`, `archive_prefix` (`astro-ph:`),
  `available_at`, `empty_slot` (`, ,`) and `trailing_colon`. The renderer can
  reproduce them or deliberately leave them out.
- **Class, form, era, discipline** come from `silver/strata.jsonl` (the axes
  of the entry classification). The era and the discipline are those of the
  citing paper, as in the silver strata. `citing_year` is the year of the
  citing paper from `silver_meta.jsonl`.
- **Fallback.** A class × era × discipline cell with fewer than 20 donors
  takes the rates of its class × era, and if that has fewer than 20, of its
  class. `summary.json` records the level, the donors in the cell and the
  donors used.

## Known limits of the alignment

- About 1 percent of silver labels are wrong (silver label check). In
  such a case the string does not fit its gold work: the title is "missing"
  and the venue "dropped" although the string has both.
- The form `titled` is a classification. Some titled donors have no title in
  the string (their status is "missing", which is correct for the string).
- A surname spelt differently from OpenAlex (transliteration, Cyrillic gold
  name) is not found, so `authors_listed` is a lower bound. A first author
  whose given name equals the surname (Chen Chen) can get the format "other".
- A title whose last gold word differs (matter against chaos) counts as
  truncated rather than as word edits, because the span ends at the last
  matched word.
