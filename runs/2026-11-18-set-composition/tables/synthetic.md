# synthetic

## targets

- total: 2000

- present: 1006

- absent: 994

### by_type

| | present | absent |
|---|---:|---:|
| journal article | 522 | 520 |
| arXiv preprint | 90 | 88 |
| thesis | 76 | 74 |
| software/data/web | 76 | 74 |
| book chapter | 76 | 74 |
| conference paper | 90 | 90 |
| report | 76 | 74 |

### by_bin

| | present | absent |
|---|---:|---:|
| B1 | 503 | 497 |
| B0 | 503 | 497 |

## absent_titles

- slots: 994

### by_path

- second_prompt: 172
- first_prompt: 594
- fallback: 228

- language_model: 766

- word_substitution: 228

### by_bin_and_path

- B0/fallback: 118
- B0/first_prompt: 317
- B0/second_prompt: 62
- B1/fallback: 110
- B1/first_prompt: 277
- B1/second_prompt: 110

## absent_other_fields

- donor_differs_from_seed: 994
- donor_in_pool_same_class_not_a_target: 994
- distinct_donor_works: 905
- with_year: 994
- with_venue: 666
- with_volume: 527
- with_first_page: 573
- with_doi: 837
- with_arxiv_id: 202

## noise

- strings: 2000

- distinct_donors: 1508

- donors_used_at_most: 10

- donors_in_silver_dev_now: 1489

- donors_dropped_by_d1_since: 19

- profiles_total: 10293

### profiles_by_form

- titled: 7268
- titleless_journal: 3025

- profiles_not_in_silver_dev_now: 89

### donor_era

- <=2022: 1092
- >=2023: 908

### donor_discipline

- Computer Science: 544
- Economics: 3
- Electrical Engineering and Systems Science: 11
- Mathematics: 69
- Physics: 1342
- Quantitative Biology: 8
- Statistics: 23

### styles

- acm: 207
- apa: 116
- aps: 451
- harvard: 124
- ieee: 594
- titleless: 270
- titleless_year_first: 238

### applied_title

- case_changed: 570
- formula: 45
- missing: 508
- subtitle_dropped: 5
- truncated: 10
- verbatim: 821
- word_edits: 41

### applied_venue

- abbreviated: 618
- dropped: 211
- full: 339
- macro_lost: 175
- no_gold: 657

- year_missing: 201

- volume_missing: 950

- pages_missing: 893

- authors_cut_short: 255

- et_al: 179

- identifier_written_and_masked: 879

## without_title

- count: 508

- share: 0.254

### by_presence

- absent: 248
- present: 260

### by_type

| | missing | of | share |
|---|---:|---:|---:|
| arXiv preprint | 10 | 178 | 0.0562 |
| book chapter | 9 | 150 | 0.06 |
| conference paper | 9 | 180 | 0.05 |
| journal article | 451 | 1042 | 0.4328 |
| report | 22 | 150 | 0.1467 |
| software/data/web | 2 | 150 | 0.0133 |
| thesis | 5 | 150 | 0.0333 |

## twins

- built: 300

### by_type

- arXiv preprint: 27
- book chapter: 23
- conference paper: 27
- journal article: 156
- report: 23
- software/data/web: 22
- thesis: 22

- sources_with_a_dev_profile: 300

- sources_in_silver_dev_now: 296

- distinct_sources: 300

- distinct_donors: 286

- donor_equals_source: 0

- scored_with_a_real_label: 296

## excluded_targets

- pool_works: 7957

- pool_works_with_title_words: 7954

### by_bin

- B0: 3022
- B1: 3815
- B2: 727
- B3: 390

- excluded_closeness_at_least_0_8: 1117

- without_title_words: 3

### by_type_and_bin

| | B1 | B0 | B2 | B3 |
|---|---:|---:|---:|---:|
| journal article | 1979 | 1795 | 238 | 155 |
| conference paper | 370 | 278 | 51 | 27 |
| arXiv preprint | 326 | 260 | 45 | 30 |
| book chapter | 297 | 99 | 168 | 45 |
| thesis | 302 | 231 | 62 | 15 |
| report | 293 | 166 | 98 | 53 |
| software/data/web | 248 | 193 | 65 | 65 |

- highest_selected_closeness: 0.7895
