# Mini fixture of the pipeline golden tests

A corpus of 30 works and 16 bibliography entries in two chunks, small enough to
read. The golden tests run the stage scripts over it (see `tests/golden.py`) and
compare every stage's decision for every entry with `expected/`.

## Files

- `works.jsonl`: the corpus, one `Work` per line (bare DOIs in lower
  case, as the OpenAlex data reader requires). W1 to W15 are the cited works, W16 to
  W30 distractors that share words with them.
- `in/2018/c0.jsonl`, `in/2022/c1.jsonl`: unarXive chunks. They hold a paper
  without `bib_entries`, one with `{}`, an old-style paper id
  (`astro-ph_0601001`), a stale `ids` dictionary with an extra key (E07), a
  non-ASCII letter (E13) and an astral character (E16). Chunk lines are
  ASCII-escaped like unarXive's.
- `answers.jsonl`: what the language model answers for each raw text. The test
  builds the cache in a temporary directory with the real cache key, so a change
  of the prompt does not touch this file.
- `config.yaml`: the settings shared by all variants (`top_k: 3`,
  `max_error_ratio: 0.25`). The test adds the extract section and the retrieval
  variant.
- `expected/<variant>.digest.jsonl`: one line per entry with the outcome of every
  stage (resolved work, extraction, retrieval top candidates with scores, decision,
  exported ids). Scores are compared with a relative tolerance of 1e-6.
- `expected/out/<variant>/<year>/<chunk>.jsonl`: the output chunk files of the
  default variant (`title_bm25`), compared byte for byte.

An entry's bibliography key is the SHA-1 of its tag ("E01") in hex, so the
entries can be found in the chunk files by that key.

## Entries

| tag | situation | expected outcome |
|---|---|---|
| E01 | DOI in a contained link (https://doi.org/, mixed case) | resolved to W1 by identifier; no extraction, no retrieval |
| E02 | contained arXiv id with prefix and version | resolved to W2 through the DataCite form of the id |
| E03 | raw DOI directly before a comma | resolved to W3 from the raw text |
| E04 | DOI held by twin works W4 and W5 | identifier is ambiguous, so unresolved; linked by title to W4 in every variant except `biblio` |
| E05 | clean title | W6 in every variant except `biblio` |
| E06 | journal W8 and arXiv preprint W7 with the same title (a score tie) | published version W8 wins although W7 has the smaller id; `title_bm25` and `exact_title` agree |
| E07 | extracted title lacks the end of the real title (word overlap 0.67) | `title_bm25` links W9 (the title is not checked) and `exact_title` finds no work |
| E08 | author gate: the raw text has Eriksen, the work has Eriksson | every variant except `biblio` links W11 |
| E09 | no work with these words | no candidates, NO_MATCH |
| E10 | the model answers a placeholder title (Unknown) | extraction NO_RESULT, retrieval skipped, NO_MATCH |
| E11 | the cached model reply is not JSON | extraction ERROR, decision ERROR (within max_error_ratio, the chain goes on) |
| E12 | garbled title (OCR noise), right author, year and venue | title search finds nothing (NO_MATCH) |
| E13 | one-word title Aether; the work is titled with the letter Æ (U+00C6, Aether) | the fold turns Æ into ae, so BM25 and the exact title both find W13 and link it |
| E14 | same raw text as E05, in another paper | shares E05's cached answer; same result as E05 |
| E15 | masked formula placeholder inside the extracted title | `title_bm25` links W14, `exact_title` finds no work (placeholder words differ) |
| E16 | work with PubMed and PMC ids, non-ASCII astral character in the raw text | W15 in every variant except `biblio`; export writes the pubmed and pmc URL forms |

## Variants

`title_bm25`; `exact_title`;
`biblio`, whose entries have no volume and page and are all skipped; and `title_bm25` with the identifier shortcut switched off (E01 to E03 then go
through extraction and retrieval).
