# Preliminary error audit of released unarXive links

The inputs of the error audit of the released unarXive links in 664
bibliography entries of 24 papers (seed 42, 12 strata, two papers per
stratum). The files were made between 2026-09-16 and 2026-09-24 and are copied
unchanged from the audit data of the study. They hold bibliography strings of
arXiv papers, OpenAlex identifiers and the similarity values of the audit; they
hold no credentials, addresses or user text beyond the references.

| File | Rows | Content |
|---|---|---|
| `audit_working_2022provisional.jsonl` | 664 | every entry, with `pipeline_outcome` resolved (329) or unresolved (335) |
| `audit_evidence_2022provisional.jsonl` | 664 | the released link compared with the extracted citation (`pipeline_title_similarity`, `pipeline_author_match`) |
| `audit_identifier_resolution_2022provisional.jsonl` | 97 | entries with an identifier in the raw string; the 38 with `unresolved` in `review_reasons` are the unresolved entries with an identifier (`id_vs_citation_title_similarity`, `id_vs_citation_author_match`) |
| `audit_metadata_recovery_2022provisional.jsonl` | 189 | unresolved entries with good metadata and the best candidate of a title search (`best_candidate_title_similarity`, `best_candidate_author_match`) |

## The rule

A link or candidate is **correct** if the title similarity is at least 0.8 and
the author match is true, **incorrect** if the similarity is below 0.4 and
there is no author match, and **uncertain** otherwise (also if the similarity
is missing). The 108 unresolved entries with neither an identifier nor
usable metadata have no title to compare and count as uncertain.

## Result

| Group | Correct | Incorrect | Uncertain | Total |
|---|---:|---:|---:|---:|
| Resolved (released links) | 277 | 4 | 48 | 329 |
| Unresolved, identifier present | 21 | 0 | 17 | 38 |
| Unresolved, metadata recovery | 112 | 4 | 73 | 189 |
| Unresolved, no title | 0 | 0 | 108 | 108 |
| Unresolved, all | 133 | 4 | 198 | 335 |

Recompute and draw:

    .venv/bin/python tools/plots/PlotThesis.py audit \
      --record runs/2026-09-24-preliminary-error-audit --out audit.pdf

## Note on the 108 title-less references

The 108 references judged "insufficient for title-based matching" all lack an
extracted citation title. 104 of them are physics-style citations that name
authors, journal and year but not the article; the other 4 are body-text
fragments that leaked into the bibliography as parsing artifacts. Most of the
108 still carry other usable bibliographic information such as authors,
journal, year and often volume and page.
