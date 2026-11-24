# Gold-set quality check (record)

`gold_target_qc_assessment_2022provisional.jsonl` is the quality check of the 360
references sampled for the gold set (12 strata of year and category, seed 42,
2022 layout of unarXive). Each row holds the reference, the identifier
candidates found in it, the OpenAlex target they resolve to, and a QC label.
It was produced before this repository existed and is copied here unchanged as
the record behind the gold-set numbers of the thesis (SHA-256 `2d8036cf7aa6ed6d096389a7df83f8e13a588f0751fcbd0b4c6167d1bb07af85`).

| gold_target_status | qc_label | Count | In the gold set |
|---|---|---|---|
| found | validated | 296 | yes (dev207 + test89) |
| not_found | unassessable | 54 | no: no OpenAlex target was found for the identifier (53 arXiv, 1 DOI) |
| found | unassessable | 6 | no: a target was found but the evidence was too weak to check it |
| identifier_conflict | same_publication_multiple_openalex_records | 2 | no |
| identifier_conflict | mapping_suspicious | 2 | no |

So 64 references are excluded; 54 of them never had a target that could be
checked.
