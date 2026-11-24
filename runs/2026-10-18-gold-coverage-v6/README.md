# Gold coverage of the refetched index (2026-10-18)

Check that the OpenAlex ids of the gold labels and of the version-class
members of dev207 and test89 exist in the full index built from the
2026-10-14 release (cache key `634d4392...`), and what became of the ones that
do not (chunk T143).

## What was run

- Tool: `tools/evaluation/CheckGoldCoverage.py` (test:
  `tests/test_tools_check_gold_coverage.py`, offline with a mocked resolver).
  Command: `run.sh`. The gold files were not changed. Code commit `568c296`.
  Network run: it calls the public OpenAlex API (no key, no key file is read).
- Lookup: `find_by_work_id` of the index. For each missing id the public
  OpenAlex API `works/<id>` was asked without redirect following: a redirect
  means merged, 404 means deleted, 200 means still served. No API key was set.

## Result (distinct ids per role)

| Set and role | Ids | In index | Merged | Deleted (API 404) | Still live | Unresolved |
|---|---|---|---|---|---|---|
| dev207 gold | 206 | 113 | 0 | 93 | 0 | 0 |
| dev207 version members | 346 | 251 | 0 | 95 | 0 | 0 |
| test89 gold | 89 | 46 | 0 | 43 | 0 | 0 |
| test89 version members | 151 | 100 | 0 | 51 | 0 | 0 |

146 distinct ids are missing in all. The API answered 404, not a redirect,
for every one of them, so `merged.tsv` holds no mapping (header only). The
index is not at fault: no missing id is served by the API under its own id.

## Files

- `coverage.txt`, `coverage.json`: the counts, and one record per missing id
  with the sets and roles that use it.
- `merged.tsv`: old id, new id, users of the old id, for merged ids (empty).
- `run.sh`: the command.

## Cause and alias map (2026-10-18)

The missing ids are not unexplained. In release 2026-10-14 OpenAlex folded arXiv
preprint records into their published versions. The preprint records were
deleted without a redirect (hence the API 404), and their arXiv id or DOI now
resolves to the journal record (API lookup, 142 of 142). Gold labels built from
cited arXiv ids pointed at those records, so 136 gold ids are gone (dev207 93,
test89 43).

The old-to-new map is in `alias-map/`: `old_to_new.tsv` (the map the scoring
tools read, column `recommended_new_ids`), `missing_map.jsonl` (the evidence per
old id, with candidates) and the analysis scripts (`api_check.py`,
`build_map.py`, `count.sh`; they take the scratch folder, repository and index
as arguments). Of the 146 missing ids, 144 map to a new record by identifier, 1
by title and year, and 1 (`W4293431713`) is absent and stays unmapped. One
identifier match with a different-work verdict stays excluded. 19 gold ids map to
journal records that nobody adjudicated; after the fold they are the same
OpenAlex record.

Scoring applies the map only (`--alias-map`);
the gold files are unchanged. Strict accuracy with the map means "the preprint
or its folded journal record", so it is not comparable with earlier records.

## Alias-map verification (2026-10-18)

`alias-map/verification/` holds the check of `old_to_new.tsv`. All 136 gold
aliases were verified: 143 pairs, with the arXiv id equal in every pair. 127
pairs have a title Dice score of 1.0. The 4 flagged pairs were confirmed as the
same work through the OpenAlex API: differences from v1 titles, a title change
on publication, and author noise in OpenAlex. Anfossi W6891905181 maps to
W2012002860 correctly (cond-mat/0503600 is PRB 73 085113). The map is unchanged.

Files: `corrected_map_proposal.tsv` (the proposed map), `dice_pairs.jsonl` (the
title pairs with Dice scores), `dice_check.py` and `proposal.py` (the scripts),
`api_anfossi_*.json` and `api/` (the API responses used for the check).
