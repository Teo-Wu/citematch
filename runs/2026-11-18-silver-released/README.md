# 2026-11-18 Citematch against the released unarXive 2024 links

Purpose: compare citematch (Gemma production chain) with the links released in
the unarXive 2024 release on three sets: the silver test part (all 28,432
entries of the F5b test split), dev207 (207) and test89 (89). The 2022 links of
dev207 are in `runs/2026-10-18-dev207-final/inputs/released_ids.jsonl`; the 2024
links are scored with the same rule, so they sit next to those numbers. Silver
is compared with the 2024 release only. Both systems are scored on exactly the
same joined entries, with the version-aware rule, so each comparison is paired.
No model call and no network.

The release is not on this machine. The work has three parts: local request
lists, a read-only export on the HPC, and local scoring. The export tool is
release-agnostic (`--release` label); only the 2024 release is run here.

## Files

- `run.sh request`: writes `inputs/<set>.request.jsonl.gz` for `silver-test`
  (28,432 lines, 2.0 MB), `dev207` (207) and `test89` (89), each with a
  `.request.txt` of counts. A line has `paper_id`, `bib_key`, `text_sha256`,
  `text_ws_sha256` and `parse`. The hashes are of the original (unmasked) raw
  reference string: for silver from the HPC sample, for dev207 and test89 from
  `data/<set>/gold/source/gold_*.jsonl` (`data/<set>/in` holds the masked text,
  which differs in every entry, so it is not hashed). The silver sample is
  unmasked: the export copies `bib_entry_raw` as stored (regenerating the list
  gives a byte-identical file). No label is
  read. Silver has 20,311 entries of papers with the `unarxive2022` parse and
  8,121 with the `unarxive2024_reparse` parse (8,108 of them from 2023 and
  2024 papers); the 2024 release may hold both.
- `tools/dataset/ExportReleasedLinks.py`: the HPC script (standard library
  only).
- `inputs/export-2024/<set>.jsonl` (to be added, about 9 MB for silver): one
  line per request line: `release`, `paper_id`, `bib_key`, `status`,
  `released_text_sha256`, `ids` (`open_alex_id`, `doi`, `arxiv_id`).
- `run.sh score <set>`: writes `evaluation/<set>/` (`join-report.json`,
  `join.jsonl`, `released-decisions.jsonl`, `released-mapping.tsv`,
  `scores.json`, `scores.txt`).

## Hash and join

The hash of a raw string is the SHA-256 of its UTF-8 bytes exactly as stored,
with no normalisation (`text_sha256`); `text_ws_sha256` is the same hash after
`" ".join(raw.split())`. The export script repeats the function because it
runs alone; `tests/test_tools_released_compare.py` proves both give the same
hashes. Join statuses:

- `found`, `text_differs_whitespace_only`: joined (the released `ids` are used);
- `text_differs`, `key_missing`, `paper_missing`: join losses. They get no
  released decision and are not scored; `join-report.json` and the coverage
  part of `scores.txt` count them, in total and per group.

A joined entry with a released `open_alex_id` is a link; a joined entry without
one is not linked, also if the release holds a DOI or arXiv id (counted in the
report). A released OpenAlex id missing from the current index is mapped by the
released DOI, then the arXiv id (as on dev207; `released-mapping.tsv`).

## HPC commands (2024 release)

One copy-paste sequence. Fill in the placeholders; `<release dir>` holds the
`corpus` directory of the 2024 release (`<release dir>/corpus/<YYYY>/<YYMM>.jsonl`).
Use a compute node or a batch job if the cluster rules ask for it.

```sh
rsync -av runs/2026-11-18-silver-released/inputs/*.request.jsonl.gz \
  tools/dataset/ExportReleasedLinks.py <login>:<work dir>/
ssh <login>
cd <work dir>
python3 ExportReleasedLinks.py --release 2024 \
  --request silver-test=silver-test.request.jsonl.gz \
  dev207=dev207.request.jsonl.gz test89=test89.request.jsonl.gz \
  --corpus-root <release dir>/corpus --out-dir export-2024 --workers 8
exit
rsync -av <login>:<work dir>/export-2024 runs/2026-11-18-silver-released/inputs/
```

The script prints the status counts per list and the field names that the found
entries carry (`ids.*` included). That output shows
what the 2024 release records per entry (its schema is not known here). A
paper that is not in the file of its id month is searched in all corpus files
(slow; `--no-fallback-scan` turns this off).

## Local scoring

```sh
INDEX_CACHE=<index cache dir> sh runs/2026-11-18-silver-released/run.sh score dev207
... score test89
DATA=<dir with the untracked silver inputs> INDEX_CACHE=... sh ... score silver-test
```

`DATA` is only for silver (`runs/2026-11-08-f5b-silver/chain-test/{gold,
strata.jsonl,entry-years.jsonl}`, `runs/2026-11-08-f5c-silver/chain-test/scored`,
`runs/2026-11-04-silver-hpc/inputs/corpus_hash.txt`). Per set the result has,
for all joined entries and per group, correct, wrong and unlinked for both
systems, the strict count, the paired table (both, only citematch, only
released, neither) and the join coverage. Silver groups: `identifier` (arXiv
id or DOI, the kind of the masked identifier), `era` (2000-2014, 2015-2022,
2023+) and `parse`; dev207 and test89 have no groups. The rule is that of the
dev207 comparison: gold labels, version classes, buckets over the chain and
released decisions, the dev207 alias map (it maps only gold ids it covers).
A check of the scoring: with the 2022 `released_ids.jsonl` as a stand-in
export, dev207 gives 0.5121 (106/207) for the release and 0.7923 for the chain, the
figures of `runs/2026-10-18-dev207-final`.

## Caveats

- Silver strings and labels come from the unmasked identifiers; the release saw
  them. The 2022 code resolves arXiv ids and does not link references that
  carry a DOI or URL; the 2024 build used the same linking for the 2022 papers.
  Read the `identifier` groups separately.
- What the `ids` of the 2024 release are is not known here. They may be links
  carried over from the 2022 release (for papers of the 2022 parse), a DOI or
  arXiv id read from the reference string, or new links made by title for the
  reparsed papers. The paper's `parse` field of the request shows the split; the
  `released.txt` and the printed field list show what the export holds. A
  difference between the groups is then a difference of method, not only of
  quality.
- Staging and release differ in part (34 to 46 percent of the papers of the
  identity test differed in some field). The text hash shows the entries whose
  release string is another one; they are reported as join losses, not scored.
- The dev207 and test89 sets are small: their intervals are wide.
