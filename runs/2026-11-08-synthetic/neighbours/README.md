# Near neighbours of the B2 and B3 targets, 2026-11-08

**Not used.** This listing belongs to the earlier selection over four bins
which was replaced on 2026-11-08 by a selection from B0 and
B1 only (`../targets/README.md`). The planned judging of these pairs was
dropped; the synthetic set uses no language-model judges. The file is kept as
a record of the near neighbours that led to that decision.

Every work near a selected B2 or B3 target of `../targets/targets.jsonl`, for
blind judging: a neighbour that is the same work will join the version set of
its target. Producer: `tools/dataset/SampleSyntheticTargets.py --neighbours-of`,
with the rule `get_near_neighbours` in `module/citematch/evaluation/closeness.py`.
The local index was opened read-only; no request went to the network and no
language model was called.

## Command

```
CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/SampleSyntheticTargets.py \
    --neighbours-of runs/2026-11-08-synthetic/targets/targets.jsonl \
    --out runs/2026-11-08-synthetic/neighbours --workers 8
```

The run took about six minutes with eight processes. A second run into a fresh
directory gave byte-identical files.

## Rules

- Candidates and version set V(t) are those of the target selection (exact
  title key plus the 50 best BM25 title hits; V(t) as in `../targets/README.md`).
- A near neighbour is a candidate outside V(t) whose content-word title Jaccard
  with t is at least 0.8, the B2 and B3 edge.
- Per target the near neighbours are ordered by falling closeness and then by
  work id, and at most ten are kept. The first one is the recorded nearest
  neighbour of `targets.jsonl`; the tool checks this, and it checks that V(t)
  equals the version set of `../targets/pool.jsonl`, for every target.

## Files

- `pairs.jsonl`: one line per target and near neighbour, in the order of the
  targets and then of the rank. Fields: `pair_id` (`<entry id>/nNN`),
  `entry_id`, `bin`, `class`, `rank`, `closeness`, `is_same_first_author`, and
  `target` and `neighbour` with work id, title, authors, year, venue, DOI and
  arXiv id. The presence of the target is left out so judges stay blind; it
  joins through `entry_id`.
- `summary.json`: per bin and class the targets, the pairs, the near
  neighbours before the cut and the targets that hit the cut.

## Counts

842 targets (504 B2, 338 B3) give 1,953 pairs (1,432 B2, 521 B3). Before the
cut there were 9,431 near neighbours (8,872 B2, 559 B3). 54 targets hit the
cap of ten (49 B2, 5 B3); 541 targets have exactly one near neighbour.

| Bin | Class | Targets | Pairs | Near before cut | Cap hits |
|---|---|---:|---:|---:|---:|
| B2 | journal | 238 | 587 | 4,665 | 16 |
| B2 | conference | 51 | 153 | 360 | 6 |
| B2 | arxiv_preprint | 45 | 90 | 102 | 1 |
| B2 | book_chapter | 37 | 222 | 1,103 | 14 |
| B2 | thesis | 59 | 107 | 107 | 0 |
| B2 | report | 37 | 124 | 370 | 4 |
| B2 | software_data_web | 37 | 149 | 2,165 | 8 |
| B3 | journal | 155 | 194 | 203 | 1 |
| B3 | conference | 27 | 31 | 31 | 0 |
| B3 | arxiv_preprint | 30 | 34 | 34 | 0 |
| B3 | book_chapter | 37 | 77 | 91 | 1 |
| B3 | thesis | 15 | 21 | 21 | 0 |
| B3 | report | 37 | 110 | 116 | 2 |
| B3 | software_data_web | 37 | 54 | 63 | 1 |

The first-author flag is per pair: 460 of the 521 B3 pairs and 38 of the 1,432
B2 pairs share the first author of the target, because only the nearest
neighbour decides the bin. 1,051 pairs have a closeness of 1.0. 45 pairs
involve a DOI with the prefix 10.29172 (PhySH subject-heading records, not
papers).

## Limitation

The cap of ten cuts mostly short or generic titles (a single subject word,
"Correspondence", "Photonic crystals") and recurring titles of experiments,
standards and statistics series, 49 of the 54 in B2. For those targets the
judges see only the ten closest near neighbours, so a same-work record beyond
rank ten stays outside the judged version set.
