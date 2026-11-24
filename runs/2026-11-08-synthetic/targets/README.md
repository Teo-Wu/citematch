# Targets of the synthetic set by near-neighbour closeness, 2026-11-08

The 2,000 target works of the synthetic reference set, drawn from the type
sample (`../type-sample/`) so that the hardest distractor in the corpus is
spread evenly over the two closeness bins B0 and B1, with a hidden version set
for every absent case. Targets with a near-identical look-alike (bins B2 and
B3) are not drawn; see "Selection" for why. Producer: `tools/dataset/SampleSyntheticTargets.py`, with the rules in
`module/citematch/evaluation/closeness.py`. Seed 42. The local index was opened
read-only; no request went to the network and no language model was called.

## Command

```
CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/SampleSyntheticTargets.py \
    --type-sample runs/2026-11-08-synthetic/type-sample \
    --out runs/2026-11-08-synthetic/targets --workers 8
```

The measurement of the 7,957 works took about 40 minutes with eight processes.
A rerun reuses `pool.jsonl` and only repeats the selection; with a complete
pool it needs no index. The files here come from such a rerun over the
unchanged `pool.jsonl` (2026-11-08); a second rerun gave byte-identical files.

## Rules

- Neighbours of a target t: every work with the exact title key of t plus the
  50 best BM25 hits for the title of t.
- Version set V(t): t; every work that shares a normalised DOI or arXiv id
  with a member, looked up in the whole index (an arXiv DOI counts as its
  arXiv id); every neighbour whose DOI extends a member DOI after a dot or a
  slash (supplements such as `.m002`); and every neighbour that is a duplicate
  record of a member. A duplicate record has a content-word title Jaccard of at
  least 0.9, a year at most three years apart (a missing year does not
  separate), and either person author sets that overlap by at least 80 % of
  the smaller set, or an unknown author set on one side. Authors are keyed by
  folded surname, so their order and initials do not matter; organisation
  names (collaboration, agency, institute and the like) are left out of the
  overlap. An author set is unknown if it is empty, has no Latin letter, or
  holds only organisations; the unknown case applies only when both titles
  have at least three content words, and a record that joined that way is not
  searched for further duplicates. V(t) is closed transitively otherwise.
- Closeness c: the highest content-word Jaccard of the title of t with a
  neighbour outside V(t); the neighbour with the lowest work id wins a tie.
  Bins: B0 c < 0.5; B1 0.5 ≤ c < 0.8; B2 c ≥ 0.8 with another first author;
  B3 c ≥ 0.8 with the same first author.
- Selection: only the bins of `SYNTH_TARGET_BINS` (B0 and B1) are drawn.
  Each class target is split equally over them (the remainder goes to B0).
  Each bin draws by a keyed BLAKE2b hash. A bin with too few works would yield
  all it has and pass the gap to the next lower selected bin; no bin was short.
  Within each class and bin a keyed half (rounded up) is present and the rest
  absent. Three works whose title has no content word were left out.
- Entry ids: `synth-NNNN#bK`, ten per paper, in keyed order over all targets.

## Pool

The measured type sample per class and bin (count and share of the class).

| class | B0 | B1 | B2 | B3 |
| --- | ---: | ---: | ---: | ---: |
| journal | 1795 (43.1 %) | 1979 (47.5 %) | 238 (5.7 %) | 155 (3.7 %) |
| conference | 278 (38.3 %) | 370 (51.0 %) | 51 (7.0 %) | 27 (3.7 %) |
| arxiv_preprint | 260 (39.3 %) | 326 (49.3 %) | 45 (6.8 %) | 30 (4.5 %) |
| book_chapter | 99 (16.3 %) | 297 (48.8 %) | 168 (27.6 %) | 45 (7.4 %) |
| thesis | 231 (37.9 %) | 302 (49.5 %) | 62 (10.2 %) | 15 (2.5 %) |
| report | 166 (27.2 %) | 293 (48.0 %) | 98 (16.1 %) | 53 (8.7 %) |
| software_data_web | 193 (33.8 %) | 248 (43.4 %) | 65 (11.4 %) | 65 (11.4 %) |

## Selection

Per class and bin: equal quota / drawn (present/absent).

| class | B0 | B1 | total |
| --- | ---: | ---: | ---: |
| journal | 521 / 521 (261/260) | 521 / 521 (261/260) | 1042 |
| conference | 90 / 90 (45/45) | 90 / 90 (45/45) | 180 |
| arxiv_preprint | 89 / 89 (45/44) | 89 / 89 (45/44) | 178 |
| book_chapter | 75 / 75 (38/37) | 75 / 75 (38/37) | 150 |
| thesis | 75 / 75 (38/37) | 75 / 75 (38/37) | 150 |
| report | 75 / 75 (38/37) | 75 / 75 (38/37) | 150 |
| software_data_web | 75 / 75 (38/37) | 75 / 75 (38/37) | 150 |

Every quota was met, so no gap was passed down. Each class splits into four
cells of 25 % (24.7 % to 25.3 % after rounding): B0 present, B0 absent, B1
present, B1 absent. All 2,000 targets were drawn; 1,006 are present and 994
absent. The highest closeness of a selected target is 0.7895.

The bins B2 and B3 (closeness of at least 0.8) are left out by decision of
the author on 2026-11-08. A blind audit of 100 target and nearest-neighbour
pairs of the earlier selection (50 B2, 50 B3), done once by three language
models as a diagnostic, found the two works to be the same work in 33 of the
50 B3 pairs (66 %) and 11 of the 50 B2 pairs (22 %): author-format variants,
reprints, repository copies and preprint and version pairs that the version
set misses. Such a look-alike is a correct answer rather than a distractor,
and no rule separates it reliably, so the synthetic set keeps its labels by
construction and draws only targets without a near-identical look-alike. No
language model labels any target. The earlier selection over all four bins
and its `audit-pairs.jsonl` were recorded during dataset construction.

## Caveats

- The duplicate rule misses some copies of one work: author names in another
  spelling ("Dermott, M F M" against "M.F. McDermott"), countries or other
  organisations that are not recognised by the word list, and titles in
  another word order more than three years apart. Such a copy has a closeness
  of at least 0.8 and puts its target into B2 or B3, which are not drawn; a
  copy with a strongly reworded title (closeness below 0.8) could still stay
  visible for an absent target.
- No selected target has a generic title with more than 60 neighbours; such
  titles have near-identical neighbours and fall into B2 or B3.
- Version sets of the absent targets are mostly one or two works (96.7 %);
  the largest has 50. Over-hiding is the safe direction for absent cases.

## Files

- `pool.jsonl`: every measured work with class, closeness, bin, neighbour,
  version set, neighbour count and whether its title has a content word.
- `targets.jsonl`: entry id, work id, class, bin, closeness, presence and
  neighbour of each target.
- `hidden.jsonl`: for each absent target, its entry id and the work ids of its
  version set, which must be hidden from the corpus for that entry.
- `shares.json`: the selected bins, bin counts and shares per class in the
  pool (all four bins) and the selection, present and absent counts, and
  quota, available and drawn per class and selected bin.
