# Blinded re-judge of the dev207 version-class verdicts

Purpose: an independent second judge decides again, without the first verdict,
whether each pair of works is the same work. The old verdicts are compared
with the new ones afterwards (agreement, disagreements).

- `input.jsonl`: one line per pair, for the second judge. Fields: `pair_id`
  and the metadata of `work_a` and `work_b` (OpenAlex id, title, authors,
  year, venue, DOI, arXiv id). It holds no old verdict, rationale, reviewer,
  kind, confidence or provenance. Which side is the gold work is random per
  pair. The type of a work is not given: the local index does not store it.
- `key.jsonl`: `pair_id` to the old verdict (`old_verdict`, and
  `old_verdicts` when the source file held the pair more than once), plus
  which work was gold. For the later comparison only; the judge must not
  read it.
- Pairs: 150 distinct (gold, candidate) pairs from
  `../source/version_classes_v0v1.jsonl` (175 verdict lines; repeated lines
  of one pair are merged). Old verdicts: 138 same_work, 5 different_work,
  7 unsure.
- Order: shuffled with seed 42; `pair_id` is the position after shuffling.
- Metadata comes from the local full-OpenAlex index (release of 2026-09-23).
  One gold work (W4302341133) is not in that index; its metadata comes from
  `../source/gold_dev_seed42.jsonl`.

Verdict vocabulary for the second judge: `same_work`, `different_work` or
`unsure`. For `same_work` give a kind: `preprint_journal`,
`conference_version`, `duplicate_record` or `retitled`.

Rebuild (run from the repo root):

    uv run python tools/provenance/BuildRejudgeInput.py \
      --verdicts data/dev207/gold/source/version_classes_v0v1.jsonl \
      --gold-source data/dev207/gold/source/gold_dev_seed42.jsonl \
      --index-dir <index-cache dir of the full index> \
      --corpus-hash-file <file with the corpus hash of that index> \
      --out-dir data/dev207/gold/rejudge

## Result of the second judgement (2026-10-12)

`judge2.jsonl` holds the blind second judgement of all 150 pairs. The judge saw
only this README and `input.jsonl`, not `key.jsonl`.

- Agreement with the first judgement: 147 of 150 pairs, Cohen's kappa 0.861.
- No pair flips between same_work and different_work.
- Disagreements, resolved by the author on 2026-10-12 as proposed:
  - P057: unsure vs same_work. Both records carry arXiv 1507.08850 and only the
    title changed between versions. Proposed: same_work (retitled).
  - P059, P103: different_work vs unsure. The Zenodo records 10.5281/zenodo.6972743
    and 10.5281/zenodo.6972744 are of resource type "Dataset" (data and notebook
    for arXiv 2110.03137), checked on zenodo.org on 2026-10-12. Proposed:
    different_work.

Resolution applied (2026-10-12): the P057 resolution (same_work, retitled) is
in `../source/version_classes_final.jsonl`, made from
`version_classes_v0v1.jsonl` (kept unchanged as the first judgement) by
`tools/provenance/ApplyRejudgeResolutions.py`. W2260210625 became a member of
the class of W2346556473; `../version_classes.jsonl` now has 346 members and
the sha256 `974cbbea5ff1b73c7c8e8d5b5277347106a7ab2548a3190e52ebf6ca0318e3cc`
(before: `3e83d31c…`). The buckets of `corpus/buckets.jsonl` and every bucket
file of the run records are unchanged, because W2260210625 was already in the
identity bucket of W2346556473 (same arXiv id), so no score changes. The
resolutions of P059 and P103 (different_work) need no change of the files, as
the first judgement was different_work for both.
