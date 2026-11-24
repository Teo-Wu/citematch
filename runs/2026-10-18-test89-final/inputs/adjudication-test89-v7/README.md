# Blind adjudication sheet of the test89 v7 runs (pending pairs)

Purpose: for each pair of works, decide whether the two works are the same
work. The pairs are those that the five runs H1 to H5 of
`runs/2026-10-18-test89-v7/` propose and that the existing test89
adjudication does not cover (the test-set protocol, with the
procedure of sections 4.5, 12 and 14). The adjudicator is the author. Whoever
judges reads only this README and `sheet.csv`.

## The sheet

`sheet.csv` has one row per pair (14 pairs in 6 groups), in the format of
`runs/2026-10-13-test89/adjudication/sheet.csv`: `pair_id` (P001 to P014),
`group`, the metadata of the two works as `a_*` and `b_*` (title, authors,
year, venue, DOI, arXiv id; from the OpenAlex release of 2026-10-14, or from
the gold file for a gold work that this release no longer holds), empty
`agent_*` columns for an automated pre-pass and empty `final_*` columns for
the author. Which work is shown as `a` is random per pair, and a pair of a
work with itself is left out. No run, rank, score, status, reference text or
OpenAlex id is shown. The verdict vocabulary is that of
`runs/2026-10-13-test89/adjudication/README.md`: `same_work` (with a kind of
`preprint_journal`, `conference_version`, `duplicate_record` or `retitled`),
`different_work` and `unsure`.

## Which pairs are pending

Pool (section 14, point 6): per entry, the decided work of every run and the
first 5 candidates of every stored candidate list, in stored order. The five
runs pool 89 distinct pairs of gold work and candidate (a pair of the gold
work with itself is left out). Of them:

- 74 are covered by the existing adjudication: the pair is in its key file
  (311 pairs) or is one of the two author verdicts of 2026-10-17;
- 1 is covered by the gold alias map: the candidate is the folded new record
  of the gold work or of a member of its version class (same work by
  identifier, as in scoring);
- 14 are pending.

## Automated pre-pass (2026-10-18)

Three blind LLM judges filled the sheet as section 14 provides: `judgeA.csv`
(LLM judge A), `judgeB.csv` (LLM judge B) and `judgeC.csv` (LLM judge C),
columns `verdict`, `kind`, `note`. Each saw only the README of the existing
adjudication and `sheet.csv`, not the key, the other judges or any run. The
metadata cells of the judge files are copies of the sheet. `review.csv`
(`tools/provenance/BuildReviewSheet.py`) is the review sheet of the author,
with the judge columns, a flag and empty `final_*` columns.

All three judges give `different_work` for all 14 pairs: 14 of 14 pairs with
the same verdict, so raw agreement is 1.0 for every pair of judges. Cohen's
kappa is undefined (every judge uses one category). No pair is flagged
(`disagree` 0, `unsure` 0). Only the author's final verdict counts; it is
not yet given.

## Key file

The key file (pair, gold work, side of the gold work, proposing runs and
ranks) is not in the repository, so that the sheet stays blind to the run. It
is at `<openalex-root>/test89v7-adjudication-key/key.jsonl`
and is committed with the verdicts. `BuildPendingSheet.py` rebuilds both
files; two runs give identical bytes:

    .venv/bin/python runs/2026-10-18-test89-v7/adjudication/BuildPendingSheet.py \
        runs/2026-10-18-test89-v7/adjudication <key-file>
