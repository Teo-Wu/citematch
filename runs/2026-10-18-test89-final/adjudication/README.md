# Blind adjudication sheet of the final test89 runs (pending pairs)

Purpose: for each pair of works, decide whether the two works are the same
work. The pairs are those that the final test89 runs of
`runs/2026-10-18-test89-final/` propose and that the existing test89
adjudication (`runs/2026-10-18-test89-final/inputs/adjudication-test89/`, with the author's two
verdicts of 2026-10-17 and the blind pre-pass of
`runs/2026-10-18-test89-final/inputs/adjudication-test89-v7/`) does not cover
(the test-set protocol and
14). The adjudicator is the author. Whoever judges reads only this README and
`sheet.csv`.

## The sheet

`sheet.csv` has one row per pair (10 pairs in 2 groups), in the format of
`runs/2026-10-18-test89-final/inputs/adjudication-test89/sheet.csv`: `pair_id` (P001 to P010),
`group`, the metadata of the two works as `a_*` and `b_*` (title, authors,
year, venue, DOI, arXiv id; from the OpenAlex release of 2026-10-14, or from
the gold file for a gold work that this release no longer holds), empty
`agent_*` columns for an automated pre-pass and empty `final_*` columns for
the author. Which work is shown as `a` is random per pair, and a pair of a
work with itself is left out. No run, rank, score, status, reference text or
OpenAlex id is shown. The verdict vocabulary is that of
`runs/2026-10-18-test89-final/inputs/adjudication-test89/README.md`: `same_work` (with a kind of
`preprint_journal`, `conference_version`, `duplicate_record` or `retitled`),
`different_work` and `unsure`.

## Which pairs are pending

Pool (section 14, point 6): per entry, the decided work of every run and the
first 5 candidates of every stored candidate list, in stored order. The runs
pool 99 distinct pairs of gold work and candidate (a pair of the gold work with
itself is left out). Of them 88 are covered by an existing adjudication (the
existing key file, the v7 sheet or the two author verdicts), 1 by the gold alias
map, and 10 are pending. The pending pairs come from two entries.

## Key file

The key file (pair, gold work, side of the gold work, proposing runs and
ranks) is not in the repository, so that the sheet stays blind to the run. It
is at `<openalex-root>/test89final-adjudication-key/key.jsonl`
and is committed with the verdicts. `BuildPendingSheet.py` rebuilds both
files; two runs give identical bytes:

    .venv/bin/python runs/2026-10-18-test89-final/adjudication/BuildPendingSheet.py \
        runs/2026-10-18-test89-final/adjudication <key-file>

`ListPendingPairs.py` and `pending-pairs.tsv` (which names the runs) are the
author's working list; the judges must not read them.
