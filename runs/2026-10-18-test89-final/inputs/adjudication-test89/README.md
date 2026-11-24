# Blind adjudication sheet of test89

Purpose: for each pair of works, decide whether the two works are the same
work. The verdicts give the version classes with which the test89 runs are
scored (the test-set protocol). The adjudicator is the
author (sections 4.5 and 12). An automated pre-pass fills the judge columns
first; the author reviews it and gives the final verdict, and only the final
verdict is used. Whoever judges reads only this README and `sheet.csv`, and
nothing else in the repository or on disk.

## The sheet

`sheet.csv` has one row per pair (311 pairs in 76 groups). Columns:

- `pair_id`: P001 to P311.
- `group`: pairs of one group share one of their two works; the groups are
  only there to keep such pairs together.
- `a_title`, `a_authors`, `a_year`, `a_venue`, `a_doi`, `a_arxiv_id` and the
  same for `b`: the metadata of the two works, from the OpenAlex release of
  2026-09-23. Authors are separated by "; ". An empty cell means OpenAlex has
  no value. The type of a work is not given.
- `agent_verdict`, `agent_kind`, `agent_note`: empty, for the automated
  pre-pass.
- `final_verdict`, `final_kind`, `final_note`: empty, for the author.

Which work is shown as `a` and which as `b` is random per pair. The pool is
the work that each run decided on and the first 5 candidates of each stored
candidate list, without extending ties at the cut (the author's choice of
2026-10-13); a pair of a work with itself is left out.

## Verdicts

The vocabulary is that of dev207:

- `same_work`: both records describe the same scholarly work. Then also fill
  the kind with one of `preprint_journal`, `conference_version`,
  `duplicate_record` or `retitled`.
- `different_work`: the records describe different works.
- `unsure`: the metadata does not allow a decision.

The note holds a short reason in one sentence. The pre-pass judges every pair
on its own, from the metadata in the row, and writes its filled copy to a new
file with the same columns (for example `prepass.csv`); it does not change
`sheet.csv`. The author's final sheet is committed with its date, and its
sha256 is added to the test-set protocol before any scoring script runs
(section 4.5, point 4).

## Rebuild

The key file that maps a pair to its works and to the runs that proposed them
is kept outside the repository until the verdicts are frozen. Command (run
from the repository root; `$P` is `runs/2026-10-13-test89/pipeline`, `$H`
the run directory):

    .venv/bin/python tools/provenance/BuildAdjudicationSheet.py \
        --labels data/test89/gold/labels.jsonl \
        --gold-source data/test89/gold/source/gold_test_seed42.jsonl \
        --run H1=$P/gemma/match/title_bm25/guard \
        --run H2=$P/gemma/match/exact_title/guard \
        --run H3=$P/gemma/match/title_bm25/bm25 \
        --run H4-title_bm25=$P/grobid/match/title_bm25/guard \
        --run H4-exact_title=$P/grobid/match/exact_title/guard \
        --top-k 5 --index-dir $H/results/index \
        --corpus-hash-file $H/results/corpus_hash.txt \
        --out-dir runs/2026-10-13-test89/adjudication \
        --key-out $H/adjudication-key/key.jsonl

Two runs of the command give identical bytes for both files.

## Automated pre-pass (2026-10-13)

Three automated judges filled the sheet independently: `judgeA.csv` (columns
`verdict`, `kind`, `note`), `judgeB.csv` and `judgeC.csv` (columns
`verdict`, `kind`, `reason`). They were LLM agents of three different
models: judgeA ran on LLM judge A, judgeB on LLM judge B and judgeC on
LLM judge C. Each saw only this README and `sheet.csv` and judged from
the metadata in the rows. judgeA and judgeC made no lookups (both said so).
judgeB tried one arXiv lookup, for P193; it returned nothing, and no verdict
of any judge uses external data. None saw the key file or another judge's
verdicts. No file changed a metadata cell of the sheet.

| Verdict | judgeA | judgeB | judgeC |
|---|---|---|---|
| `same_work` | 64 | 65 | 65 |
| `different_work` | 245 | 241 | 243 |
| `unsure` | 2 | 5 | 3 |

Agreement over the three categories, on all 311 pairs:

| Judges | Same verdict | Cohen's kappa |
|---|---|---|
| judgeA and judgeB | 305 | 0.944 |
| judgeA and judgeC | 307 | 0.962 |
| judgeB and judgeC | 309 | 0.982 |

Fleiss' kappa of the three judges is 0.963. All three give the same verdict
on 303 pairs that are not `unsure`. Six pairs have different verdicts and
two pairs are `unsure` for all three: P010, P011, P029, P082, P182, P193,
P224 and P272. In 18 further pairs all three say `same_work` but the kinds
differ. judgeC's kind policy: it prefers `retitled` to `preprint_journal`
where the title changed between versions, and it uses `conference_version`
only for Underline and ICLR records.

The judges' verdicts are a pre-pass only. The author decides every row, and
only the author's final verdict is used.

## Review sheet

`review.csv` is the sheet in which the author gives the final verdicts. It
holds all 311 pairs with the 14 metadata columns of `sheet.csv`, the columns
of the three judges (prefixed `judgeA_`, `judgeB_` and `judgeC_`), a `flag`
and the empty columns `final_verdict`, `final_kind` and `final_note`. The
flag is `disagree` if the verdicts of the three judges differ, else `unsure`
if all three say `unsure`, else `agree`. The eight flagged pairs come first,
then the rest, each part ordered by pair id. Command (run from the
repository root; two runs give identical bytes):

    .venv/bin/python tools/provenance/BuildReviewSheet.py \
        --sheet runs/2026-10-13-test89/adjudication/sheet.csv \
        --judge judgeA=runs/2026-10-13-test89/adjudication/judgeA.csv \
        --judge judgeB=runs/2026-10-13-test89/adjudication/judgeB.csv \
        --judge judgeC=runs/2026-10-13-test89/adjudication/judgeC.csv \
        --out runs/2026-10-13-test89/adjudication/review.csv
