# Data-provenance tools

These scripts show how the shipped files under `data/` were made. They are
not part of the pipeline and nothing imports them. Run them from the
repository root, for example
`uv run --frozen python tools/provenance/BuildGoldCheckSheet.py --help`.

- `ConvertLegacyCorpus.py` turns the old indexed OpenAlex subset into
  `data/dev207/corpus/works.jsonl`. Its inputs are not in this repository,
  so it cannot be rerun from here.
- `ConvertLegacyVersionClasses.py` turns the old version-class verdicts into
  `data/dev207/gold/version_classes.jsonl`.
- `ApplyRejudgeResolutions.py` applies the author's resolutions of second-judgement
  disagreements (P057) to the first-judgement verdicts and writes
  `data/dev207/gold/source/version_classes_final.jsonl`. The output is
  byte-identical on every run.
- `BuildGoldCheckSheet.py` writes `data/dev207/gold-check/gold-check-sheet.csv`.
  The output is byte-identical on every run.
- `BuildRejudgeInput.py` writes the blinded input of the second judge to
  `data/dev207/gold/rejudge/`. The output is byte-identical on every run. It
  needs the full-OpenAlex index and the file holding its corpus hash
  (`--corpus-hash-file`).
- `BuildAdjudicationSheet.py` writes the blind adjudication sheet of the
  test89 runs to `runs/2026-10-18-test89-final/inputs/adjudication-test89/` and its key
  file to a separate path that no one who judges reads. The output is byte-identical
  on every run. It needs the full-OpenAlex index and its corpus-hash file.
- `BuildReviewSheet.py` merges the filled copies of the automated judges
  into the review sheet of the author
  (`runs/2026-10-18-test89-final/inputs/adjudication-test89/review.csv`). The output is
  byte-identical on every run.
- `BuildNoTitleList.py` writes `data/dev207/no-title.jsonl`, the 38 dev207
  references whose text carries no title, with a reason read by hand. The
  output is byte-identical on every run; the retrieval records it was checked
  against were removed on 2026-10-18.

- `BuildOutcomeClasses.py` writes `data/dev207/outcome-classes.json`, the
  outcome category of every dev207 reference per extractor (Llama, GROBID, Gemma),
  from rules and a table of judgements by hand. Every entry record has the flag
  `no_title`; a title-less reference that is linked correctly is `correct`. The
  output is byte-identical on every run given the same inputs. The inputs of
  the committed `data/dev207/outcome-classes.json` were removed on 2026-10-18;
  `runs/2026-10-18-dev207-final/evaluate.sh` shows a current call.

The exact commands are in the READMEs of the data directories they write to.
