# unarXive extend_matched on the production output (2026-10-18)

Repeat of an earlier check (removed on 2026-10-18) on the current production
output: the Gemma chain (`exact_title`, `title_bm25`, `biblio`, guard 0.7) of
the dev207 rerun on the v7 index (inputs copied to `inputs/gemma/`). unarXive's next stage,
`src/extend_matched.py`, ran unchanged, exited with status 0 and wrote an
extended chunk for every input chunk. No model request, no OpenAlex request.

## What was run

`run.sh` (from the repository root) does everything. The code commit is the
parent of the commit that adds this record.

1. `stages/Export.py` per year on `data/dev207/in/<year>/dev207.jsonl` with the
   stored decisions of the chain, which writes the unarXive chunks with filled
   `ids`.
2. A fresh clone of the public repository
   `https://github.com/IllDepence/unarXive` at commit
   `d193015ef4930d7984f921158592281f90c67bff` in a `mktemp` directory outside
   both repositories. `dependencies/unarXive-2022/` was not used.
3. A throwaway `postgres:16` container, published on `127.0.0.1` only, with a
   random password and port generated at run time and not recorded. It is
   removed when the script ends.
4. `build_inputs.py` (same as the old record, except that it reads the exported
   chunks) and `python extend_matched.py in out openalex 4 x x`. The script
   insists on six arguments; the last two are dummies. The `papers` table is
   rebuilt from `data/dev207/corpus/works.jsonl` with the constant discipline
   `Unspecified`; paper categories are stand-ins (see the old record).

## Results

| Count | Value |
|---|---|
| Papers in, papers out | 204, 204 |
| Bib items | 207 |
| Items with an OpenAlex id from the export | 174 |
| Items with a discipline (table row found) | 168 |
| Items with an arXiv id after the run | 113 |

Checks on the output, all passed: the same papers in the same order in every
year chunk; the paper key order is the original with `discipline` inserted at
index 5; the export differs from the input chunks only in `bib_entries[*].ids`;
after `extend_matched` every other id than `arxiv_id` is unchanged, and the
only other change to an entry is the added `discipline`.

## Caveats

- Same as the old record: the table is built from our OpenAlex subset, so the
  run shows that the script accepts the citematch output, not the real
  discipline or arXiv-id yield. Six linked works are not in the dev207 corpus
  and take the script's "no match in database" path.
- The script names its log after the chunk file; all four are `dev207.jsonl`,
  so the logs overwrite each other. Counts above are from the four outputs.
- Inputs and outputs are not stored here.
