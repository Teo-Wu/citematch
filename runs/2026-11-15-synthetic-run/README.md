# Synthetic run, 2026-11-15

This record holds the extraction and the chain of three extractors on the
synthetic set and its twins, and their scores. It states what was run and what
was counted. Expectations are in `EXPECTATIONS.md` (committed before the run);
the comparison with them is in the research log, not here.

## What was run

- **Input.** The synthetic set (`runs/2026-11-08-synthetic/generated`: 2,000
  references, 1,006 present and 994 absent) and its twins
  (`runs/2026-11-08-synthetic/twins`: 300 references), 230 papers of ten
  references, 2,300 entries. The sets were regenerated once before any chain
  run (commit f2646d1e, rules S-5 and S-5b: the first alternative of slash
  venue names; Cyrillic and Greek name parts transliterated). 72 of the 2,000
  synthetic and 17 of the 300 twin strings changed; targets, donors, labels and
  strata did not. The entry ids of the changed strings are in
  `changed-2026-11-15.txt` of each set.
- **Chunking.** `run.sh` copies both sets into one input tree and cuts the
  papers, in source order, into chunk files of 20 papers
  (`PAPERS_PER_CHUNK`): `<year>/synth-NN.jsonl` and `<year>/twins-NN.jsonl`,
  15 chunk files (2022: 1, 2023: 2, 2024: 12). The entry ids
  (`synth-NNNN#bK`, `twin-NNNN#bK`) tell the two sets apart.
- **Extractors.**
  - `gemma`: `google/gemma-4-26B-A4B-it`, prompt version 1, as in F5c.
  - `llama`: `meta-llama/Llama-3.3-70B-Instruct`, prompt version 1, as in
    `runs/2026-11-08-silver-extractors-full`.
  - `grobid`: GROBID 0.8.2 (`lfoppiano/grobid:0.8.2`) without consolidation,
    `tools/ablation/GrobidExtract.py`.
  The model answers are stored per arm in `<arm>/llm-cache` (SQLite), the
  GROBID replies in `grobid/grobid-cache.tar.gz`. All extractions went to the
  language-model service or the local GROBID server once; every later stage
  replays the stores.
- **Chain.** Exact-title step, then BM25 title step (top 50), then metadata
  step, `resolve_ids` off, as in the silver extractor record. For `gemma` the
  three steps were also run alone on the same extractions; not for the other
  arms.
- **Extraction counts** (2,300 entries each):
  - `gemma`: 1,740 with a title (ok), 560 without (no_result), 0 errors.
  - `llama`: 1,805 ok, 493 no_result, 2 errors.
  - `grobid`: 1,705 ok, 595 no_result, 0 errors.
- **Allowed errors (llama).** Two twin entries, `twin-0021#b9` and
  `twin-0027#b5` (chunk `2024/twins-01`), got no Llama answer: every request
  for them timed out, in all eight retries of each of three passes, while all
  other requests succeeded. They are listed in `llama/allowed-errors.txt`. A
  record-local override (no code change): if that file exists, `run.sh` sets
  `max_error_ratio: 0.05` (the ratio is per call of the extraction; the
  affected call has 80 items) and requires that the error rows are exactly the
  listed entries. The chain gives the two entries the outcome "error" (no
  link). They are twins, and twins are scored for Gemma only, so no reported
  number changes.
- **Jobs.** Extraction: one chunk at a time (`LLM_JOBS`, default 1). Chains:
  Snakemake with two jobs (`JOBS`, default 2), one arm at a time, because one
  Retrieve process uses about 30 % of the memory.

## Commands

All stages run from the repository root. `OPENALEX` (works directory),
`WORKROOT` (scratch, on a disk with free space) and `INDEX_CACHE` (the index
cache with entry `634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538`,
read only) are set by the caller.

```
SCADS_API_KEY=... sh runs/2026-11-15-synthetic-run/run.sh extract gemma
SCADS_API_KEY=... sh runs/2026-11-15-synthetic-run/run.sh extract llama
docker run --rm -d --name grobid -p 8070:8070 lfoppiano/grobid:0.8.2
GROBID_URL=http://127.0.0.1:8070 sh runs/2026-11-15-synthetic-run/run.sh extract grobid
docker stop grobid
sh runs/2026-11-15-synthetic-run/run.sh chain gemma     # with the steps alone
sh runs/2026-11-15-synthetic-run/run.sh chain llama
sh runs/2026-11-15-synthetic-run/run.sh chain grobid
F5B_GOLD=<F5b chain-dev gold directory> \
  sh runs/2026-11-15-synthetic-run/run.sh real-gold     # once
sh runs/2026-11-15-synthetic-run/run.sh evaluate        # ARMS="gemma llama grobid"
sh runs/2026-11-15-synthetic-run/run.sh input DIR       # only the input tree
```

`extract gemma|llama` are the only stages that send model requests; they read
the key from `SCADS_API_KEY` in the environment, are cache-first and can be
repeated after an interruption. `STEPS_ALONE=yes|no` overrides the default of
the steps alone (yes for `gemma` only).

## Times

Wall time of the stages, from the logs (`<arm>/logs/`):

| Stage | gemma | llama | grobid |
|---|---|---|---|
| index | 0.5 min | 0.5 min | 0.4 min |
| chain (replay of the extractions included) | 20.9 min | 14.7 min | 15.4 min |
| exact-title step alone | 0.4 min | - | - |
| BM25 title step alone | 44.4 min | - | - |
| metadata step alone | 1.2 min | - | - |
| `chain` stage in all | 68 min | 15.5 min | 15.9 min |

`evaluate` took 18 s. The `extract.log` of `gemma` and `llama` is the log of
the last, cache-first pass of `extract` after the regeneration (2.9 min and
30.4 min, with the two timed-out requests of Llama); `extract grobid` took
27 s with the replies of unchanged strings taken from the cache.

## Scores

Source: `evaluation/synthetic-score.txt` and `.json`, made by
`tools/evaluation/EvaluateSynthetic.py`. A present reference is correct if the
link is its gold work or a work of its version class or identity bucket
(version-aware; strict is the same here for every arm). An absent reference is
linked wrongly if any link is made. All identity rules (buckets, version
groups, classes) are built once over the three arms and the real silver-dev
run. The files hold the same counts per type and closeness bin, per deciding
step and by whether a title was extracted, and the pairs of arms.

Present references (1,006):

| Arm | correct | wrong | unlinked | error |
|---|---|---|---|---|
| gemma | 787 (78.2 %) | 62 | 157 | 0 |
| llama | 758 (75.3 %) | 94 | 154 | 0 |
| grobid | 767 (76.2 %) | 69 | 170 | 0 |

Absent references (994):

| Arm | linked (wrong) | unlinked |
|---|---|---|
| gemma | 749 (75.4 %) | 245 |
| llama | 777 (78.2 %) | 217 |
| grobid | 742 (74.6 %) | 252 |

Precision (correct links over all links):

| Arm | over all 2,000 references | over the 1,006 present references |
|---|---|---|
| gemma | 49.2 % (787 of 1,598) | 92.7 % (787 of 849) |
| llama | 46.5 % (758 of 1,629) | 89.0 % (758 of 852) |
| grobid | 48.6 % (767 of 1,578) | 91.7 % (767 of 836) |

Gemma on the full chain decided 1,863 of the 2,300 entries with a link; the
steps alone link 920 (exact title), 1,739 (BM25 title) and 432 (metadata).

Paired counts (references that only one of two arms gets right):

| Pair (first vs second) | present: only first / only second correct | absent: only first / only second linked |
|---|---|---|
| gemma vs llama | 32 / 3 | 3 / 31 |
| gemma vs grobid | 26 / 6 | 11 / 4 |
| llama vs grobid | 22 / 31 | 39 / 4 |

Twins (Gemma, 296 pairs): a twin and its real silver-dev reference are scored
with the same rules; the real decisions are those of
`runs/2026-11-08-f5c-silver/chain-dev`.

| | both correct | only twin correct | only real correct | neither |
|---|---|---|---|---|
| 296 pairs | 196 | 51 | 27 | 22 |

The twins are correct in 83.4 % of the pairs, the real strings in 75.3 %
(strict: 83.1 % and 74.7 %). Twins are scored for Gemma only, because the
real silver-dev decisions exist for Gemma only.

Four of the 300 twin pairs are left out, because their real silver reference
has no F5b dev gold label (the D1 rule of F5b dropped them), so the real side
cannot be scored by the same rule: `twin-0000#b0` (2407.19742#d741fcfd…),
`twin-0006#b6` (2207.12205#bb67fd9f…), `twin-0019#b7`
(2207.12205#ef485512…) and `twin-0028#b8` (2112.04343#cb7b3581…). The tool
lists the full ids.

GROBID's present counts (767 correct, 69 wrong, 170 unlinked) equal those of
an earlier test chain on the set before the regeneration; the counts coincide.
That test's decisions were not kept, so the entries that changed could not be
compared.

## Files

- `run.sh`: all stages.
- `EXPECTATIONS.md`: written before the run; not edited.
- `<arm>/llm-cache/answers.sqlite` (`gemma`, `llama`): the stored answers.
  `grobid/grobid-cache.tar.gz` and its `.sha256`: the stored GROBID replies
  (unpacked, `grobid/grobid-cache` is the cache directory; not committed).
- `<arm>/pipeline/`: the results of the chain: `prep`, `extract`,
  `chain_exact_title+title_bm25+biblio` (decisions, candidates and per-step
  records per chunk), for `gemma` also `exact_title`, `title_bm25` and
  `biblio` (the steps alone), and the benchmarks. The index is left out.
- `<arm>/config.yaml` (and `config-<step>.yaml` for the steps alone of
  `gemma`): the production config of the chain.
- `<arm>/logs/`: index, extraction, replay (`replay.log`) and chain logs.
- `llama/allowed-errors.txt`: the two entries without an answer.
- `real-dev-gold/`: labels, version classes and gold sources of the real
  silver-dev references of the twins, cut out of the F5b dev gold
  (`chain-dev/gold/` of `runs/2026-11-08-f5b-silver`, git-ignored there).
  296 of the 300 references have a label. `SOURCE.txt` holds the SHA-256 of
  the three source files.
- `evaluation/`: `synthetic-score.json` and `.txt`; `labels-all.jsonl`,
  `buckets.jsonl`, `version-groups.jsonl` and `buckets.txt` (the shared
  identity rules); `works-extended.jsonl.gz` is regenerated by `evaluate` and
  not committed.

Configs and logs are scrubbed: `<repo>`, `<workroot>`, `<openalex-root>`,
`<index-cache>`, `<host>` and `<user>` replace local paths, the host name and
the user name.

## Reproduction without a key

Everything after the extraction runs from the stores in this record. Without
`SCADS_API_KEY` and without a GROBID server:

```
sh runs/2026-11-15-synthetic-run/run.sh chain gemma
sh runs/2026-11-15-synthetic-run/run.sh chain llama
sh runs/2026-11-15-synthetic-run/run.sh chain grobid
sh runs/2026-11-15-synthetic-run/run.sh evaluate
```

`chain` unsets the keys and sets no endpoint, so a missing answer would show
as an error row and stop the stage; `chain grobid` unpacks the TEI replies
from `grobid/grobid-cache.tar.gz`. `evaluate` needs the F5b-derived
`real-dev-gold/` (committed) and the real silver-dev run
`runs/2026-11-08-f5c-silver/chain-dev`.
