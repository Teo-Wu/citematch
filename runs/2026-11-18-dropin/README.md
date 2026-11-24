# 2026-11-18 Drop-in record: citematch as it runs in real use

Purpose: the configuration of real use, scored on dev207 and test89 and compared
with the links released by unarXive (`runs/2026-11-18-silver-released`). The
masked records (`runs/2026-10-18-dev207-final`, `runs/2026-11-08-rework4-test89`)
remove DOIs and arXiv ids from the reference text and switch `use_resolve_ids`
off, which measures the retrieval chain alone. Here the text is unmasked, the
identifier shortcut (`use_resolve_ids: true`) decides first, and the chain
(exact_title, title_bm25, biblio, extractor Gemma-4-26B-A4B) handles the rest.
Nothing else differs from the masked Gemma chain (`top_k` 50, prompt version 1).

Expectations: what to expect of this record is written down in
`runs/2026-11-18-silver-released/EXPECTATIONS.md` (rule R3), before any result
is known. Read it before `evaluate`.

## Inputs

- `inputs/<set>/in/<year>/<set>.jsonl`: the papers of `data/<set>/in`, same
  papers and order. Only `bib_entry_raw` of the gold entries differs: it is the
  unmasked text of `data/<set>/gold/source/gold_{dev,test}_seed42.jsonl`, joined by
  `paper_id` and `bib_key`. `tools/dataset/UnmaskEntries.py` stops if a gold
  entry is not found, if an input entry is not gold, or if any other field
  differs (tests: `tests/test_tools_unmask_entries.py`).
- dev207: 207 entries, 31 strings with a DOI and 154 with an arXiv id (185 with
  either). test89: 89 entries, 12 with a DOI, 66 with an arXiv id (78 with
  either). Counted with the patterns of `resolve_ids`.
- Dry check on the local index (the 2026-10-14 release): ResolveIds resolves 175
  of 207 (dev207) and 76 of 89 (test89) entries. The other 32 + 13 = 45 entries
  need one LLM call each; all strings are new, so no call is answered from a
  cache. `inputs/llm-cache-<set>/` (created by `run`) will hold the answers.
- `config/<set>-chain_exact_title+title_bm25+biblio.yaml`: the Gemma chain with
  placeholders `<repo>`, `<openalex-root>` and `<work>`; `run.sh` fills them.

## Commands

From the repository root:

    sh runs/2026-11-18-dropin/run.sh prepare            # builds inputs/, no key
    SCADS_API_KEY=... OPENALEX=... INDEX_CACHE=... WORKROOT=... \
      sh runs/2026-11-18-dropin/run.sh run [dev207|test89]
    INDEX_CACHE=... sh runs/2026-11-18-dropin/run.sh evaluate [dev207|test89]

`run` uses `.venv/bin/snakemake`, reads the key only from `SCADS_API_KEY`
(it fails if unset) and writes `pipeline/<set>/`. `evaluate` makes no request;
it scores version-aware with the alias map and the identity buckets as the masked
records do and writes `evaluation/<set>/` (`metrics.json`, `recall.json`,
`buckets.jsonl`, `resolve_ids.txt` with the number of entries ResolveIds decided).
