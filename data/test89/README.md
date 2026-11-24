# test89 — the test set (run and spent)

This folder holds the test set (89 gold entries in 86 papers, seed 42). It
was reserved for the single final evaluation and was run on 2026-10-13: the
current runs H1 to H4 (H3 GROBID, H4 Llama-3.3-70B extraction) are recorded in
`runs/2026-10-18-test89-final/`; the earlier records were removed on
2026-10-18 and their adjudication files live under its `inputs/`. The set is now spent: its results are known,
so it must not be used for tuning or for choosing between variants.

What the folder holds:

- `in/<year>/test89.jsonl`: the benchmark input with masked reference text.
- `gold/labels.jsonl` and `gold/version_classes.jsonl`: the labels and the
  adjudicated version classes used for scoring.
- `gold/source/`: the raw gold file `gold_test_seed42.jsonl` and the
  adjudicated verdicts `version_classes_adjudicated.jsonl`.
- `config.yaml`, `config-exact-title.yaml`, `config-grobid.yaml`,
  `config-grobid-exact-title.yaml`: the configs of H1 to H4, frozen by the
  test-set protocol; `config-llama.yaml` and
  `config-exact-title-llama.yaml`: the configs of H5 (section 16).
- `llm-cache/` and `llm-cache-llama/`: the 89 Gemma-4-26B-A4B and the 89
  Llama-3.3-70B answers, so the runs can be repeated without a request.

The extended corpus and the identity buckets are stored with the run records
(`evaluation/` of each record), not here.

Masking protocol: the same as dev207, masked reference text
and `resolve_ids` off. The input was built with
`tools/openalex-subset/BuildBenchmarkInput.py --gold gold/source/gold_test_seed42.jsonl
--mask-gold --out <dir>`; no pre-masked file is needed (the rule is in
`citematch.evaluation.masking`).
