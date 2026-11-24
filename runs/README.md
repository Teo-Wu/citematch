# Experiment Runs

Each directory under `runs/` is a self-contained experiment record with its own
`README.md`, configs, reproduction scripts, metrics, and figures reported in
the thesis.

| Directory | Description |
| --- | --- |
| `2026-09-24-preliminary-error-audit` | Preliminary error audit of 664 released unarXive 2022 links across 24 papers. |
| `2026-10-17-openalex-download-v6` | Download provenance of the 2026-10-14 OpenAlex works snapshot (`works-v6`, 464,765,485 works). |
| `2026-10-18-index-build-v7` | Full OpenAlex Tantivy index build (schema v7) timings and logs. |
| `2026-10-18-gold-coverage-v6` | Coverage check of `dev207`/`test89` gold and version IDs in `works-v6` (136 deleted preprint aliases). |
| `2026-10-18-dev207-final` | Production `dev207` runs (Gemma, Llama, GROBID; single steps, full chain, outcome classes). |
| `2026-10-18-dev207-biblio` | Exact bibliographic lookup on `dev207` title-less references. |
| `2026-10-18-extend-matched-check-v7` | Drop-in compatibility check with unarXive `extend_matched.py`. |
| `2026-10-18-runtime-latency-v7` | Per-reference retrieval and live extraction latency on `dev207` (`latency.pdf`, `extract-latency.pdf`). |
| `2026-10-18-test89-final` | `test89` evaluation and blind version-class adjudication. |
| `2026-11-04-silver-hpc` | Silver-set sample ingest, manifest, `silvercheck100` label audit, and venue statistics. |
| `2026-11-08-f5b-silver` | Final silver set with automatic label check (570 removed; 10,694 dev / 28,432 test). |
| `2026-11-08-f5c-silver` | Final silver full-chain evaluation. |
| `2026-11-08-rework4-test89` | Final `test89` step and extractor scores under strict same-version scoring. |
| `2026-11-08-silver-ablations-final` | Step ablation on the silver test split (`steps-silver.pdf`). |
| `2026-11-08-silver-extractors-full` | Gemma, Llama, and GROBID comparison on the silver test split (`extractors-silver.pdf`, `types-silver.pdf`). |
| `2026-11-08-synthetic` | Synthetic set construction artefacts (`targets`, `fabricated`, `profiles`, `generated`, `twins`). |
| `2026-11-15-synthetic-run` | Gemma, Llama, and GROBID runs on the 2,000 synthetic references and 296 twins (`synthetic-extractors.pdf`). |
| `2026-11-16-acceptance-tradeoff` | Offline evaluation of BM25 acceptance rules (`acceptance-tradeoff.pdf`). |
| `2026-11-18-dropin` | Unmasked `dev207`/`test89` drop-in runs with `ResolveIds` enabled. |
| `2026-11-18-set-composition` | Composition tables for `dev207`, `test89`, silver, and synthetic sets. |
| `2026-11-18-silver-m-only` | Silver test results split by Sample M vs. 2015–2024 boost. |
| `2026-11-18-silver-released` | Comparison of citematch against released unarXive links (`matching-released.pdf`). |
