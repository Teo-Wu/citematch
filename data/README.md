# Benchmark Data

This directory contains the gold-standard benchmark datasets, configuration
templates, and cached LLM extraction outputs used to evaluate **citematch**.
Data licences and upstream sources are documented in `ATTRIBUTION.md`.

## Contents

| Path | Description |
| --- | --- |
| `dev207/` | Development gold set (207 references from unarXive 2022), OpenAlex subset corpus, gold version classes, cached LLM responses, and reference configs (`config.yaml`, `config.openalex-subset.gemma.yaml`). See `dev207/README.md`. |
| `test89/` | Held-out test gold set (89 references), gold version classes, cached LLM responses, and evaluation configs. See `test89/README.md`. |
| `gold-qc/` | Quality-control sheets and verification records for the gold labels. |
| `ATTRIBUTION.md` | Upstream dataset licences (unarXive, OpenAlex) and attribution details. |

## Silver and Synthetic Sets

The larger silver-set sample and synthetic benchmark artefacts are stored with
their corresponding experiment records under `runs/` (each run directory
contains its own `README.md` and reproduction scripts).
