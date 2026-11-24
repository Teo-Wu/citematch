# Data sources and licences

The MIT licence in `LICENSE` covers the code of this repository. The data
files under `data/` and `runs/` come from other sources and keep their own
terms. This note lists them so that a reader knows what may be reused and how
to give credit. It is a statement of provenance, not legal advice.

## OpenAlex works

The works in `data/dev207/corpus/`, the candidate and work records inside
`runs/`, and the full OpenAlex data that the thesis runs read are taken from
[OpenAlex](https://openalex.org) (release of 2026-10-14). OpenAlex data is
released under CC0 1.0. Please cite Priem, Piwowar and Orr, "OpenAlex: A
fully-open index of scholarly works, authors, venues, institutions, and
concepts" (2022).

## arXiv papers and unarXive

The papers in `data/dev207/in/` and `data/test89/`, and the bibliography
text in them, are taken from the unarXive 2022 dataset (Saier, Krause and
Färber, JCDL 2023), which is built from arXiv. The dataset is distributed
under its own licence, and the licence of each arXiv paper is chosen by its
authors. Check the dataset record and the arXiv record of a paper before you
reuse its text. Only the bibliography entries needed for the benchmark are
included here.

The pipeline re-implements a stage of the unarXive-2022 code; no code of
unarXive was copied.

## Model outputs

The files in `data/dev207/llm-cache/` and the Gemma cache under
`runs/2026-10-18-dev207-final/inputs/llm-cache-gemma/` are raw answers of two language
models, reached through the ScaDS.AI gateway: Llama-3.3-70B-Instruct
(`meta-llama/Llama-3.3-70B-Instruct`) and Gemma-4-26B-A4B-it
(`google/gemma-4-26B-A4B-it`). They are generated data, not human-written
text. The terms of the two models apply to their use.

## GROBID replies

The GROBID 0.8.2 replies in `runs/2026-10-18-dev207-final/inputs/grobid-cache/` and
`runs/2026-10-18-test89-final/inputs/grobid-cache/` are the
output of GROBID (Apache-2.0 licence) on the bibliography text above. They are
data derived from the unarXive text and follow the terms given there.

## Gold labels and judgements

The gold labels, version classes, the second judgement and the check sheet
under `data/dev207/gold/` and `data/dev207/gold-check/` were made for this
thesis. They refer to OpenAlex works and to Zenodo records by identifier.

## Test fixture of real unarXive papers

`tests/fixtures/unarxive_real/mixed/sample.jsonl` holds four complete papers,
copied unchanged from the unarXive 2022 open subset (Zenodo record
[10.5281/zenodo.7752615](https://doi.org/10.5281/zenodo.7752615),
`unarXive_230324_open_subset`). The data file is distributed under CC BY-SA
4.0 (Saier, Krause and Färber, JCDL 2023); each paper keeps the licence of
its authors:

| Paper | Authors | Licence |
| --- | --- | --- |
| physics/0005017 | Y.G. Yi | CC BY 4.0 |
| nlin/0510069 | Mahendra K. Verma | CC BY 4.0 |
| cond-mat/0611200 | Norikazu Todoroki | CC BY 4.0 |
| math/0309068 | Andres Pedroza and Loring Tu | CC BY 3.0 |

`tests/test_integration_real_fixture.py` uses them to check Prep and Export
on real data.
