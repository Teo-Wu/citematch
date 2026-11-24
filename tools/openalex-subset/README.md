# Small OpenAlex subset (development benchmark)

These tools build the local development benchmark: its input, a small corpus
drawn from OpenAlex (the OpenAlex subset), and the identity buckets of that
corpus. A run against the full OpenAlex data uses `../openalex/` instead of the
OpenAlex subset. Order of use:

1. `BuildBenchmarkInput.py` turns a frozen gold file into the unarXive-style
   input chunks and the gold labels (`--mask-gold` masks the identifiers of
   the reference text).
2. `BuildOpenAlexSubset.py` builds the small OpenAlex subset (`works.jsonl` and a
   manifest) for one benchmark split from the gold labels, the version classes and the
   extractions of a run, using the OpenAlex API. It was used for the thesis
   experiments; the shipped dev207 subset is frozen and is not rebuilt.
3. `BuildIdentityBuckets.py` builds the identity buckets of a corpus by shared
   DOI or arXiv id. For a full-index run it is applied to the corpus that
   `../openalex/ExtendCorpus.py` writes.

The command lines used for dev207 are in `data/dev207/README.md`.
