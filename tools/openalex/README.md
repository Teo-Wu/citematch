# Full OpenAlex data

These tools serve runs against the full OpenAlex works data. Order of use:

1. `../../stages/FetchOpenAlex.py` (the Snakemake rule `fetch_openalex` runs it
   when the data is missing) downloads the official OpenAlex data and projects
   every part into one gzip chunk of `Work` records, without storing the raw
   files. See `runs/2026-10-17-openalex-download-v6/README.md` for sizes and provenance
   ("Full-scale OpenAlex data").
2. Run the pipeline with `openalex` pointing to the chunk directory. The rule
   `index` builds the index with `../index-builder/`.
3. `ExtendCorpus.py` writes, after the run, a corpus file with the OpenAlex subset and
   every retrieved, predicted or gold work from the full index, so that the
   identity buckets know them.
4. `../openalex-subset/BuildIdentityBuckets.py` builds the buckets from that
   file; then score with `../evaluation/`.
