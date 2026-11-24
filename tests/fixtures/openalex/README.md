# Raw OpenAlex records of the projection tests

- `raw.jsonl`: 20 records as OpenAlex returns them, one per line. Sixteen are
  works that cover one projection rule each (arXiv id from a DOI, an old-style id,
  an abs or pdf URL, the display-name fallback, nameless authors, venue choice,
  explicit nulls, non-numeric year and count). Four are skipped: no id, an empty
  id, an author id and a deleted work.
- `expected_works.jsonl`: the `Work` lines the projection must produce for the
  sixteen works, in input order, written by hand and not by the code under test.
