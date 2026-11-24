# Expectations for the silver set and the synthetic set (written 2026-11-15)

This file was written before any part of the synthetic
run (extraction, retrieval, scoring) has started. The git commit time is the
record that the synthetic expectations came first. The run record of
`runs/2026-11-15-synthetic-run/` compares each expectation with the result and
says met or not met.

The author asked on 2026-11-15 for expectations for both larger sets. For the
silver set the results already exist (records of 2026-11-08); its expectations
below are therefore derived only from what was known before those runs, namely
dev207, test89 and the audit of the released links, and the thesis must not
claim that they were written before the silver run. For the synthetic set the
expectations are genuinely made in advance.

Wording follows the thesis rules: correct link, wrong link, unlinked; accuracy;
exact-title step, BM25 title step, metadata step, full chain; no statistics
(G12 override): the comparisons are counts and percentages.

## Facts the expectations rest on

- The full chain runs the exact-title step, then the BM25 title step, then the
  metadata step; each step sees only what the earlier ones left unlinked
  (`module/citematch/linking/retrieve.py`).
- The BM25 title step links its top candidate whenever the reference has an
  extracted title and the search returns any candidate; there is no minimum
  score (`retrieve.py`, `decide_entry`).
- The exact-title step links only if a normalised title equals the extracted
  title. The metadata step links only if exactly one work has the volume and
  first page of the reference string, a year within one year (if a year was
  extracted) and the first author's surname.
- dev207: title-less references are the largest class of loss; only about a
  third of them give volume, first page and author, and the metadata step links
  6 of them correctly (`runs/2026-10-18-dev207-biblio/README.md`).
- Audit of the released 2022 links: of 335 unlinked references, 108 have no
  title, 104 of them in the physics style "authors, journal, volume, page".
- Synthetic construction (`runs/2026-11-08-synthetic/`): absent references cite
  fabricated works whose title has a content-word overlap below 0.8 with every
  indexed title (bins B0 below 0.5, B1 0.5 to 0.8), whose first page was redrawn
  until no indexed work of that venue has the same volume, page and first-author
  surname, and whose identifiers were drawn so that the index does not know them
  (masked away anyway). Present references cite real works of the index whose
  nearest other title lies in the same bins. Twins: 300 silver-dev references
  re-rendered from their own gold works; they show the title more often than the
  real strings (61 against 86 missing).

## Silver set (derived from dev207, test89 and the audit)

- **S1 Level.** The full chain links a smaller share correctly than on dev207,
  because references of unarXive hold many more title-less journal references
  than dev207 (audit: 108 of 335 unlinked without a title), and these are the
  weakest group on dev207.
- **S2 Title-less journal references** are the weakest group of the silver set;
  titled journal references are linked correctly about as often as on dev207.
- **S3 Retrieval steps.** The order of dev207 holds: the full chain links more
  references correctly than any step alone; of the steps alone, the BM25 title
  step links the most and the metadata step the fewest.
- **S4 Extractor.** As stated for the extractor experiment in the thesis: Llama
  extracts at least as well as Gemma, GROBID worst.

## Synthetic set (made before the run)

Present references (1,006, a real work of the index is cited):

- **Y1 Level.** Per citation type, the full chain links present references
  correctly about as often as silver references of the same type, or more
  often, because synthetic strings show the title more often than real ones.
- **Y2 Steps.** Titled present references are linked mostly by the exact-title
  step; title-less ones (journal style) only by the metadata step, and less
  often correctly than titled ones.
- **Y3 Closeness.** Present references in bin B1 (a similar other title exists)
  are linked correctly somewhat less often than in B0, because the BM25 title
  step can pick the similar title; the exact-title step is not affected.

Absent references (994, the cited work does not exist; every link is wrong):

- **Y4 Wrong links.** The full chain links a large share of absent references
  that have an extracted title (most of them), almost all through the BM25 title
  step, because it links its top candidate without a minimum score.
- **Y5 Other steps.** The exact-title step links almost no absent reference
  (no indexed title equals the fabricated one), and the metadata step links few
  (the page was redrawn to avoid a unique match).
- **Y6 Title-less absent references** are mostly left unlinked.
- **Y7 Closeness.** The share of wrong links among absent references with a
  title is about as high in B0 as in B1, because the BM25 title step links
  whether or not a close title exists; B1 is at most slightly higher.
- **Y8 Precision.** On the synthetic set as a whole, precision is far below
  that on dev207 and the silver set, because of Y4.

Twins (300):

- **Y9 Gap.** The twins are linked correctly at least as often as their 300 real
  silver strings, because they show the title more often; the difference is the
  measured synthetic-to-real gap.

## Extractor comparison on the synthetic set (added 2026-11-15, before the run)

The author asked on 2026-11-15 to run the three extractors of the thesis on the
synthetic set as well, as on the silver set. Same full chain; Gemma (default
extractor), Llama-3.3-70B and GROBID 0.8.2 without consolidation.

- **Y10 Present references.** Gemma and GROBID link about the same number of
  present references correctly; Llama fewer on title-less journal references,
  because it tends to fill the title field with the journal name or a note when
  the reference has no title (silver extractor record), which sends the
  reference to the title steps instead of the metadata step.
- **Y11 Absent references.** Llama makes more wrong links on absent references
  than Gemma, mainly on title-less ones, for the same reason: a filled-in title
  reaches the BM25 title step, which links its top candidate.
- **Y12 Titled references.** On references with a title the three extractors
  lead to about the same outcome, present or absent.
