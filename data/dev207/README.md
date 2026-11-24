# dev207 benchmark data for citematch

The development benchmark: 204 arXiv papers with 207 gold bibliography
entries. Built with the tools in `tools/` (commands below). The sources and
licences of the data are in `../ATTRIBUTION.md`.

- in/<year>/dev207.jsonl: 204 unarXive-format papers holding the 207 dev gold entries.
  The reference text is the MASKED text (arXiv idsDOIs removed), exactly as it
  was sent to the language model, so all 207 cached answers are reused (verified 207/207).
- corpus/works.jsonl: 14,764 works, the frozen development corpus, in the row order of
  its source. 2,202 carry a PubMed id. It holds the gold works, their other versions,
  the works that an OpenAlex title search returned for the extracted titles, works of
  the same first author near the gold year,random filler. It was drawn from the
  OpenAlex API with the method of `tools/openalex-subset/BuildOpenAlexSubset.py`is
  shipped as a frozen artifact: it is not rebuilt, because the API answers change over
  time. The exact date of that query is not recorded; the corpus was assembled after the
  gold sets were drawn (2026-09-24)was committed here on 2026-10-11. The full
  OpenAlex data used for the full-index runs is the release of 2026-10-14. Runs against
  the full OpenAlex data do not use it; they extend it (see
  `tools/openalex/ExtendCorpus.py`).
- corpus/buckets.jsonl: identity buckets: works sharing a normalised DOI or arXiv id are merged, including the gold works' own ids; different_work verdicts block merges.
- gold/labels.jsonl: 207 gold labels, with the one dev correction (1809.10617) applied.
- gold/version_classes.jsonl: 207 version classes, 346 members.
- gold/source/: the original files these were built from.
  `version_classes_final.jsonl` is the final one: the version classesthe
  buckets are built from it. It is `version_classes_v0v1.jsonl` (the first
  judgement, kept unchanged for provenance; the name "v0v1" is internal) with
  the resolution of rejudge pair P057 applied (same_work, retitled, by the
  author on 2026-10-12), made by
  `tools/provenance/ApplyRejudgeResolutions.py`:

      uv run python tools/provenance/ApplyRejudgeResolutions.py \
        --verdicts data/dev207/gold/source/version_classes_final.jsonl \
        --key data/dev207/gold/rejudge/key.jsonl --resolve P057=same_work:retitled \
        --out data/dev207/gold/source/version_classes_final.jsonl

  The file holds the verdicts (`same_work`, `different_work`, `unsure`).
- gold/rejudge/: the blinded second judgement of those verdicts.
- gold-check/: the sheet for a manual check of 30 gold labels.
- llm-cache/: the 207 Llama-3.3-70B answers (the dev207 reference result).
- config.yaml: the config against the full OpenAlex data. Its settings equal
  the frozen config of the reference run
  (`runs/2026-10-17-real-unarxive-fixture/inputs/cfg.yaml`); only the comments
 the default out_dir differ. It sets no endpoint, so only the cache is
  usedno API key is needed. Its paths are those of the thesis machine.
- config.openalex-subset.yaml: the portable fixture against the small OpenAlex subset
  (corpus/works.jsonl); replace <root>. No endpoint, no API key.
  config.openalex-subset.gemma.yaml is the same fixture for Gemma-4-26B-A4B; it sets an
  endpointneeds SCADS_API_KEY.

Which configs produced the thesis numbers: every dev207 number of the thesis
comes from a run against the full OpenAlex data, never from the OpenAlex subset
configs. The configs that were run are stored with the current record,
`runs/2026-10-18-dev207-final/config/` (Llama-3.3-70B, Gemma-4-26B-A4B and
GROBID 0.8.2; the first Llama config is copied to
`runs/2026-10-17-real-unarxive-fixture/inputs/cfg.yaml`). The Gemma answers and
the GROBID replies are cached in its `inputs/`, not in llm-cache/.

10 entries cannot be scored correct with this corpus (gold not reachable even via a version member).

Rebuild (run from the repo root; all paths are in-repo):

  uv run python tools/openalex-subset/BuildBenchmarkInput.py \
    --gold data/dev207/gold/source/gold_dev_seed42.jsonl \
    --masked data/dev207/gold/source/titles-dev207-llm.jsonl \
    --corrections data/dev207/gold/source/dev_corrections.jsonl --out data/dev207
  uv run python tools/provenance/ConvertLegacyVersionClasses.py \
    --legacy data/dev207/gold/source/version_classes_final.jsonl \
    --out data/dev207/gold/version_classes.jsonl
  uv run python tools/openalex-subset/BuildIdentityBuckets.py \
    --corpus data/dev207/corpus/works.jsonl --labels data/dev207/gold/labels.jsonl \
    --classes data/dev207/gold/version_classes.jsonl \
    --gold-source data/dev207/gold/source/gold_dev_seed42.jsonl \
    --verdicts data/dev207/gold/source/version_classes_final.jsonl \
    --out data/dev207/corpus/buckets.jsonl

`corpus/works.jsonl` cannot be rebuilt from the files in this repository (see
above); `tools/provenance/ConvertLegacyCorpus.py` shows how the frozen corpus
was converted into the format the pipeline reads.

Bucket extras: the buckets also use the gold works' own identifiers from
gold/source/gold_dev_seed42.jsonl (gold_openalex_id, gold_doi; a DOI 10.48550/arxiv.X
counts as arXiv id X). This only links gold keys to corpus worksadds no work to
the corpus. Adjudicated different_work verdicts of version_classes_final.jsonl block
any union that would put the two separated keys into one bucket; blocked links are
printed by the tool.

## Special entries

Some entries need a remark wherever dev207 results are reported:

- No usable title (38 entries): the reference text gives authorsa journal
  reference, authorsa year, or authors only, so the extraction returns no
  titleretrieval is skipped. Every one carried a DOI or arXiv id in the
  unmasked text, which is how it entered the gold set; the masked benchmark
  removes it. `no-title.jsonl` lists the 38 with what the text carries
  instead of a title (`journal_ref_only` 13, `author_year` 15,
  `authors_only` 7, `container` 3, the last naming only a conference or
  proceedings volume). It is the one no-title set for every extractor: the
  thesis figures divide recallaccuracy by all 207 references.
  It was written once by `tools/provenance/BuildNoTitleList.py`, which holds
  the reasons read by handchecks them against the entries that the
  Llama title_bm25 retrieval skipped. The retrieval results it read belonged to
the first benchmark record, which was removed on 2026-10-18; the file is
kept as written.
- Container or merged reference (5 entries: quant-ph/0504177, quant-ph/0505114,
  quant-ph/0506199, 1207.1653, 1808.01154): the reference names a book,
  proceedings or lecture notes, or several references are merged, so the gold
  paper is not reachable by its title.
- Questionable gold label (1 entry: 1206.5684): the reference names a book
  chapter but appends the arXiv id of a different paper, which became the gold.
- Duplicate or renamed records not linked by an identifier (4 entries:
  1210.8171, 1807.11309, 2201.02247, 2207.05805): the returned work is the
  cited paper in another OpenAlex record, but no DOI or arXiv id links it to
  the gold, so it is scored wrong.
- Gold ids missing from the OpenAlex release of 2026-10-14 (5 ids: W4298418256,
  W4302341133, W4299124523, W4293763776, W4287634482): merged or withdrawn
  OpenAlex records, linked to their current records only through the DOIs of
  the gold source when the identity buckets are built.
- Selection bias: every entry carried an identifier that resolved to an
  OpenAlex work, so the benchmark holds almost no reference whose work is
  absent from OpenAlex.

## Outcome classes

`outcome-classes.json` gives every one of the 207 entries one category per
extractor that says how it ends with title_bm25 retrievalthe guard at
0.7, scored version-aware. It describes the first benchmark (guard era): its
input records (Llama, GROBIDGemma runsthe buckets) were removed on
2026-10-18, so the file is kept as writtencannot be regenerated. The
current classes of the production chain are in
`runs/2026-10-18-dev207-final/evaluation/outcome-classes.json`, made by
`tools/provenance/BuildOutcomeClasses.py` (command in that record's
`evaluate.sh`).

The categories, in the order in which they are tested (the first that applies
wins), with their counts of 207:

| Category | Llama | GROBID | Gemma | How it is assigned |
|---|---|---|---|---|
| `correct` | 159 | 153 | 158 | rule: the decided work is right, version-aware |
| `no_title` | 38 | 38 | 38 | rule: the entry is in `no-title.jsonl` |
| `container` | 5 | 5 | 5 | by hand: section 4.1 B of the run report |
| `unlinked_duplicate` | 4 | 4 | 4 | by hand: section 4.1 D of the run report |
| `questionable_label` | 1 | 1 | 1 | by hand: section 4.1 C of the run report |
| `extraction_failure` | 0 | 6 | 1 | rule: see below |

`extraction_failure` covers the losses of one extractor on a reference whose
text carries a title: the extraction gave no title or only a placeholder such
as "null", or its title leads to a wrong link while another of the three
extractors links the same reference correctly. Gemma's one is quant-ph/0505175
(title "null"). GROBID's six are four references without a title from GROBID
(1801.02282, 1804.07736, 2203.01092, 2207.02263) and two cut titles that lead
to a wrong work: 1201.3594 (the part before a formula placeholder is lost) and
2211.16007 ("Orthosymplectic Satake equivalence, II" without ", II").

The three categories by hand are the special entries listed above,they
are properties of the reference, so they hold for every extractor. How the
references in them end differs per extractor. The four duplicatesthe
questionable label are wrong links with all three. Of the five containers,
Llama answers four wronglyabstains on one, GROBID answers three wrongly
and abstains on two,Gemma answers two wronglyabstains on three
(for quant-ph/0504177quant-ph/0506199 Gemma returns no title).

Provenance of the categories by hand: they are an explicit table
in the tool. They were judged on the Llama-3.3-70B results of that run while
the report was written (2026-10-11). The report records no review or decision
by the author for them, unlike the guard threshold; they were copied into the
list above on 2026-10-12. The tool stops if a manual or no-title entry is
scored correct or if an entry fits no category, so a changed run cannot
silently change the classes.

One entry is classed differently by the two logs of that day. For 2201.02247
the per-entry analysis of the OpenAlex subset run
(Headroom and key
finding 2) counts the answer W3175146487 as a gold or version ambiguity that
needs adjudication. The run report (section 4.1 D) counts it as an unlinked
duplicate: it is the Research Square v1 of the gold preprint 2106.13304 under
its earlier title, while v2 is in the version class. The file uses the run
report, because it is the later analysis on the full index, the one the list
of special entries abovethe thesis follow,because the answer is the
cited paper in a record that no identifier links to the gold, which is the
definition of the duplicate category. The answer was never adjudicated in the
version classes.

The file is one JSON object: `configuration` (the runsother inputs),
`total` (207), `counts` (per extractorcategory)`entries`, one record
per entry in the order of the entry ids, with `entry_id``extractors`, which
maps each extractor name to:

- `category`: one of the six above.
- `reason`: one sentence on why.
- `evidence`: `status``work_id` of the guard decision, `gold_work_id`,
  `relation` of the decided work to the gold (`gold_bucket`, `version_class`
  or null), `gold_rank` (the first version-aware right candidate in the
  title_bm25 list, null if none), `extract_status``extracted_title`.
- `source`: `rule: …` or `manual: <log>, section <n>`.
