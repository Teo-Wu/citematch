# Dataset tools

These by-hand scripts build new benchmark data from unarXive. They run
outside the pipeline, and the Snakefile does not call them. Run them from the
repository root with `uv run --frozen python tools/dataset/<Tool>.py`.

## Order of use

1. `SamplePapers.py`: draw a fixed number of papers from unarXive chunks and
   split them by paper into a development part (30 percent) and a test part
   (70 percent).
2. `ExportUnarxiveSample.py`: the stratified paper sample, run on the HPC.
3. `ClassifyEntries.py`: label every reference string and report the real
   shares of the classes.
4. `BuildSilverSet.py`: the masked silver set (with `--index` the D1 label
   rule applies: see its section).
5. `BuildDuplicateClasses.py`: other index records of the gold works, for the
   duplicate-aware figure.
6. `HandStratum.py` and `SearchOpenAlex.py`: the judged stratum and the
   read-only index search for its judges.
7. `PerturbStrings.py`: the robustness set.
8. `FetchTypeSample.py`, `SampleSyntheticTargets.py`, `FitStringProfiles.py`,
   `FabricateAbsent.py` and `GenerateSynthetic.py`: the synthetic set of
   generated references (type sample, targets by closeness bin, donor
   profiles, fabricated absent works, generation).

Scoring of these sets is by `tools/evaluation/EvaluateStrata.py` and the
figures by `tools/plots/PlotSilver.py`.

## SamplePapers.py

```
uv run --frozen python tools/dataset/SamplePapers.py <chunks or directories> \
    --out OUT --seed 42 --papers 300 --workers 4 \
    --exclude-labels data/dev207/gold/labels.jsonl \
    --exclude-labels data/test89/gold/labels.jsonl
```

The inputs are unarXive chunks (`<year>/<chunk>.jsonl`) or flat files named
`arXiv_src_<YYMM>_<NNN>.jsonl`. The output is `OUT/<split>/<year>/<chunk>.jsonl`
for the splits `dev` and `test`, with the sampled papers copied unchanged in
input order, and `OUT/manifest.json`. The manifest holds the seed, the hash of
every input chunk, the counts (`exclusion_files` is keyed by path relative to
the repository root, because both gold files are named `labels.jsonl`), the ids of the selected papers, the hash of
every output file and the commit of the code. It is written last; the tool
refuses to run into a directory that already has one.

How the choices are made:

- Every choice is a keyed BLAKE2b hash of the seed, a purpose and the paper id.
  The purpose `split` decides the split of a paper (hash below 0.3 is
  development), and the purpose `sample` orders the papers within a split.
  There is no random number generator with a state.
- Each split takes the papers with the lowest `sample` keys, so the numbers are
  exactly 30 and 70 percent of `--papers`. A paper keeps its split whatever
  the sample size, and the output is byte-identical for any `--workers` value
  and any order of the inputs.
- The papers of the given label files (the existing development and test sets)
  are never sampled. If the inputs cannot fill a split, the tool stops.

## ExportUnarxiveSample.py (run on the HPC)

Exports a stratified paper sample of unarXive on the HPC, where the project
environment does not exist. It is one file of the Python 3.9 standard
library. No probe is needed beforehand: the script checks its inputs itself,
stops with exit code 2 and a clear message if one does not fit, and records
every check in the manifest.

### How to run it

The values in angle brackets are placeholders for your cluster; nothing in
the bundle names a real host, user or path.

1. Copy these five files together into one directory on the HPC (they are the
   whole bundle): `ExportUnarxiveSample.py`, `export_excluded_ids.txt`,
   `export_unarxive_sample.sh`, `export_unarxive_sample.sbatch` and this text.
2. `export_unarxive_sample.sbatch` names no partition and no account; set
   the partition with `SBATCH_PARTITION=<partition>` (which `sbatch` reads)
   or `sbatch --partition=<partition>`, or leave it to the cluster default.
3. Submit the job from that directory:

   ```
   FLAT_DIR=<dataset>/dataset \
   PAPERS_TSV=<release>/papers.tsv \
   CORPUS_ROOT=<release>/corpus \
   OUT_DIR="$PWD/export" \
   EXPORT_ARGS="--remote <user>@<login-node>" \
       sbatch export_unarxive_sample.sbatch
   ```

   `FLAT_DIR` directly contains the flat staging files
   `arXiv_src_<YYMM>_<NNN>.jsonl`. `PAPERS_TSV` is the release manifest.
   `CORPUS_ROOT` is the release corpus with the files `<YYYY>/<YYMM>.jsonl`;
   the corpus file of a paper is found by its month (the `source_file`
   column, which can be stale, is only a fallback). The script stops before
   any scan if the directory does not exist. If months of the frame have no
   readable record, it stops with exit code 3 and lists them; add
   `--accept-gaps` (through `EXPORT_ARGS`) only if the gaps are known and
   wanted.
   Without a scheduler, run
   `./export_unarxive_sample.sh FLAT_DIR PAPERS_TSV CORPUS_ROOT OUT_DIR` with
   the same values (and the same options, such as `--remote`).
4. When the job ends, its log `unarxive-export-<jobid>.log` prints the
   `rsync` command to run on your own machine. Send back the two output files
   and the log.

The output is byte for byte the same for any number of CPUs, so
`--cpus-per-task` and `--time` in the sbatch file may be changed freely.
Defaults: seed 42, `--m-size 1500`, `--floor 20`, `--pool-per-year 250`,
`--pool-first-year 2015`, `--pool-last-year 2024`.

### What it does

Frame. The sampling frame is `papers.tsv` (tab separated, with a header that
must contain `paper_id`, `month`, `parse` and `source_file`). The year of a
paper comes from `month` (`YYMM`, so January 2000 is `1`). A paper is
eligible if its month gives a year and it is not excluded. The `parse` column
is not filtered on; its values are counted per year. Never drawn: the citing
papers of dev207 and test89 and the 346 papers of the silver proof of
concept, all listed in `export_excluded_ids.txt` (a test checks that the list
is current; `--exclude-file`, `--exclude-labels` and `--exclude-ids` add
more). If no excluded id occurs in the frame, the script stops, because the
frame is then not the expected one.

Samples. `M` is stratified by year: a year with `N_h` eligible papers gets
`max(floor, size * N_h / N)` papers, the years above the floor rescaled so
that the total is the size, rounded by largest remainder. Its weight is
`w_h = P_h / n_h`, with `n_h` the papers written and `P_h` the eligible
papers of the year whose record can be read (see Presence below). `pool` takes a fixed number
of papers per year from 2015 to 2024. It is a separate role and is never
merged into `M`; a paper drawn for both is written once with both roles.
Within a role and a year the papers with the smallest keyed BLAKE2b hash of
seed, role and paper id are chosen, from the frame alone. If a year has fewer
eligible papers than its quota, all are taken and the shortfall is recorded;
nothing is moved to another year.

Presence. Before allocation the frame is intersected with the readable
records: the ids found in the staging files, plus, if the identity test
passed, the papers whose corpus file exists. Allocation, selection and
weights use these present counts, so a year whose staging files stop early
(such as 2018) no longer drops selected papers silently. A month of the frame
without any readable record is a coverage gap (exit code 3 unless
`--accept-gaps`).
The frame is limited to the id-years 2000 to 2024 (`--frame-first-year`,
`--frame-last-year`); 1998 and the 1990s are excluded strata, and months
outside the range are never gaps. When the coverage check stops the run, the
manifest is still written with `"status": "failed"`, the gap list, the
identity test diagnostics and the corpus resolution counted over the frame
papers that staging lacks (a diagnostic only), and the exit code is 3.

Records. The chosen records are read from the staging files (pre-matching).
Papers absent there are read from the release corpus, found by month, but only if an identity test passes first: for 2000-01, 2015-01 and 2022-01,
up to 50 papers per month that are in both inputs must have the same entry
keys and byte-identical `bib_entry_raw` and `contained_*` values. If the test
fails, those papers are left out and the gap shows as `shortfall_records`.
The matcher output (`ids`) is never copied, from either input.

Output: `unarxive_sample.jsonl.gz` has one stripped paper per line with
`year`, `month`, `parse`, `source` (`staging` or `corpus`), `roles` and
`weights` (per role). `unarxive_sample.jsonl.gz.manifest.json` holds the
seed, sizes, floor and script version; the frame (size, sha256, header, rows,
malformed and duplicate rows, excluded ids met, `parse` values per year); one
row per role and year with `read`, `excluded`, `eligible` (frame count), `present`, `target`,
`selected`, `written`, `weight` and both shortfalls; the staging files with
their sizes, the years of the frame absent from them, the schema keys seen
and the entries with a non-empty `ids` field; the identity test per month;
the corpus files read and how they resolved (`month`, `source_file`,
`unresolved`); the coverage per month (frame rows and present papers) and the
months without records; for a failed identity test, per month the keys and
fields that differ (`mismatch_diffs`, `entries_differing_per_field`); per
source the papers, entries and stripped `ids`
entries; and the sha256 of the compressed file and of the uncompressed
payload.

## ExportReleasedLinks.py (run on the HPC)

Reads one unarXive release corpus (`<release>/corpus/<YYYY>/<YYMM>.jsonl`)
read-only and, for the entries of request lists, exports the `ids` the release
stores (`open_alex_id`, `doi`, `arxiv_id`) with a join status (`found`,
`text_differs_whitespace_only`, `text_differs`, `key_missing`,
`paper_missing`). `--release` names the release and is written into every line;
`--request NAME=FILE` may be given several times and the corpus is read once.
Standard library only. The request lists come from
`tools/evaluation/ReleaseRequest.py`; `MakeReleasedDecisions.py` and
`ScoreReleased.py` (both in `tools/evaluation/`) turn the export into decisions
and score it. The record `runs/2026-11-18-silver-released/` has the commands.

## BuildSilverSet.py

Builds the masked silver set from the sample of `SamplePapers.py` and the
`resolved.jsonl` files that the `resolve_ids` step wrote for the same chunks
(run the Snakefile on the sample with `--until` the resolve step).

```
uv run --frozen python tools/dataset/BuildSilverSet.py --sample SAMPLE \
    --resolved RUN/*/resolved.jsonl --out OUT --seed 42 --per-stratum 25 \
    [--by-target] [--index INDEX --corpus-hash HASH] \
    [--verified-negatives HAND_MERGE_DIR]
```

- Label check: an entry is labelled if `resolved.jsonl` names exactly one work
  for it. An entry named twice, or whose identifiers do not name the work, is
  dropped. `silver_meta.jsonl` records the label source (`contained_doi`,
  `contained_arxiv`, `raw_doi`, `raw_arxiv`).
- Several identifiers: every identifier of an entry that is not a DOI or
  arXiv id of the gold record itself must, with `--index`, name only records
  of the gold work's version class. Otherwise the entry is dropped as
  `ids_different_works`, or as `ids_unresolved` if the index does not hold
  the identifier or no `--index` is given. A preprint and journal pair whose
  OpenAlex records share no identifier is dropped too, because it cannot be
  verified (201 entries of the 2026-11-04 set), so the set slightly
  under-represents that citation form.
- Masking: the raw string goes through `citematch.evaluation.masking` and a
  scrub of `arXiv:`, `doi:`, `e-print` and category tags. The structured
  fields `contained_arXiv_ids` and `contained_links` are written empty,
  because `resolve_ids` reads them before the text. Entries that are empty or
  show residue after masking are dropped; the manifest counts every reason.
  The scrub also removes the words "DOI. URL." of a reference style, a DOI
  broken by a space after the slash, and a cut retraction note ("retraction
  in/. 2021.12505"); the residue check flags all three.
- Quotas: at most `--per-stratum` entries per split and stratum (form and
  discipline, with `--by-target` also the rule-based target type), the ones
  with the lowest keyed hash. No resampling, no weights. The split is the one
  of the sample.
- Gold is the OpenAlex id of the resolved work. `silver_meta.jsonl` also lists all
  DOIs and arXiv ids found in the original string, for the identity-bucket
  tooling that extends the gold to all versions.
- Output: `<split>/in/<year>/<split>.jsonl` and `<split>/gold/labels.jsonl`
  (the layout of `BuildBenchmarkInput.py`, written by `citematch.evaluation.benchmark_input`),
  `strata.jsonl` (the format of `EvaluateStrata.py`: class is the rule-based
  target type, the natural negatives are class `N2` with the axis `verification`),
  `silver_meta.jsonl`, `manifest.json` (written last), and the natural negatives
  in `negatives/in/<year>/<split>.jsonl` with `negatives/cues.jsonl`. The
  negatives are unlabelled entries without any identifier that show a cue
  (in preparation, submitted, unpublished, private communication; a URL,
  software or a thesis is no cue). They are written unmasked, because they hold
  no identifier, and their strata rows say `verification: unverified`.
  `--verified-negatives DIR` takes the output directory of `HandStratum.py
  merge` and adds its judge-verified `ABSENT` items as
  `negatives/in/<year>/verified.jsonl`, with `verification: judged`; such an
  entry replaces a cue-based negative of the same id. A judged negative that
  still shows residue is left out and counted as `judged_negative_residue`.
- Version classes: `version_classes.jsonl` has one class per gold work. With
  `--index` its members are the other index records that carry a DOI or arXiv
  id of the gold record itself (`10.48550/arxiv.X` also counts as arXiv id
  `X`); identifiers of the citing strings never widen a class, so the
  scoring counts a correct twin as correct, as for dev207. Evaluate with
  `ExtendCorpus.py --from-index` and `BuildIdentityBuckets.py` over these
  classes. Without `--index` every class is the gold work alone.
- Leakage check: the written input is read back; no identifier pattern of
  `resolve_ids` may match, and with `--index` the real `resolve_entry` must
  resolve no entry. Without `--index` only the patterns are checked, and the
  manifest says so. `entries_checked` is the number of silver entries plus the
  natural negatives, each counted once.

## BuildDuplicateClasses.py

Finds duplicate records of the gold works, so that scoring can report a strict
and a duplicate-aware figure side by side. The version classes of
`BuildSilverSet.py --index` cover only twins that an identifier links; many
other wrong links point to another OpenAlex record of the same work (another
edition, a duplicate record, an unlinked preprint and journal pair).

```
uv run --frozen python tools/dataset/BuildDuplicateClasses.py \
    --labels GOLD/labels.jsonl --index-dir IDX --corpus-hash-file HASH \
    --out GOLD/duplicate_classes.jsonl [--out-report REPORT.json] [--window N]
```

An index work is a duplicate of a gold work if it has the same normalised
title (the `title_key` of the index) and the same folded surname of the first
author; the year is ignored, because editions years apart are versions of the
work (`--window N` limits the years apart). Guards: a gold work whose title has
fewer than 3 content words gets no class, nor one whose class would exceed 10
members (`DUPLICATE_MIN_TITLE_WORDS`, `DUPLICATE_MAX_CLASS_SIZE`); the report
counts both. A work without title or first author has none and is none. The output is a
separate file in the format of the version classes whose members are only the
duplicates; it is never merged into `version_classes.jsonl`. The index is read
only. The title lookup returns at most `MAX_TITLE_KEY_HITS` works per title, so
for a generic title ("introduction", "frontmatter") the class may be cut (the
tool logs a warning) and large; such classes make the duplicate-aware figure
more lenient. `EvaluateStrata.py --duplicate-classes` scores with both files.

## HandStratum.py

Builds the judged stratum: real references that the identifier-masked set
cannot cover (the old title-less style, books, chapters, theses, reports, web
pages, and natural-negative cues such as "in preparation"). The author labels
nothing; three blind judges do.

```
uv run --frozen python tools/dataset/HandStratum.py select <chunks or dirs> \
    --out OUT --seed 42 [--resolved RUN/*/resolved.jsonl] \
    [--sample-seed 42] [--keep-dev-papers]
uv run --frozen python tools/dataset/HandStratum.py merge J1.jsonl J2.jsonl J3.jsonl \
    --key OUT/key.jsonl --out MERGED [--index IDX --corpus-hash HASH]
```

Phase 1 keeps entries without arXiv id and DOI that a rule flag marks. An
entry with a DOI or arXiv id in its structured fields (`contained_links`,
`contained_arXiv_ids`), or named in a `--resolved` file, is left out, so no
entry of the silver set is on the sheet. Papers of the development split of
`SamplePapers.py` (hash of `--sample-seed`, default `--seed`, and the paper id)
are left out as well, because the pipeline is tuned on them; `--keep-dev-papers`
turns that off. It takes
a quota per flag (`HAND_FLAG_QUOTAS` in `core/constants.py`, about 300 in
total, at most 3 per paper) by the lowest keyed hash of the purpose
`hand-<flag>`, and writes `OUT/sheet.jsonl` (item id and raw string only, in a
hashed order), `OUT/JUDGE_README.md` (hand both to each judge, nothing else),
`OUT/key.jsonl` (flags and rule labels; never given to a judge) and
`OUT/manifest.json` (counts and shortfalls per flag). The tool refuses to run
into a directory that already has a sheet.

Each judge answers one `{"item_id", "verdict"}` line per item: an OpenAlex
work id `W...`, `ABSENT` (not in OpenAlex, after several searches of the public
API) or `UNSURE`. The judge name is the file name without extension.

Phase 2 keeps an item only when all three verdicts are equal. With `--index`
(and `--corpus-hash`) two different work ids count as equal when they are in
the same version class (records of the index that share a DOI or arXiv id, as
in `BuildSilverSet.py --index`); the kept id is the first judge's. Without it
only identical ids agree. A work id gives
a positive, `ABSENT` a negative of the class `N2`. Any disagreement, including
a single `UNSURE`, and a unanimous `UNSURE` are excluded. Output in `MERGED`:
`in/<year>/hand.jsonl` and `gold/labels.jsonl` (the dev207 layout, for the kept
entries), `strata.jsonl` (the format of `EvaluateStrata.py`: a positive has the
rule target as its class, the axes are `form` and `flag`; a negative has the
class `N2`), `disagreements.jsonl` (with each judge's verdict) and
`agreement.json` (pairwise agreement, Fleiss' kappa, unanimity share, counts
per flag). The version classes and identity buckets that `EvaluateStrata.py`
needs are not written; build them for the kept gold works as for dev207.

## ClassifyEntries.py

Describes the reference strings of sampled papers with the rule axes (see the
module docstring). Entries without a non-blank raw string are skipped, so the
tool sees fewer entries than a plain count of `bib_entries`; the report field
`n_blank_entries_skipped` holds the difference. With `--llm-per-stratum N` a
subsample of N entries per rule-predicted class is labelled by the model; with
`--sheet-only` in addition the subsample is only drawn and the blinded sheet
`handcheck_sheet.csv` and the key `handcheck_key.json` are written without any
model call, so that judges can label the sheet independently. The drawn entries
are the same as in a model run with the same seed.

## SearchOpenAlex.py

A read-only command-line search over the local OpenAlex index, for judges who
label reference strings by hand; it replaces the rate-limited public API. It
calls only the index search and the record lookup, no pipeline decision code.
The index is opened from `--index-dir`, or, without it, from the directory in
the environment variable `CITEMATCH_INDEX_DIR`; one of the two is required.
The corpus hash is read from `corpus_hash.txt` of that
directory, or from the file given with `--corpus-hash-file`.

- `search "<title words>" [--year Y] [--author SURNAME] [-n 10]`: title BM25
  search; keeps works within one year of `Y` and with an author of that surname.
- `biblio --volume V --page P [--year Y]`: works with this volume and first page.
- `work W123...` and `doi 10.xxxx/...`: the full stored record.

Each candidate is one plain-text block that starts with its work id. The exit
code is 1 if nothing was found.

## PerturbStrings.py

Builds a robustness set from real masked silver test strings: how much does the
accuracy fall when a string carries a controlled mistake? The gold labels stay
as they are; the set is never pooled with a benchmark.

```
uv run --frozen python tools/dataset/PerturbStrings.py \
    --chunks runs/.../silver/test/in/*/test.jsonl \
    --labels runs/.../silver/test/gold/labels.jsonl \
    --strata runs/.../silver/strata.jsonl --out OUT --seed 42 --entries 300 \
    --extraction-cache runs/.../chain/llm-cache \
    --llm-cache-dir LLM_CACHE --endpoint https://llm.scads.ai/v1
```

- Subsample: about `--entries` entries, stratified by the silver class (each
  class at least `PERTURB_MIN_PER_CLASS`), the lowest keyed hashes of the purpose
  `perturb-sample`. Every later choice is a keyed hash of seed, variant and
  entry id; there is no random number generator.
- Variants (family, severity): `title_typo` (3 and 8 percent of the letters),
  `title_words` (one word dropped; a quarter dropped and two pairs swapped),
  `title_truncated` (70 and 40 percent of the words), `authors` (first
  surname misspelled; "et al." after the first author), `year` (moved by one
  and by two), `venue` (abbreviated; replaced by a wrong plausible one), `ocr`
  (confusions in 2 and 6 percent of the characters, plus word-space edits),
  `title_removed` (severity 1 only) and `restyle` (severity 1: another citation
  style; 2: abbreviations, initials, "et al."). `base` holds the unperturbed
  entries. The rates are `PERTURB_*` in `core/constants.py`.
- Spans (title, first author, year, venue) come from the cached extraction
  (`--extraction-cache`, the cache of the production chain, read only) and are
  searched in the string; without a cached answer only a quoted title and the
  last year are found. An entry whose span is missing is skipped for that
  variant; the manifest counts each reason.
- Restyle goes through the caching extraction client. Live mode (`--endpoint`)
  reads the key from `SCADS_API_KEY`; `--cache-only` replays from
  `--llm-cache-dir` and counts a miss as `llm_unavailable`; `--no-llm` leaves
  the family out. A rewrite with a number that the original lacks, an identifier
  pattern or an odd length is skipped and counted. Requests: one per sampled
  entry and restyle severity.
- Output: `<variant>/in/<year>/<variant>.jsonl`, `<variant>/gold/labels.jsonl`,
  `<variant>/strata.jsonl` (class `family/severity`; axes `family`,
  `severity`, `silver_class`, `source_entry`), `sample.jsonl`, `examples.md`
  (three entries per family) and `manifest.json` (counts, skip reasons,
  hashes, commit; written last). A perturbed entry is `paper#key~variant`.
  The tool refuses a directory that has a manifest.

## FetchTypeSample.py

```
CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/FetchTypeSample.py \
    --labels runs/.../silver/dev/gold/labels.jsonl \
    --labels runs/.../silver/test/gold/labels.jsonl --out OUT [--offline]
```

Draws a seeded sample of OpenAlex works per work type from the public API, as
targets for a synthetic reference set, because the local corpus carries no
work type. The classes are journal, conference, arXiv preprint, book chapter,
thesis, report and software, data or web; their OpenAlex types and targets are
constants in `core/constants.py`.

- Field mix: 300 silver gold works, chosen by a keyed hash with seed 42, are
  looked up by id; the share of their main research fields splits every class.
- Sample: per class and field, the OpenAlex `sample` parameter with seed 42
  draws four times the target times the field share. Every work has at least
  one citation. Journal and conference differ by the type of the primary
  source. An arXiv preprint is dropped when a location is a journal or a
  conference or its DOI is not an arXiv DOI.
- Presence: the local index is opened read-only, and only works it contains
  are kept. A class with fewer than twice its target present gets up to three
  further rounds with seeds 43 to 45.
- Outputs: `cache/` (gzipped raw responses keyed by the SHA-256 of the URL),
  `requests.jsonl`, `field_mix.json`, `selected/<class>.jsonl`, `counts.json`.
  A second run replays the cache; `--offline` turns a cache miss into an
  error. The User-Agent is generic, no contact address is sent, and the key
  is read only from `OPENALEX_API_KEY` and never stored.

## SampleSyntheticTargets.py

```
CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/SampleSyntheticTargets.py \
    --type-sample runs/.../type-sample --out OUT [--workers 8]
```

Selects the targets of the synthetic set from the type sample of
`FetchTypeSample.py`, spread evenly over the bins of near-neighbour closeness
named in `SYNTH_TARGET_BINS` (B0 and B1; targets with a near-identical
look-alike in B2 or B3 are not drawn, because such a look-alike is often the
same work). The rules are in `module/citematch/evaluation/closeness.py`.

- Neighbours: the works with the exact title key of the target plus the 50
  best BM25 hits for its title in the local index (read-only).
- Version set: the target, every work sharing a normalised DOI or arXiv id
  with a member (an arXiv DOI counts as its arXiv id), and every neighbour that
  is a duplicate record of a member (person author sets overlap by at least
  80 % of the smaller set, keyed by surname, with organisations left out, or
  one author set is unknown: empty, without a Latin letter, or organisations
  only, if both titles have at least three content words; years at most three
  apart; content-word title Jaccard at least 0.9), plus every neighbour whose
  DOI extends a member DOI after a dot or a slash (a supplement), closed
  transitively. A record that joined only through an unknown author set is not
  searched for further duplicates.
- Closeness: the highest content-word Jaccard of the target title with a
  neighbour outside the version set. Bins: B0 below 0.5, B1 from 0.5 to below
  0.8, B2 from 0.8 with another first author, B3 from 0.8 with the same first
  author.
- Selection: each class target is split equally over the selected bins (the
  remainder goes to the lowest first); each bin draws by a keyed BLAKE2b hash
  with seed 42. A short bin yields what it has and passes the gap to the next
  lower selected bin, so the class total holds.
  Within each class and bin, a keyed half (rounded up) is present, the rest
  absent. Works whose title has no content word are left out.
- Outputs: `pool.jsonl` (every measured work; the measurement resumes from
  it), `targets.jsonl` (entry id, work id, class, bin, closeness, presence,
  neighbour) and `shares.json` (bin counts and shares per class in the pool and
  the selection; quota, available and drawn per class and selected bin).
  Entry ids are `synth-NNNN#bK` in keyed order, ten per paper. The index is
  needed only while `pool.jsonl` lacks some works.

## FitStringProfiles.py

Measures the noise profile of every real donor string of the silver dev split,
for rendering synthetic references that copy the profile of one donor of the
same class, era and discipline. It reads only the dev split and stops on an
entry of another split. No request is made.

```
uv run --frozen python tools/dataset/FitStringProfiles.py \
    --silver runs/.../silver --resolved runs/.../resolve_ids/dev \
    --sample runs/.../sample/unarxive_sample.jsonl.gz --out OUT
```

- Donors: the masked dev entries of the forms `titled` and
  `titleless_journal`; the other forms are counted in the summary.
- Each string is aligned with the gold work of its resolved identifier: title
  status (verbatim, case changed, subtitle dropped, truncated, formula, word
  edits, missing) and typo rate; author format, authors found and "et al.";
  venue status (full, abbreviated, dropped, lost to a macro, no gold); year,
  volume and first page present; LaTeX residue and formula placeholders; the
  cuts of the masking (counted on the original string of `--sample`) and the
  artefacts they left.
- Output: `profiles.jsonl` (features only, no text of the strings),
  `summary.json` (rates overall, per class × era, and per class × era ×
  discipline cell, with a fallback to class × era and then class for cells of
  fewer than `PROFILE_MIN_CELL_DONORS` donors; the level is recorded) and
  `manifest.json`.

## FabricateAbsent.py

```
SCADS_API_KEY=... CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/FabricateAbsent.py \
    --targets runs/.../targets --cache runs/.../fabricated/llm-cache \
    --out OUT [--endpoint <service address>] [--workers 8] [--seed 42]
```

Builds, for every absent target of `SampleSyntheticTargets.py` (a slot with
its class and bin), a cited work that does not exist. The target work is the
seed T. The rules are in `module/citematch/evaluation/fabricate.py`.

- Donor work U: a keyed choice among the pool works of the same class that
  are no target, have a year and another first-author surname than T. The
  fabricated work takes U's authors, year, venue and volume.
- Pages and identifiers: U's first page gets a keyed new number of the same
  shape (prefix, zero padding, page count kept), redrawn until no indexed
  work has the same volume, first page and first-author surname (any venue);
  the check is recorded per slot. A DOI or arXiv id is drawn only if U has
  one, with new digits after the DOI prefix or the arXiv year and month, and
  must be unknown to the index. The generator masks them like real ones.
- Title: the language model (`FABRICATE_MODEL`, the default extractor's
  Gemma) rewrites T's title with `FABRICATE_PROMPT` into the title of a
  different paper of the same field. The title is kept if its closeness to
  the whole index (exact-title and 50 BM25 candidates, T included) lands in
  the slot's bin and stays below 0.8. Otherwise a second request adds the
  bin sentence of `FABRICATE_RETRY_SENTENCES`, and after that up to 20 keyed
  word substitutions of T's title are tried; a slot none of them fills stops
  the run.
- Language model: every answer is cached in `--cache` (the answer cache of
  the extraction step). With `--endpoint` a missing answer is asked, with
  the key from `SCADS_API_KEY` only; without it the cache alone is used and a
  miss stops the run, so a rerun gives the same bytes.
- Outputs: `fabricated.jsonl` (per slot the seed, the donor work, the title
  path, the closeness and neighbour of the kept title, every attempt, the
  page check and the work), `counts.json` (slots per path, overall and per
  class and bin) and `manifest.json` (seed, model, prompts, commit, corpus
  hash, input and output hashes; written last).

## GenerateSynthetic.py

```
CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/GenerateSynthetic.py \
    --targets runs/.../targets --profiles runs/.../profiles \
    --fabricated runs/.../fabricated --out OUT [--seed 42]
```

Turns every target of `SampleSyntheticTargets.py` into one raw reference
string, written with the noise of one donor profile of `FitStringProfiles.py`:
a present target with the metadata of its work from the local index
(read-only), an absent target with its fabricated work of
`FabricateAbsent.py`. The rules are in
`module/citematch/evaluation/synthetic.py`. No request, no language model,
and the same seed gives the same bytes.

- Donor: a keyed hash picks one donor of the target's class among those
  whose citing paper is not older than the target work (a target younger than
  every donor takes the donors of the latest citing year). All of the
  donor's features are applied: title status and typo rate, author format,
  share of listed authors and "et al.", venue full, abbreviated (ISO 4 style),
  dropped or lost to a macro (an empty slot), year, volume and pages, LaTeX
  residue and one formula placeholder.
- Field order: the profiles do not record it. Without a title the string
  takes the old physics style (surname-first formats: authors, year, venue);
  with a title a keyed hash picks one of two styles per author format (APS or
  IEEE for initials first, APA or Harvard for surname first, ACM or IEEE for
  full names). A thesis says "PhD thesis", a report "Technical Report".
- Masking: the identifiers that the donor's masking cut are written with the
  target's own DOI or arXiv id, together with the donor's artefact words
  (`arXiv preprint`, `DOI`, `URL`, ...), and the string is then masked with
  the rule of the silver set (`mask_like_silver` in
  `citematch.evaluation.masking`). A string that still shows an identifier
  stops the run.
- Outputs: `in/<year>/synth.jsonl` (silver input layout; the year is the
  latest citing year of the donors of a paper), `gold/labels.jsonl` (present
  entries only), `gold/expected.jsonl` (every entry, the target work or
  `unlinked`), `strata.jsonl` (`class` is `<type>|<bin>|<presence>`, the axes
  keep the parts and the donor's era and discipline), `records.jsonl` (donor
  id, style, applied features and the artefacts found in the masked string;
  for an absent entry also the fabricated work, seed, donor work and path),
  `counts.json` and `manifest.json` (seed, commit, corpus hash, input and
  output hashes; written last). The tool refuses a directory that has a
  manifest.
- Gap set (`--twins 300`): draws 300 silver dev references (the donors of
  the profiles; the test split is never read) per class in the shares of the
  targets, and renders each gold work again with the profile of another donor
  of its class (never the reference itself), masked the same way. Entry ids
  are `twin-NNNN#bK` with the bin `unbinned`; all are present, so no
  fabricated work is needed. `sources.jsonl` maps each twin to its silver entry, which
  `records.jsonl` also names as `source`, and `silver_entries.txt` lists the
  300 silver entries for scoring the real strings on the same works.
