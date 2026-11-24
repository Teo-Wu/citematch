# By-hand tools

The scripts below `tools/` run by hand, around the pipeline and never inside
it. Nothing imports them, and they do not import each other. There is one
folder per job; the `README.md` of each folder lists its tools in the order
in which they are used. Run them from the repository root, for example
`uv run --frozen python tools/evaluation/Evaluate.py --help`.

- `openalex-subset/`: the small local development benchmark: benchmark input,
  the small OpenAlex subset and its identity buckets.
- `openalex/`: the full OpenAlex data: download and projection, and the
  extended corpus that a full-index run needs for its identity buckets.
- `dataset/`: samples of unarXive papers, what their reference strings look
  like (`ClassifyEntries.py`) and the silver, judged, robustness and
  synthetic sets (`BuildSilverSet.py`, `BuildDuplicateClasses.py`,
  `HandStratum.py`, `SearchOpenAlex.py`, `PerturbStrings.py`, and for the synthetic set of generated references
  `FetchTypeSample.py`, `SampleSyntheticTargets.py`, `FitStringProfiles.py`,
  `FabricateAbsent.py` and `GenerateSynthetic.py`).
- `evaluation/`: scoring (also per silver stratum, `EvaluateStrata.py`),
  paired statistics, recall, step analysis, gold coverage and timing.
- `plots/`: the figures of recorded runs and of the thesis.
- `provenance/`: how the shipped files under `data/` were made, among them
  the gold labels and the adjudication sheets.
- `ablation/`: single ablation experiments (`GrobidExtract.py`).
- `index-builder/`: the Rust program that builds the search index; the
  Snakefile compiles and runs it.

One file sits directly in `tools/`:

- `ImportLlmCache.py` imports a legacy answer cache into SQLite.
