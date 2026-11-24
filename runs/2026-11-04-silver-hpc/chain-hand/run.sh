#!/bin/sh
# H2: production Gemma chain on the judged stratum of the HPC sample. Copy of
# runs/2026-11-03-silver-poc/chain-hand/run.sh with: this record's paths, the
# answer store cache_store: sqlite seeded in "prepare" from the Gemma caches of
# the POC record, and a sheet mode. Before the judges' verdicts exist
# (no hand/merged), "prepare" builds an unlabelled input of all sheet items
# (MakeSheetInput.py, chunk "sheet"), so "run" extracts them now; "evaluate"
# then has nothing to score. After HandStratum merge, rerun "prepare" (input from
# hand/merged via MakeInput.py, a new workdir) and "run": every answer replays
# from the store. Run from the repository root root:
#
#   sh runs/2026-11-04-silver-hpc/chain-hand/run.sh prepare   # no key, no LLM call
#   sh runs/2026-11-04-silver-hpc/chain-hand/run.sh dry       # Snakemake dry run
#   SCADS_API_KEY=... sh runs/2026-11-04-silver-hpc/chain-hand/run.sh run
#   CACHE_ONLY=1 sh .../run.sh prepare; sh .../run.sh run   # replay, no key
#   sh runs/2026-11-04-silver-hpc/chain-hand/run.sh evaluate  # after the merge
#
set -e
R=runs/2026-11-04-silver-hpc
POC=runs/2026-11-03-silver-poc
C=$R/chain-hand
OPENALEX=${OPENALEX:?set OPENALEX to the works directory}
INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
ROOT=$(pwd)
SNAKE=".venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 15"
CT=chain_exact_title+title_bm25+biblio
CONFIG=$C/config.yaml
stage=${1:?usage: run.sh prepare|dry|run|evaluate}

workdir() { cat "$C/workdir.txt"; }

case $stage in
prepare)
  unset SCADS_API_KEY OPENALEX_API_KEY
  # 1. Inputs from the judged hand stratum (in/, gold/, strata.jsonl,
  #    distribution.json; version classes come from the index), or, before
  #    the merge, all sheet items unlabelled (in/<year>/sheet.jsonl).
  # The sheet input has its own directory, so a later prepare from the merge
  # never sees a stale sheet chunk; inputdir.txt names the one in use.
  if [ -d $R/hand/merged ]; then
    echo "$C/input" > "$C/inputdir.txt"
    uv run --frozen python $C/MakeInput.py $R/hand/merged $C/input $IDX \
      $R/inputs/corpus_hash.txt
  else
    echo "no hand/merged yet: sheet mode (extraction of all sheet items)"
    echo "$C/input-sheet" > "$C/inputdir.txt"
    python3 $C/MakeSheetInput.py $R/hand/key.jsonl $C/input-sheet
  fi
  # 2. A fresh working directory and the config (absolute paths; no key in it).
  W=$(mktemp -d "$WORKROOT/run-hpchand-XXXXXX")
  echo "$W" > "$C/workdir.txt"
  mkdir -p "$C/llm-cache"
  # 3. Seed the SQLite answer store with the Gemma answers of the POC record.
  for src in chain chain-hand chain-robust chain-synth; do
    uv run --frozen python tools/ImportLlmCache.py --src $POC/$src/llm-cache \
      --dst $C/llm-cache
  done
  {
    echo "# gemma production chain on the HPC judged stratum. Live extraction:"
    echo "# the key comes from SCADS_API_KEY; answers are cached in llm-cache."
    echo "in_dir: $ROOT/$(cat $C/inputdir.txt)/in"
    echo "out_dir: $W/out/$CT/run"
    echo "openalex: $OPENALEX"
    echo "extract:"
    echo "  prompt_version: 1"
    echo "  model: google/gemma-4-26B-A4B-it"
    echo "  cache_dir: $ROOT/$C/llm-cache"
    echo "  cache_store: sqlite"
    # CACHE_ONLY=1: no endpoint, so a cache miss is an error row and the model
    # is never asked (replay of the sheet-mode answers after the merge).
    if [ -z "$CACHE_ONLY" ]; then echo "  endpoint: https://llm.scads.ai/v1"; fi
    echo "top_k: 50"
    echo "use_resolve_ids: false"
    echo "max_error_ratio: 0.0"
    echo "keep_top_k: true"
    echo "log_level: info"
    echo "index_cache_dir: $INDEX_CACHE"
    echo "index_threads: 15"
    echo "steps:"
    echo "  - retrieval: exact_title"
    echo "  - retrieval: title_bm25"
    echo "  - retrieval: biblio"
  } > "$CONFIG"
  ;;
dry)
  unset SCADS_API_KEY OPENALEX_API_KEY
  $SNAKE all -n -d "$(workdir)" --configfile "$CONFIG"
  ;;
run)
  if grep -q "endpoint:" "$CONFIG"; then
    : "${SCADS_API_KEY:?set SCADS_API_KEY in the environment}"
  else
    unset SCADS_API_KEY OPENALEX_API_KEY
  fi
  W=$(workdir)
  mkdir -p "$C/logs" "$C/pipeline"
  # Everything this stage prints goes to logs/run.log (the Snakemake output of
  # each step is in logs/index.log, extract.log and chain.log).
  exec >> "$C/logs/run.log" 2>&1
  echo "run: start $(date)"
  # Index, prep and extraction first, so that an error row stops the run
  # before the retrieval; then the whole chain.
  $SNAKE results/index -d "$W" --configfile "$CONFIG" > "$C/logs/index.log" 2>&1
  # One extraction at a time (-c 1): six parallel chunks got HTTP 429 from the
  # model service, and max_error_ratio 0.0 halts on any such row. Cached
  # answers replay, so a rerun continues where the last one stopped.
  .venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 1 $(for f in $(cat $C/inputdir.txt)/in/*/*.jsonl; do
      y=$(basename $(dirname $f)); c=$(basename $f .jsonl)
      echo results/extract/$y/$c/extractions.jsonl
    done) -d "$W" --configfile "$CONFIG" > "$C/logs/extract.log" 2>&1
  if grep -l '"status": "error"' "$W"/results/extract/*/*/extractions.jsonl; then
    echo "error rows in the extractions" >&2; exit 1
  fi
  $SNAKE all -d "$W" --configfile "$CONFIG" > "$C/logs/chain.log" 2>&1
  echo "run: done $(date)"
  rsync -a --exclude index "$W/results/" "$C/pipeline/"
  ;;
evaluate)
  unset SCADS_API_KEY OPENALEX_API_KEY
  P=$C/pipeline
  E=$C/evaluation
  G=$C/input/gold
  # Version classes: per gold work its other records in the index, so that a
  # correct journal or preprint twin scores correct, as in dev207
  # (input/gold/version_classes.jsonl, written by MakeInput.py).
  CLASSES=$G/version_classes.jsonl
  HASH=$R/inputs/corpus_hash.txt
  mkdir -p $E
  # 0. Duplicate classes of the gold works (tools/dataset/BuildDuplicateClasses.py):
  #    other index records with the same title, first author and a year within
  #    two. A separate file; scoring reports strict and duplicate-aware.
  uv run python tools/dataset/BuildDuplicateClasses.py --labels $G/labels.jsonl \
    --index-dir $IDX --corpus-hash-file $HASH --out $G/duplicate_classes.jsonl \
    --out-report $G/duplicate_classes.report.json
  # The glob patterns below stay literal if "run" did not finish.
  ls $P/$CT/*/hand/decisions.jsonl > /dev/null || {
    echo "no chain results in $P: run the stage run first" >&2; exit 1; }
  # Positives (chunk hand) alone for Evaluate.py: every entry has a label.
  POS_ENTRIES=$(echo $P/prep/*/hand/entries.jsonl)
  POS_DEC=$(echo $P/$CT/*/hand/decisions.jsonl)
  POS_RET=$(echo $P/$CT/*/hand/retrievals.jsonl)
  ALL_ENTRIES="$POS_ENTRIES $(echo $P/prep/*/n2/entries.jsonl)"
  ALL_DEC="$POS_DEC $(echo $P/$CT/*/n2/decisions.jsonl)"
  ALL_RET="$POS_RET $(echo $P/$CT/*/n2/retrievals.jsonl)"
  # 1. Extended corpus over every candidate and decision, records from the
  #    index (--from-index), and identity buckets: every DOI and arXiv id found
  #    in the original string puts its version into the bucket of the gold work.
  uv run python tools/openalex/ExtendCorpus.py --corpus data/dev207/corpus/works.jsonl \
    --index-dir $IDX --corpus-hash-file $HASH --from-index \
    --decisions $ALL_DEC --retrievals $ALL_RET --labels $G/labels.jsonl \
    --classes $CLASSES --out $E/works-extended.jsonl
  gzip -nf $E/works-extended.jsonl
  uv run python tools/openalex-subset/BuildIdentityBuckets.py \
    --corpus $E/works-extended.jsonl.gz --labels $G/labels.jsonl \
    --classes $CLASSES --gold-source $G/gold_source.jsonl \
    --out $E/buckets.jsonl
  SCORE="--labels $G/labels.jsonl --classes $CLASSES --buckets $E/buckets.jsonl"
  # 2. Accuracy and recall on the positives.
  uv run python tools/evaluation/Evaluate.py --entries $POS_ENTRIES \
    --decisions $POS_DEC $SCORE --out $E/metrics-chain.json
  uv run python tools/evaluation/EvaluateRecall.py --entries $POS_ENTRIES \
    --retrievals $POS_RET --decisions $POS_DEC $SCORE --out $E/recall-chain.json
  # 3. Per judged flag (class = old_style, book_chapter, thesis, report, web,
  #    negative_cue) with the N2 false-link rate of the verified negatives. The
  #    hand stratum is a quota sample: the distribution is the share of each flag
  #    among the kept positives, so "overall" is the pooled accuracy and the
  #    per-class rows and the false-link rate are what count.
  uv run python tools/evaluation/EvaluateStrata.py --entries $ALL_ENTRIES \
    --decisions $ALL_DEC $SCORE --strata $C/input/strata.jsonl \
    --distribution $C/input/distribution.json \
    --class-axis flag --duplicate-classes $G/duplicate_classes.jsonl \
    --works $E/works-extended.jsonl.gz \
    --out $E/strata-chain.json > $E/strata-chain.txt
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
