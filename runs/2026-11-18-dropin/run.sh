#!/bin/sh
# Drop-in record: citematch as it runs in real use on dev207 and test89, with
# the reference text UNMASKED (identifiers kept), use_resolve_ids true, the
# extractor Gemma and the chain exact_title + title_bm25 + biblio. Run from
# the repository root.
#
#   sh runs/2026-11-18-dropin/run.sh prepare            # inputs, no key, no network
#   SCADS_API_KEY=... OPENALEX=... INDEX_CACHE=... WORKROOT=... \
#     sh runs/2026-11-18-dropin/run.sh run [dev207|test89]
#   sh runs/2026-11-18-dropin/run.sh evaluate [dev207|test89]
#   sh runs/2026-11-18-dropin/run.sh breakdown [dev207|test89]   # offline, after evaluate
#
# The key is read from the environment variable SCADS_API_KEY only. OPENALEX is
# the OpenAlex data of release 2026-10-14 (works-v6), INDEX_CACHE the index
# cache that holds the entry 634d4392... , WORKROOT a scratch directory.
# Output of run: runs/2026-11-18-dropin/pipeline/<set>/ (results/ without the
# index link). Output of evaluate: evaluation/<set>/.
set -e
N=runs/2026-11-18-dropin
CT=chain_exact_title+title_bm25+biblio
CHUNKS="2005 2012 2018 2022"
stage=${1:?usage: run.sh prepare | run [set] | evaluate [set] | breakdown [set]}
SETS=${2:-"dev207 test89"}
ROOT=$(pwd)

gold_file() { case $1 in dev207) echo gold_dev_seed42 ;; test89) echo gold_test_seed42 ;; esac; }

case $stage in
prepare)
  for s in $SETS; do
    uv run --frozen python tools/dataset/UnmaskEntries.py --in-dir data/$s/in \
      --gold data/$s/gold/source/$(gold_file $s).jsonl --out-dir $N/inputs/$s/in
  done
  ;;
run)
  : "${SCADS_API_KEY:?SCADS_API_KEY is not set: export it, the run calls the LLM}"
  OPENALEX=${OPENALEX:?set OPENALEX to the works-v6 directory}
  INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
  WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
  SNAKE=".venv/bin/snakemake -s Snakefile -c 15"
  mkdir -p $N/logs $N/pipeline
  W=$(mktemp -d "$WORKROOT/run-dropin-XXXXXX")
  for s in $SETS; do
    mkdir -p "$W/$s" $N/inputs/llm-cache-$s
    cfg=$W/$s.yaml
    sed -e "s|<repo>|$ROOT|g" -e "s|<openalex-root>/works-v6|$OPENALEX|" \
      -e "s|<openalex-root>/index-cache|$INDEX_CACHE|" -e "s|<work>|$W|g" \
      $N/config/$s-$CT.yaml > "$cfg"
    # Prepare: index, entries and resolved works (no LLM call yet).
    $SNAKE results/index \
      $(for y in $CHUNKS; do echo results/prep/$y/$s/entries.jsonl results/resolve_ids/$y/$s/resolved.jsonl; done) \
      -d "$W/$s" --configfile "$cfg" > $N/logs/$s-prepare.log 2>&1
    $SNAKE all -d "$W/$s" --configfile "$cfg" > $N/logs/$s-$CT.log 2>&1
    # Any error row is a failed call or a malformed answer: the run must fail.
    if grep -l '"status": "error"' "$W"/$s/results/extract/*/$s/extractions.jsonl; then
      echo "error rows in the $s extractions" >&2; exit 1
    fi
    mkdir -p $N/pipeline/$s
    rsync -a --exclude index "$W/$s/results/" $N/pipeline/$s/
  done
  echo "work directory: $W"
  ;;
evaluate)
  unset SCADS_API_KEY OPENALEX_API_KEY
  INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
  IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
  ALIAS=runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv
  for s in $SETS; do
    E=$N/evaluation/$s
    D=data/$s
    P=$N/pipeline/$s
    HASH=$P/corpus_hash.txt
    ENTRIES=$(echo $P/prep/*/$s/entries.jsonl)
    DEC=$(echo $P/$CT/*/$s/decisions.jsonl)
    RET=$(echo $P/$CT/*/$s/retrievals.jsonl)
    mkdir -p $E
    # 1. Extended corpus and identity buckets. dev207 as in the masked record
    # of 2026-11-08 (rework4: its frozen corpus, version groups); test89 as in the
    # record of 2026-11-08 (empty base corpus, adjudicated verdicts, version
    # groups).
    case $s in
    dev207)
      BASE=$D/corpus/works.jsonl
      VERDICTS=$D/gold/source/version_classes_final.jsonl
      GROUPS_OUT="--out-version-groups $E/version-groups.jsonl"
      GROUPS_IN="--version-groups $E/version-groups.jsonl" ;;
    test89)
      BASE=$(mktemp --suffix=.jsonl)
      VERDICTS=runs/2026-10-18-test89-final/inputs/author-verdicts-2026-10-17/version_classes_adjudicated.jsonl
      GROUPS_OUT="--out-version-groups $E/version-groups.jsonl"
      GROUPS_IN="--version-groups $E/version-groups.jsonl" ;;
    esac
    uv run --frozen python tools/openalex/ExtendCorpus.py --corpus $BASE \
      --index-dir $IDX --corpus-hash-file $HASH --from-index \
      --decisions $DEC --retrievals $RET --labels $D/gold/labels.jsonl \
      --classes $D/gold/version_classes.jsonl --out $E/works-extended.jsonl
    gzip -nf $E/works-extended.jsonl
    uv run --frozen python tools/openalex-subset/BuildIdentityBuckets.py \
      --corpus $E/works-extended.jsonl.gz --labels $D/gold/labels.jsonl \
      --classes $D/gold/version_classes.jsonl \
      --gold-source $D/gold/source/$(gold_file $s).jsonl \
      --verdicts $VERDICTS --out $E/buckets.jsonl $GROUPS_OUT > $E/buckets.txt
    # 2. Accuracy and recall, version-aware, with the alias map and buckets.
    SCORE="--labels $D/gold/labels.jsonl --classes $D/gold/version_classes.jsonl \
      --buckets $E/buckets.jsonl $GROUPS_IN --alias-map $ALIAS"
    uv run --frozen python tools/evaluation/Evaluate.py --entries $ENTRIES \
      --decisions $DEC $SCORE --out $E/metrics.json
    uv run --frozen python tools/evaluation/EvaluateRecall.py --entries $ENTRIES \
      --retrievals $RET --decisions $DEC $SCORE --out $E/recall.json
    # 3. How many entries ResolveIds decided (one resolved row per entry).
    resolved=$(cat $P/resolve_ids/*/$s/resolved.jsonl | wc -l)
    total=$(cat $ENTRIES | wc -l)
    echo "$s: ResolveIds decided $resolved of $total entries" | tee $E/resolve_ids.txt
  done
  ;;
breakdown)
  # Per-entry breakdown of the drop-in result and its pairing with the masked
  # chain of the record of 2026-11-08 (rework4, Gemma). No network, no key.
  ALIAS=runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv
  for s in $SETS; do
    E=$N/evaluation/$s
    P=$N/pipeline/$s
    M=runs/2026-11-08-rework4-$s
    case $s in dev207) EXPECT="200 3 4" ;; test89) EXPECT="89 0 0" ;; esac
    uv run --frozen python tools/evaluation/DropinBreakdown.py --name $s \
      --entries $P/prep/*/$s/entries.jsonl --labels data/$s/gold/labels.jsonl \
      --classes data/$s/gold/version_classes.jsonl --alias-map $ALIAS \
      --dropin-decisions $P/$CT/*/$s/decisions.jsonl \
      --dropin-steps $P/$CT/*/$s/steps.jsonl \
      --dropin-buckets $E/buckets.jsonl \
      --dropin-version-groups $E/version-groups.jsonl \
      --masked-decisions $M/pipeline/gemma/$CT/*/$s/decisions.jsonl \
      --masked-steps $M/pipeline/gemma/$CT/*/$s/steps.jsonl \
      --masked-buckets $M/evaluation/buckets.jsonl \
      --masked-version-groups $M/evaluation/version-groups.jsonl \
      --expect-dropin $EXPECT --out-json $E/breakdown.json --out-txt $E/breakdown.txt
  done
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
