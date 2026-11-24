#!/bin/sh
# The extractor comparison on the whole HPC silver test split
# (runs/2026-11-04-silver-hpc/chain-test/input/in: 29,196 entries, 28,857
# positives and 339 N2 negatives). Three extractors in the production chain
# exact_title -> title_bm25 -> biblio with resolve_ids off:
#
#   gemma   google/gemma-4-26B-A4B-it; the decisions are those of the F5c
#           record (runs/2026-11-08-f5c-silver/chain-test, current code,
#           cache-only); this record only scores them.
#   llama   meta-llama/Llama-3.3-70B-Instruct; the answers are requested once
#           (stage "llm") into the answer store llama/llm-cache of this record,
#           and the chain then replays them cache-only (stage "chain llama").
#   grobid  GROBID 0.8.2 without consolidation (tools/ablation/GrobidExtract.py);
#           the TEI replies are kept in grobid/grobid-cache.tar.gz of this
#           record (unpacked, grobid/grobid-cache is the cache directory).
#
# OPENALEX (works-v6) and WORKROOT (scratch, stages llm and chain) and
# INDEX_CACHE (with entry 634d4392...) are set by the caller; the index is
# only read. Every stage starts
# in a fresh working directory below WORKROOT. Run from the repository root:
#
#   SCADS_API_KEY=... sh runs/2026-11-08-silver-extractors-full/run.sh llm
#   sh runs/2026-11-08-silver-extractors-full/run.sh chain llama
#   GROBID_URL=http://127.0.0.1:8070 \
#     sh runs/2026-11-08-silver-extractors-full/run.sh chain grobid
#   sh runs/2026-11-08-silver-extractors-full/run.sh evaluate
#
# Stage "llm" is the only one that sends model requests. It reads the key
# from SCADS_API_KEY in the environment (never from a file), is cache-first and
# can be repeated after an interruption: answers already in the store are not
# requested again. It stops with an error if any extraction row is an error
# row; repeating it then requests only what is still missing. All other stages
# unset the key and run without an endpoint.
set -e
N=runs/2026-11-08-silver-extractors-full
R=runs/2026-11-04-silver-hpc
IN=$R/chain-test/input/in
CT=chain_exact_title+title_bm25+biblio
LLAMA=meta-llama/Llama-3.3-70B-Instruct
ENDPOINT=https://llm.scads.ai/v1
ROOT=$(pwd)
INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
SNAKE=".venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c 15"
stage=${1:?usage: run.sh llm | chain llama|grobid | evaluate}
case $stage in
llm|chain)
  OPENALEX=${OPENALEX:?set OPENALEX to the works directory}
  WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
  ;;
esac

# config FILE OUT_DIR MODEL CACHE_DIR [ENDPOINT]: the production config.
config() {
  {
    echo "# production chain on the HPC silver test split (extractor comparison)."
    echo "in_dir: $ROOT/$IN"
    echo "out_dir: $2"
    echo "openalex: $OPENALEX"
    echo "extract:"
    echo "  prompt_version: 1"
    echo "  model: $3"
    echo "  cache_dir: $4"
    echo "  cache_store: sqlite"
    if [ -n "$5" ]; then echo "  endpoint: $5"; fi
    echo "top_k: 50"
    echo "use_resolve_ids: false"
    echo "max_error_ratio: ${RATIO:-0.0}"
    echo "keep_top_k: true"
    echo "log_level: info"
    echo "index_cache_dir: $INDEX_CACHE"
    echo "index_threads: 15"
    echo "steps:"
    echo "  - retrieval: exact_title"
    echo "  - retrieval: title_bm25"
    echo "  - retrieval: biblio"
  } > "$1"
}

# The extraction targets of every chunk of the split.
extract_targets() {
  for f in $IN/*/*.jsonl; do
    y=$(basename $(dirname $f)); c=$(basename $f .jsonl)
    echo results/extract/$y/$c/extractions.jsonl
  done
}

# check_errors WORKDIR: stop if any extraction row is an error row (or, with
# $E/allowed-errors.txt, if the error rows are not exactly the listed ones).
check_errors() {
  if [ -f "$E/allowed-errors.txt" ]; then
    grep -h '"status": "error"' "$1"/results/extract/*/*/extractions.jsonl \
      | sed 's/^{"entry_id": "\([^"]*\)".*/\1/' | LC_ALL=C sort \
      | cmp - "$E/allowed-errors.txt" \
      || { echo "error rows differ from $E/allowed-errors.txt" >&2; exit 1; }
  elif grep -c '"status": "error"' "$1"/results/extract/*/*/extractions.jsonl \
      | grep -v ':0$'; then
    echo "error rows in the extractions" >&2; exit 1
  fi
}

case $stage in
llm)
  : "${SCADS_API_KEY:?set SCADS_API_KEY in the environment}"
  unset OPENALEX_API_KEY
  E=$N/llama
  mkdir -p $E/logs $E/llm-cache
  W=$(mktemp -d "$WORKROOT/run-extfull-llm-XXXXXX")
  config "$W/config.yaml" "$W/out/$CT/run" $LLAMA "$ROOT/$E/llm-cache" $ENDPOINT
  $SNAKE results/index -d "$W" --configfile "$W/config.yaml" \
    > "$E/logs/llm-index.log" 2>&1
  # LLM_JOBS chunks at a time (default 1, as the live Gemma run of the HPC
  # record after HTTP 429); inside a chunk the extraction sends up to
  # `workers` (8, the default) requests at once and lowers that limit when the
  # service answers with HTTP 429.
  # A chunk with an error row fails (max_error_ratio 0.0) after its good
  # answers are stored; --keep-going lets the other chunks finish, and
  # repeating the stage requests only the missing answers.
  echo "work directory: $W"
  .venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c ${LLM_JOBS:-1} \
    --keep-going \
    $(extract_targets) -d "$W" --configfile "$W/config.yaml" \
    > "$E/logs/llm-extract.log" 2>&1
  check_errors "$W"
  echo "all chunks extracted; the answers are in $E/llm-cache"
  ;;
chain)
  unset SCADS_API_KEY OPENALEX_API_KEY
  EXT=${2:?extractor: llama or grobid}
  E=$N/$EXT
  mkdir -p $E/logs $E/pipeline
  W=$(mktemp -d "$WORKROOT/run-extfull-$EXT-XXXXXX")
  CONFIG=$E/config.yaml
  case $EXT in
  llama)
    # Record-local override, only if llama/allowed-errors.txt exists: the
    # entries listed there (one entry id per line) have no stored answer,
    # because every request for them timed out. Their extraction is an error
    # row, which the chain scores as the outcome "error". The ratio only lets
    # those chunks pass (it is per call of the extraction, whose smallest
    # affected call has 53 items, so 0.01 is too small); check_errors then
    # requires exactly the listed entries.
    if [ -f $E/allowed-errors.txt ]; then RATIO=0.05; fi
    config "$CONFIG" "$W/out/$CT/run" $LLAMA "$ROOT/$E/llm-cache"
    $SNAKE results/index -d "$W" --configfile "$CONFIG" > "$E/logs/index.log" 2>&1
    $SNAKE $(extract_targets) -d "$W" --configfile "$CONFIG" \
      > "$E/logs/extract.log" 2>&1
    ;;
  grobid)
    GROBID_URL=${GROBID_URL:-http://127.0.0.1:8070}
    # The model name only fills the config; GROBID writes the extractions.
    config "$CONFIG" "$W/out/$CT/run" $LLAMA "$W/unused-llm-cache"
    E2P='s|results/extract/\(.*\)/extractions.jsonl|results/prep/\1/entries.jsonl'
    E2P="$E2P results/resolve_ids/\1/resolved.jsonl|"
    $SNAKE results/index $(extract_targets | sed -e "$E2P") \
      -d "$W" --configfile "$CONFIG" > "$E/logs/index.log" 2>&1
    # The TEI replies are committed as grobid/grobid-cache.tar.gz (checksum in
    # grobid-cache.tar.gz.sha256); unpack it to replay without a server:
    #   tar -xzf $E/grobid-cache.tar.gz -C $E
    mkdir -p $E/grobid-cache
    .venv/bin/python tools/ablation/GrobidExtract.py --run-dir "$W" \
      --grobid-url "$GROBID_URL" --cache-dir $E/grobid-cache \
      > "$E/logs/extract.log" 2>&1
    ;;
  *) echo "unknown extractor $EXT" >&2; exit 2 ;;
  esac
  check_errors "$W"
  $SNAKE all -d "$W" --configfile "$CONFIG" > "$E/logs/chain.log" 2>&1
  rsync -a --exclude index "$W/results/" "$E/pipeline/"
  echo "work directory: $W"
  ;;
evaluate)
  # Scores the three extractors as F5c does (D1 labels of F5b, bucket sidecar
  # and version groups, three era bins), with one difference: the corpus is
  # extended with the candidates of all three extractors and the buckets are
  # built once from that union, so that every extractor is scored against the
  # same buckets and the paired comparison counts only decision differences.
  # Needs the regenerable F5b inputs (`runs/2026-11-08-f5b-silver/run.sh
  # silver`) and the chains of llama and grobid. EXTRACTORS (default all three,
  # gemma first) allows an interim scoring before the llama chain exists.
  unset SCADS_API_KEY OPENALEX_API_KEY
  X=${EXTRACTORS:-gemma llama grobid}
  IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
  HASH=$R/inputs/corpus_hash.txt
  DIST=$R/classify/M/report.json
  JOINT=$R/classify/M/entries.jsonl.gz
  F=runs/2026-11-08-f5b-silver
  G=$F/chain-test/gold
  E=$N/evaluation
  mkdir -p $E
  ALL_DEC=""; ALL_RET=""
  for x in $X; do
    case $x in
    gemma) P=runs/2026-11-08-f5c-silver/chain-test/pipeline ;;
    *) P=$N/$x/pipeline ;;
    esac
    python3 $N/MakeScored.py $x
    ALL_DEC="$ALL_DEC $(echo $N/$x/scored/*/decisions.jsonl) \
      $(echo $P/$CT/*/n2/decisions.jsonl)"
    ALL_RET="$ALL_RET $(echo $N/$x/scored/*/retrievals.jsonl) \
      $(echo $P/$CT/*/n2/retrievals.jsonl)"
  done
  uv run --frozen python tools/openalex/ExtendCorpus.py \
    --corpus data/dev207/corpus/works.jsonl --index-dir $IDX \
    --corpus-hash-file $HASH --from-index --decisions $ALL_DEC \
    --retrievals $ALL_RET --labels $G/labels.jsonl \
    --classes $G/version_classes.jsonl --out $E/works-extended.jsonl
  gzip -nf $E/works-extended.jsonl
  uv run --frozen python tools/openalex-subset/BuildIdentityBuckets.py \
    --corpus $E/works-extended.jsonl.gz --labels $G/labels.jsonl \
    --classes $G/version_classes.jsonl --gold-source $G/gold_source.jsonl \
    --out $E/buckets.jsonl --out-version-groups $E/version-groups.jsonl \
    > $E/buckets.txt
  SCORE="--labels $G/labels.jsonl --classes $G/version_classes.jsonl \
    --buckets $E/buckets.jsonl --version-groups $E/version-groups.jsonl"
  for x in $X; do
    case $x in
    gemma) P=runs/2026-11-08-f5c-silver/chain-test/pipeline ;;
    *) P=$N/$x/pipeline ;;
    esac
    POS_ENTRIES=$(echo $N/$x/scored/*/entries.jsonl)
    POS_DEC=$(echo $N/$x/scored/*/decisions.jsonl)
    POS_RET=$(echo $N/$x/scored/*/retrievals.jsonl)
    uv run --frozen python tools/evaluation/Evaluate.py \
      --entries $POS_ENTRIES --decisions $POS_DEC $SCORE \
      --out $E/metrics-$x.json
    uv run --frozen python tools/evaluation/EvaluateRecall.py \
      --entries $POS_ENTRIES --retrievals $POS_RET --decisions $POS_DEC \
      $SCORE --out $E/recall-$x.json
    uv run --frozen python tools/evaluation/EvaluateStrata.py \
      --entries $POS_ENTRIES $(echo $P/prep/*/n2/entries.jsonl) \
      --decisions $POS_DEC $(echo $P/$CT/*/n2/decisions.jsonl) $SCORE \
      --strata $F/chain-test/strata.jsonl \
      --distribution $DIST --duplicate-classes $G/duplicate_classes.jsonl \
      --joint-entries $JOINT --entry-years $F/chain-test/entry-years.jsonl \
      --works $E/works-extended.jsonl.gz \
      --out $E/strata-$x.json > $E/strata-$x.txt
  done
  # Paired comparison on the kept positives (version-aware correctness):
  # discordant pairs and the exact McNemar test.
  uv run --frozen python tools/evaluation/PairedStats.py \
    --entries $(echo $N/gemma/scored/*/entries.jsonl) $SCORE \
    $(for x in $X; do
        echo --run $x=$(echo $N/$x/scored/*/decisions.jsonl | tr ' ' ,)
      done) \
    $(for x in $X; do [ $x = gemma ] || echo --compare gemma $x; done) \
    --out $E/paired.json > $E/paired.txt
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
