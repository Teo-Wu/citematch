#!/bin/sh
# The synthetic run, extraction and chain: two language-model extractors on the
# synthetic set (2,000 references, runs/2026-11-08-synthetic/generated) and on
# its twins (300 references, runs/2026-11-08-synthetic/twins), in the production
# chain exact_title -> title_bm25 -> biblio with resolve_ids off, as in the
# silver extractor record (runs/2026-11-08-silver-extractors-full).
#
# The pipeline input is the 230 papers of both sets (200 + 30 papers of ten
# references = 2,300 entries), cut into chunk files of 20 papers in one input
# tree of the working directory: <year>/synth-NN.jsonl and <year>/twins-NN.jsonl. The entry ids (synth-NNNN#bK, twin-NNNN#bK) tell the two
# apart. The sets themselves are not changed.
#
#   gemma  google/gemma-4-26B-A4B-it as in F5c; answers in gemma/llm-cache.
#   llama  meta-llama/Llama-3.3-70B-Instruct as in the silver extractor record;
#          answers in llama/llm-cache.
#   grobid GROBID 0.8.2 without consolidation (tools/ablation/GrobidExtract.py)
#          as in the silver extractor record; the TEI replies are in
#          grobid/grobid-cache.tar.gz (sha256 in the .sha256 file next to it;
#          unpacked, grobid/grobid-cache is the cache directory).
#
# OPENALEX (works-v6), WORKROOT (scratch, on a disk with free space) and
# INDEX_CACHE (with entry 634d4392...) are set by the caller; the index is only
# read. Every stage starts in a fresh working directory below WORKROOT.
# Run from the repository root:
#
#   SCADS_API_KEY=... sh runs/2026-11-15-synthetic-run/run.sh extract gemma
#   SCADS_API_KEY=... sh runs/2026-11-15-synthetic-run/run.sh extract llama
#   docker run --rm -d --name grobid -p 8070:8070 lfoppiano/grobid:0.8.2
#   GROBID_URL=http://127.0.0.1:8070 \
#     sh runs/2026-11-15-synthetic-run/run.sh extract grobid
#   sh runs/2026-11-15-synthetic-run/run.sh chain gemma     # also llama, grobid
#   F5B_GOLD=<f5b chain-dev gold directory> \
#     sh runs/2026-11-15-synthetic-run/run.sh real-gold     # once, committed
#   sh runs/2026-11-15-synthetic-run/run.sh evaluate        # ARMS="gemma llama grobid"
#   sh runs/2026-11-15-synthetic-run/run.sh figure
#   sh runs/2026-11-15-synthetic-run/run.sh input DIR       # only the input tree
#
# Stage "extract" is the only one that sends requests (extract grobid to the
# local GROBID server only, the other arms to the language-model service). It reads the key
# from SCADS_API_KEY in the environment (never from a file), is cache-first and
# can be repeated after an interruption: answers already in the store are not
# requested again. It stops with an error if any extraction row is an error
# row. The other stages unset the key and run without an endpoint.
set -e
N=runs/2026-11-15-synthetic-run
S=runs/2026-11-08-synthetic
CT=chain_exact_title+title_bm25+biblio
ENDPOINT=https://llm.scads.ai/v1
ROOT=$(pwd)
USAGE="usage: run.sh extract|chain gemma|llama|grobid | real-gold | evaluate | figure | input DIR"

# model_of ARM: the model name of the config.
model_of() {
  case $1 in
  gemma) echo google/gemma-4-26B-A4B-it ;;
  llama|grobid) echo meta-llama/Llama-3.3-70B-Instruct ;;
  *) echo "unknown extractor $1; $USAGE" >&2; exit 2 ;;
  esac
}

# make_input DIR: one input tree <year>/<chunk>.jsonl of both sets, with the
# papers in the order of the source files, cut into chunk files of
# PAPERS_PER_CHUNK papers (synth-00, synth-01, ... and twins-00, ... per year),
# so that the chain runs on several chunks at once.
make_input() {
  python3 - "$1" "$S" "${PAPERS_PER_CHUNK:-20}" <<'PY'
import sys
from pathlib import Path
out, root, size = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
for name, source in (("synth", "generated"), ("twins", "twins")):
    for path in sorted((root / source / "in").glob("*/synth.jsonl")):
        papers = [line for line in path.read_text().splitlines(keepends=True) if line.strip()]
        target = out / path.parent.name
        target.mkdir(parents=True, exist_ok=True)
        for number, start in enumerate(range(0, len(papers), size)):
            chunk = papers[start : start + size]
            (target / f"{name}-{number:02d}.jsonl").write_text("".join(chunk))
PY
}

stage=${1:?$USAGE}
case $stage in
input)
  # Dry run of the input preparation: build the tree and count the entries.
  make_input "${2:?$USAGE}"
  echo "chunk files: $(ls $2/*/*.jsonl | wc -l)"
  echo "papers: $(cat $2/*/*.jsonl | wc -l)"
  echo "entries: $(cat $2/*/*.jsonl | grep -o '"bib_entry_raw"' | wc -l)"
  exit 0
  ;;
real-gold)
  # The 300 real silver-dev references of the twins, with their gold labels,
  # version classes and gold sources, cut out of the F5b dev gold (read only,
  # git-ignored there). The rows keep the order of the source files; the
  # SHA-256 of the three source files is recorded in real-dev-gold/SOURCE.txt.
  G=${F5B_GOLD:?set F5B_GOLD to the F5b chain-dev gold directory}
  O=$N/real-dev-gold
  mkdir -p $O
  python3 - "$G" "$O" $S/twins/silver_entries.txt <<'PY'
import json, sys
src, out, ids_path = sys.argv[1:4]
ids = {line.strip() for line in open(ids_path) if line.strip()}
def rows(name):
    with open(f"{src}/{name}") as stream:
        return [line for line in stream if line.strip()]
labels = [l for l in rows("labels.jsonl") if json.loads(l)["entry_id"] in ids]
golds = {json.loads(l)["work_id"]["value"] for l in labels}
classes = [l for l in rows("version_classes.jsonl")
           if json.loads(l)["gold"]["value"] in golds]
sources = [l for l in rows("gold_source.jsonl")
           if json.loads(l)["gold_openalex_id"] in golds]
for name, kept in (("labels.jsonl", labels), ("version_classes.jsonl", classes),
                   ("gold_source.jsonl", sources)):
    with open(f"{out}/{name}", "w") as stream:
        stream.writelines(kept)
print(f"labels {len(labels)} of {len(ids)}, gold works {len(golds)}, "
      f"classes {len(classes)}, gold sources {len(sources)}")
PY
  (cd "$G" && sha256sum labels.jsonl version_classes.jsonl gold_source.jsonl) \
    > $O/SOURCE.txt
  exit 0
  ;;
evaluate)
  # Scores the arms (ARMS, default all three) on the synthetic set and the
  # twins with one shared set of identity rules: the corpus is extended with
  # the candidates and links of all arms and of the real silver-dev run, and
  # the identity buckets and version groups are built once from that union.
  # Twins are scored for Gemma only: the real silver-dev decisions exist for
  # Gemma alone (runs/2026-11-08-f5c-silver/chain-dev).
  unset SCADS_API_KEY OPENALEX_API_KEY
  INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
  X=${ARMS:-gemma llama grobid}
  IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
  CT=chain_exact_title+title_bm25+biblio
  REAL=runs/2026-11-08-f5c-silver/chain-dev/pipeline
  RG=$N/real-dev-gold
  O=$N/evaluation
  mkdir -p $O
  DEC=""; RET=""; ARMS_ARGS=""
  for x in $X; do
    P=$N/$x/pipeline
    DEC="$DEC $(echo $P/$CT/*/*/decisions.jsonl)"
    RET="$RET $(echo $P/$CT/*/*/retrievals.jsonl)"
    ARMS_ARGS="$ARMS_ARGS --arm $x=$P"
  done
  DEC="$DEC $(echo $REAL/$CT/*/dev/decisions.jsonl)"
  RET="$RET $(echo $REAL/$CT/*/dev/retrievals.jsonl)"
  FIRST=${X%% *}
  # One label file of the synthetic gold, the twin gold and the real subset.
  cat $S/generated/gold/labels.jsonl $S/twins/gold/labels.jsonl \
    $RG/labels.jsonl > $O/labels-all.jsonl
  .venv/bin/python tools/openalex/ExtendCorpus.py \
    --corpus data/dev207/corpus/works.jsonl --index-dir $IDX \
    --corpus-hash-file $N/$FIRST/pipeline/corpus_hash.txt --from-index \
    --decisions $DEC --retrievals $RET --labels $O/labels-all.jsonl \
    --classes $RG/version_classes.jsonl --out $O/works-extended.jsonl
  gzip -nf $O/works-extended.jsonl
  .venv/bin/python tools/openalex-subset/BuildIdentityBuckets.py \
    --corpus $O/works-extended.jsonl.gz --labels $O/labels-all.jsonl \
    --classes $RG/version_classes.jsonl --gold-source $RG/gold_source.jsonl \
    --out $O/buckets.jsonl --out-version-groups $O/version-groups.jsonl \
    > $O/buckets.txt
  TWIN_ARGS=""
  case " $X " in
  *" gemma "*)
    TWIN_ARGS="--twin-arm gemma=$N/gemma/pipeline --real-arm gemma=$REAL \
      --twin-expected $S/twins/gold/expected.jsonl \
      --twin-sources $S/twins/sources.jsonl --real-labels $RG/labels.jsonl"
    ;;
  esac
  .venv/bin/python tools/evaluation/EvaluateSynthetic.py $ARMS_ARGS $TWIN_ARGS \
    --expected $S/generated/gold/expected.jsonl \
    --strata $S/generated/strata.jsonl --classes $RG/version_classes.jsonl \
    --buckets $O/buckets.jsonl --version-groups $O/version-groups.jsonl \
    --out $O
  exit 0
  ;;
figure)
  echo "stage figure is not written yet (figures come from branch synth/figures)" >&2
  exit 2
  ;;
extract|chain) ;;
*) echo "unknown stage $stage; $USAGE" >&2; exit 2 ;;
esac
ARM=${2:?$USAGE}
MODEL=$(model_of $ARM)
if [ $stage = extract ] && [ $ARM != grobid ]; then
  : "${SCADS_API_KEY:?set SCADS_API_KEY in the environment}"
fi
INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
OPENALEX=${OPENALEX:?set OPENALEX to the works directory}
WORKROOT=${WORKROOT:?set WORKROOT to a scratch directory}
SNAKE=".venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c ${JOBS:-2}"
E=$N/$ARM
# Record-local override, only if $E/allowed-errors.txt exists: the entries
# listed there (one entry id per line, sorted) have no stored answer, because
# every request for them timed out. Their extraction is an error row, which
# the chain scores as the outcome "error". The ratio (per call of the
# extraction, 80 items in the smallest affected call) only lets those chunks
# pass; check_errors then requires exactly the listed entries.
if [ -f $E/allowed-errors.txt ]; then RATIO=0.05; fi

# config FILE IN_DIR OUT_DIR [ENDPOINT [STEP]]: the production config. With
# STEP (exact_title, title_bm25 or biblio) the config runs that step alone;
# otherwise the chain of the three steps.
config() {
  {
    echo "# production chain on the synthetic set and its twins."
    echo "in_dir: $2"
    echo "out_dir: $3"
    echo "openalex: $OPENALEX"
    echo "extract:"
    echo "  prompt_version: 1"
    echo "  model: $MODEL"
    echo "  cache_dir: $ROOT/$E/llm-cache"
    echo "  cache_store: sqlite"
    if [ -n "$4" ]; then echo "  endpoint: $4"; fi
    echo "top_k: 50"
    echo "use_resolve_ids: false"
    echo "max_error_ratio: ${RATIO:-0.0}"
    echo "keep_top_k: true"
    echo "log_level: info"
    echo "index_cache_dir: $INDEX_CACHE"
    echo "index_threads: 15"
    if [ -n "$5" ]; then
      echo "retrieval: $5"
    else
      echo "steps:"
      echo "  - retrieval: exact_title"
      echo "  - retrieval: title_bm25"
      echo "  - retrieval: biblio"
    fi
  } > "$1"
}

# extract_targets IN_DIR: the extraction targets of every chunk.
extract_targets() {
  for f in $1/*/*.jsonl; do
    y=$(basename $(dirname $f)); c=$(basename $f .jsonl)
    echo results/extract/$y/$c/extractions.jsonl
  done
}

# grobid_targets IN_DIR: the prep and resolve targets of every chunk; GROBID
# writes the extractions itself, so no extract rule runs for it.
grobid_targets() {
  extract_targets "$1" | sed -e \
    's|results/extract/\(.*\)/extractions.jsonl|results/prep/\1/entries.jsonl results/resolve_ids/\1/resolved.jsonl|'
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

# scrub FILE...: replace host, user and the directories of this machine.
scrub() {
  for f in "$@"; do
    sed -i -e "s|$ROOT|<repo>|g" -e "s|$WORKROOT|<workroot>|g" \
      -e "s|$OPENALEX|<openalex-root>|g" -e "s|$INDEX_CACHE|<index-cache>|g" \
      -e "s|$(hostname)|<host>|g" -e "s|$(id -un)|<user>|g" "$f"
  done
}

mkdir -p $E/logs
# The logs are scrubbed even if the stage stops with an error.
trap 'scrub "$E"/logs/*.log "$E"/config*.yaml 2>/dev/null || true' EXIT
W=$(mktemp -d "$WORKROOT/run-synth-$ARM-$stage-XXXXXX")
make_input "$W/in"
echo "work directory: $W"

case $stage in
extract)
  unset OPENALEX_API_KEY
  if [ $ARM = grobid ]; then
    GROBID_URL=${GROBID_URL:-http://127.0.0.1:8070}
    unset SCADS_API_KEY
    mkdir -p $E/grobid-cache
    config "$W/config.yaml" "$W/in" "$W/out/$CT/run"
    $SNAKE results/index $(grobid_targets "$W/in") -d "$W" \
      --configfile "$W/config.yaml" > "$E/logs/extract-index.log" 2>&1
    .venv/bin/python tools/ablation/GrobidExtract.py --run-dir "$W" \
      --grobid-url "$GROBID_URL" --cache-dir $E/grobid-cache \
      > "$E/logs/extract.log" 2>&1
    check_errors "$W"
    # The TEI replies are committed packed, byte-for-byte reproducible.
    tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
      -cf - -C $E grobid-cache | gzip -n > $E/grobid-cache.tar.gz
    (cd $E && sha256sum grobid-cache.tar.gz > grobid-cache.tar.gz.sha256)
    echo "all chunks extracted; the replies are in $E/grobid-cache.tar.gz"
    exit 0
  fi
  mkdir -p $E/llm-cache
  config "$W/config.yaml" "$W/in" "$W/out/$CT/run" $ENDPOINT
  $SNAKE results/index -d "$W" --configfile "$W/config.yaml" \
    > "$E/logs/extract-index.log" 2>&1
  # LLM_JOBS chunks at a time (default 1, so that the answer store is created
  # by one process only); inside a chunk the extraction sends up to `workers`
  # requests at once and lowers that limit on HTTP 429. A chunk with an error
  # row fails after its good answers are stored; --keep-going lets the other
  # chunks finish, and repeating the stage requests only the missing answers.
  set +e
  .venv/bin/snakemake -s Snakefile --rerun-triggers mtime -c ${LLM_JOBS:-1} \
    --keep-going $(extract_targets "$W/in") -d "$W" \
    --configfile "$W/config.yaml" > "$E/logs/extract.log" 2>&1
  status=$?
  set -e
  [ $status -eq 0 ] || { echo "extraction failed; see $E/logs/extract.log" >&2; exit 1; }
  check_errors "$W"
  echo "all chunks extracted; the answers are in $E/llm-cache"
  ;;
chain)
  unset SCADS_API_KEY OPENALEX_API_KEY
  if [ $ARM = grobid ]; then
    [ -d $E/grobid-cache ] || tar -xzf $E/grobid-cache.tar.gz -C $E
  else
    [ -f $E/llm-cache/answers.sqlite ] \
      || { echo "no answers in $E/llm-cache; run extract $ARM first" >&2; exit 1; }
  fi
  mkdir -p $E/pipeline
  CONFIG=$W/config.yaml
  config "$CONFIG" "$W/in" "$W/out/$CT/run"
  $SNAKE results/index -d "$W" --configfile "$CONFIG" > "$E/logs/index.log" 2>&1
  # Replays the stored answers; an error row means a missing answer. GROBID
  # replays its cached replies and needs no server.
  if [ $ARM = grobid ]; then
    $SNAKE $(grobid_targets "$W/in") -d "$W" --configfile "$CONFIG" \
      > "$E/logs/extract-prep.log" 2>&1
    .venv/bin/python tools/ablation/GrobidExtract.py --run-dir "$W" \
      --grobid-url http://127.0.0.1:1 --cache-dir $E/grobid-cache \
      > "$E/logs/replay.log" 2>&1
  else
    $SNAKE $(extract_targets "$W/in") -d "$W" --configfile "$CONFIG" \
      > "$E/logs/replay.log" 2>&1
  fi
  check_errors "$W"
  # The full chain, then (STEPS_ALONE=yes, the default for gemma only, as on
  # the silver set) each step alone on the same extractions.
  $SNAKE all -d "$W" --configfile "$CONFIG" > "$E/logs/chain.log" 2>&1
  cp -p "$CONFIG" "$W/config-chain.yaml"
  if [ -z "$STEPS_ALONE" ]; then
    if [ $ARM = gemma ]; then STEPS_ALONE=yes; else STEPS_ALONE=no; fi
  fi
  for step in exact_title title_bm25 biblio; do
    [ $STEPS_ALONE = yes ] || break
    if [ $step = title_bm25 ]; then OUT="$W/out/alone-$step/run"
    else OUT="$W/out/$step/run"; fi
    # The step config replaces the content of the chain config but keeps its
    # modification time, so that Snakemake (trigger mtime) does not run the
    # extraction again; GROBID has no extraction rule that could replay it.
    config "$W/config-$step.yaml" "$W/in" "$OUT" "" $step
    touch -r "$W/config-chain.yaml" "$W/config-$step.yaml"
    cp -p "$W/config-$step.yaml" "$CONFIG"
    $SNAKE all -d "$W" --configfile "$CONFIG" > "$E/logs/step-$step.log" 2>&1
  done
  rsync -a --exclude index "$W/results/" "$E/pipeline/"
  cp "$W/config-chain.yaml" $E/config.yaml
  for step in exact_title title_bm25 biblio; do
    if [ $STEPS_ALONE = yes ]; then cp "$W/config-$step.yaml" $E/config-$step.yaml; fi
  done
  ;;
esac
