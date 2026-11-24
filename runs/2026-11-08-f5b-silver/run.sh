#!/bin/sh
# F5b: final silver evaluation. Rebuilds the silver set of
# runs/2026-11-04-silver-hpc with the D1 rule (BuildSilverSet.py --index:
# entries whose identifiers name different works are dropped, version classes
# come from the gold record's own identifiers) and rescores the stored
# decisions of runs/2026-11-08-rework4-silver (RW4-M) against it, with the
# bucket sidecar and version groups and the era headline over the three bins
# 2000-2014, 2015-2022 and 2023+ (EvaluateStrata.py --entry-years). No
# extraction and no model call: SCADS_API_KEY and OPENALEX_API_KEY are unset;
# MakeGold.py stops if a kept positive would need a new extraction.
# INDEX_CACHE is set by the caller; the index is only read. Run from the
# repository root:
#
#   sh runs/2026-11-08-f5b-silver/run.sh silver          # split and silver set
#   sh runs/2026-11-08-f5b-silver/run.sh evaluate test   # also dev
#   sh runs/2026-11-08-f5b-silver/run.sh baseline test   # old labels, 3 bins
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
N=runs/2026-11-08-f5b-silver
R=runs/2026-11-04-silver-hpc
M=runs/2026-11-08-rework4-silver
stage=${1:?usage: run.sh silver, or run.sh evaluate|baseline SPLIT}
CT=chain_exact_title+title_bm25+biblio
INDEX_CACHE=${INDEX_CACHE:?set INDEX_CACHE to the index cache directory}
IDX=$INDEX_CACHE/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538
HASH=$R/inputs/corpus_hash.txt
# Real mix: role M, design weights, 1998 excluded (as the old record).
DIST=$R/classify/M/report.json
JOINT=$R/classify/M/entries.jsonl.gz

case $stage in
silver)
  # 1. The frozen split (seed 42) of the HPC sample; split/manifest.json must
  #    equal the one of the old record. split/<split>/ is not committed.
  uv run --frozen python $R/SplitSample.py $R/sample/unarxive_sample.jsonl.gz \
    $N/split --seed 42
  cmp $N/split/manifest.json $R/split/manifest.json
  # 2. The silver set with the D1 rule, otherwise the arguments of the old
  #    record. silver/<split>/in and silver/negatives/in are not committed.
  uv run --frozen python tools/dataset/BuildSilverSet.py --sample $N/split \
    --resolved $R/resolve_ids/*/*/*/resolved.jsonl --out $N/silver --seed 42 \
    --per-stratum 1000000 --by-target --by-era --index $IDX \
    --corpus-hash "$(tr -d '[:space:]' < $HASH)" > $N/silver-build.log 2>&1
  # 3. Gold, strata, entry years and the RW4-M rows of the kept positives.
  python3 $N/MakeGold.py test
  python3 $N/MakeGold.py dev
  ;;
evaluate)
  SPLIT=${2:?split: test or dev}
  C=$N/chain-$SPLIT
  G=$C/gold
  E=$C/evaluation
  P=$M/chain-$SPLIT/pipeline
  mkdir -p $E
  POS_ENTRIES=$(echo $C/scored/*/entries.jsonl)
  POS_DEC=$(echo $C/scored/*/decisions.jsonl)
  POS_RET=$(echo $C/scored/*/retrievals.jsonl)
  ALL_ENTRIES="$POS_ENTRIES $(echo $P/prep/*/n2/entries.jsonl)"
  ALL_DEC="$POS_DEC $(echo $P/$CT/*/n2/decisions.jsonl)"
  ALL_RET="$POS_RET $(echo $P/$CT/*/n2/retrievals.jsonl)"
  uv run --frozen python tools/dataset/BuildDuplicateClasses.py \
    --labels $G/labels.jsonl --index-dir $IDX --corpus-hash-file $HASH \
    --out $G/duplicate_classes.jsonl --out-report $G/duplicate_classes.report.json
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
  uv run --frozen python tools/evaluation/Evaluate.py --entries $POS_ENTRIES \
    --decisions $POS_DEC $SCORE --out $E/metrics-chain.json
  uv run --frozen python tools/evaluation/EvaluateRecall.py \
    --entries $POS_ENTRIES --retrievals $POS_RET --decisions $POS_DEC $SCORE \
    --out $E/recall-chain.json
  # Headline: class x form cells within the three era bins, the bins weighted
  # by their real share; per class and per bin tables in the same output.
  uv run --frozen python tools/evaluation/EvaluateStrata.py \
    --entries $ALL_ENTRIES --decisions $ALL_DEC $SCORE --strata $C/strata.jsonl \
    --distribution $DIST --duplicate-classes $G/duplicate_classes.jsonl \
    --joint-entries $JOINT --entry-years $C/entry-years.jsonl \
    --works $E/works-extended.jsonl.gz \
    --out $E/strata-chain.json > $E/strata-chain.txt
  ;;
baseline)
  # The RW4-M scoring (old labels, old buckets) with the three-bin era
  # headline, to separate the effect of the bins from that of the labels.
  SPLIT=${2:?split: test or dev}
  O=$R/chain-$SPLIT/input
  E=$M/chain-$SPLIT/evaluation
  P=$M/chain-$SPLIT/pipeline
  B=$N/baseline-$SPLIT
  mkdir -p $B
  python3 -c 'import json, sys
for line in open(sys.argv[1]):
    r = json.loads(line)
    print(json.dumps({"entry_id": r["entry_id"], "year": r["year"]}))' \
    $R/silver/silver_meta.jsonl > $B/entry-years.jsonl
  uv run --frozen python tools/evaluation/EvaluateStrata.py \
    --entries $(echo $P/prep/*/$SPLIT/entries.jsonl $P/prep/*/n2/entries.jsonl) \
    --decisions $(echo $P/$CT/*/$SPLIT/decisions.jsonl $P/$CT/*/n2/decisions.jsonl) \
    --labels $O/gold/labels.jsonl --classes $O/gold/version_classes.jsonl \
    --buckets $E/buckets.jsonl --version-groups $E/version-groups.jsonl \
    --strata $O/strata.jsonl --distribution $DIST \
    --duplicate-classes $O/gold/duplicate_classes.jsonl --joint-entries $JOINT \
    --entry-years $B/entry-years.jsonl --works $E/works-extended.jsonl.gz \
    --out $B/strata-chain.json > $B/strata-chain.txt
  ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
