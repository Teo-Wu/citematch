#!/bin/sh
# Drop-in check on the production output (Gemma chain, guard 0.7, v7 index):
# export the dev207 decisions into unarXive chunks, then run unarXive's
# extend_matched.py unchanged. Offline except the git clone and the pip install.
# Run from the repository root. The database password is generated here and is
# never written anywhere. Work files live in a fresh mktemp directory.
set -e
unset SCADS_API_KEY OPENALEX_API_KEY
R=runs/2026-10-18-extend-matched-check-v7
REPO=$(pwd)
P=$REPO/runs/2026-10-18-extend-matched-check-v7/inputs/gemma
CHAIN="chain_exact_title+title_bm25+biblio"
INDEX=${INDEX:-<openalex-root>/index-cache/634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538}
COMMIT=d193015ef4930d7984f921158592281f90c67bff
W=$(mktemp -d)
mkdir -p "$W/export" "$W/work"

# 1. Export: put the decisions back into the unarXive chunk layout.
for y in 2005 2012 2018 2022; do
  .venv/bin/python stages/Export.py --chunk data/dev207/in/$y/dev207.jsonl \
    --entries $P/prep/$y/dev207/entries.jsonl \
    --decisions "$P/$CHAIN/$y/dev207/decisions.jsonl" \
    --index-dir $INDEX --corpus-hash-file $P/corpus_hash.txt \
    --out "$W/export/$y/dev207.jsonl"
done

# 2. Public unarXive checkout (not dependencies/unarXive-2022/), pinned.
git clone -q https://github.com/IllDepence/unarXive "$W/unarXive"
git -C "$W/unarXive" checkout -q $COMMIT
python3 -m venv "$W/venv"
"$W/venv/bin/pip" install -q psycopg2-binary

# 3. Throwaway postgres on localhost only, random password and port.
export PGPASSWORD=$(python3 -c 'import secrets;print(secrets.token_hex(16))')
export PGHOST=127.0.0.1 PGUSER=postgres
export PGPORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
NAME=extend-check-$(python3 -c 'import secrets;print(secrets.token_hex(4))')
docker run -d --name $NAME -e POSTGRES_PASSWORD="$PGPASSWORD" -e POSTGRES_DB=openalex \
  -p 127.0.0.1:$PGPORT:5432 postgres:16 > /dev/null
trap 'docker rm -f $NAME > /dev/null' EXIT
until PGCONNECT_TIMEOUT=2 "$W/venv/bin/python" -c 'import psycopg2;psycopg2.connect(database="openalex")' 2>/dev/null; do sleep 2; done

# 4. Build the papers table and the full-shape inputs, then run the stage.
cd "$W/work"
"$W/venv/bin/python" $REPO/$R/build_inputs.py --database openalex --repo $REPO \
  --export "$W/export"
PYTHONPATH="$W/unarXive/src/utility_scripts" "$W/venv/bin/python" \
  "$W/unarXive/src/extend_matched.py" in out openalex 4 x x
echo "outputs kept for checking in $W/work/out"
