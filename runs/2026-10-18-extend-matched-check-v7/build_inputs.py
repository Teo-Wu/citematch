"""Build the papers table rows and full-shape input chunks for extend_matched.

The script drops and recreates the table ``papers`` in the PostgreSQL database
named by ``--database``. Point it at a throwaway database only. The connection
settings (host, user, password) come from the usual libpq environment
variables; the database is never taken from the environment.

Reads the exported chunks given by ``--export`` and writes the input chunks to
``in/<year>/`` in the current directory, so run it from a scratch directory.
"""
import argparse, json, os
from pathlib import Path
import psycopg2
parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("--database", required=True,
                    help="name of a throwaway database; its table papers is dropped")
parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2],
                    help="repository root (default: two levels above this script)")
parser.add_argument("--export", type=Path, required=True,
                    help="directory with the exported <year>/dev207.jsonl chunks")
args = parser.parse_args()
OUT = args.export
CORP = args.repo / "data/dev207/corpus/works.jsonl"
CATS = ["quant-ph", "cs.CL", "math.AG", "hep-th", "astro-ph", "stat.ML", "q-bio.NC"]
corp = {}
for l in open(CORP):
    d = json.loads(l); corp[d["work_id"]] = d
rows = {}
n = 0
for y in (2005, 2012, 2018, 2022):
    os.makedirs(f"in/{y}", exist_ok=True)
    with open(f"in/{y}/dev207.jsonl", "w", encoding="utf-8") as fo:
        for l in open(f"{OUT}/{y}/dev207.jsonl"):
            d = json.loads(l)
            for e in d["bib_entries"].values():
                o = e["ids"]["open_alex_id"]
                if o:
                    w = corp.get(o.rsplit("/", 1)[1])
                    if w: rows[w["work_id"]] = w
            full = {"paper_id": d["paper_id"], "_pdf_hash": "", "_source_hash": "",
                    "_source_name": "", "metadata": {"categories": CATS[n % len(CATS)]},
                    "abstract": {}, "bib_entries": d["bib_entries"],
                    "ref_entries": {}, "sections": []}
            n += 1
            fo.write(json.dumps(full) + "\n")
conn = psycopg2.connect(database=args.database); cur = conn.cursor()
cur.execute("DROP TABLE IF EXISTS papers")
cur.execute("""CREATE TABLE papers (openalex_id text PRIMARY KEY, title text,
  year integer, discipline text NOT NULL, arxiv_id text NOT NULL)""")
for w in rows.values():
    cur.execute("INSERT INTO papers VALUES (%s,%s,%s,%s,%s)",
                (w["work_id"], w["title"], w["year"], "Unspecified", w["arxiv_id"] or ""))
conn.commit(); print(n, "papers,", len(rows), "rows")
