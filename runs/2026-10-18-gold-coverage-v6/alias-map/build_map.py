"""Map missing gold ids (old release) to works of the new release, read-only."""
import json
import sys
from collections import defaultdict
from pathlib import Path

from citematch.core.contracts import CorpusHash, OpenAlexId
from citematch.core.text import normalise_arxiv_id, normalise_doi, normalise_title
from citematch.storage.index_store import (
    find_all_by_identifier,
    find_by_title_key,
    find_by_work_id,
    load_index,
)

S = Path(sys.argv[1])
REPO = Path(sys.argv[2])
IDX = Path(sys.argv[3])
corpus_hash = json.loads((IDX / "corpus_hash.txt").read_text())["corpus_hash"]
index = load_index(IDX, CorpusHash(corpus_hash))

missing = (S / "missing_ids.txt").read_text().split()
old: dict[str, dict] = {}
old_file: dict[str, str] = {}
for line in open(S / "old_records.tsv"):
    f, j = line.rstrip("\n").split("\t", 1)
    r = json.loads(j)
    old[r["work_id"]] = r
    old_file[r["work_id"]] = f

# Gold source records, for ids that the old corpus lacks.
gsrc: dict[str, dict] = {}
for p in ("data/dev207/gold/source/gold_dev_seed42.jsonl",
          "data/test89/gold/source/gold_test_seed42.jsonl"):
    for line in open(REPO / p):
        r = json.loads(line)
        gsrc[r["gold_openalex_id"]] = r

# Version classes and users.
classes: dict[str, list[tuple[str, str, list[str]]]] = defaultdict(list)
for name in ("dev207", "test89"):
    for line in open(REPO / f"data/{name}/gold/version_classes.jsonl"):
        c = json.loads(line)
        members = [m["value"] for m in c["members"]]
        for m in members:
            classes[m].append((name, c["gold"]["value"], members))

def describe(work):
    return {
        "work_id": work.work_id, "title": work.title, "year": work.year,
        "doi": work.doi, "arxiv_id": work.arxiv_id,
        "first_author": work.authors[0] if work.authors else None,
        "venue": work.venue,
    }

rows = []
for wid in missing:
    if wid in old:
        r = old[wid]
        src = "old_corpus"
        title, year, doi, ax = r["title"], r["year"], r["doi"], r["arxiv_id"]
        author = r["authors"][0] if r["authors"] else None
    else:
        g = gsrc[wid]
        src = "gold_source"
        title, year, doi = g["gold_title"], g["gold_year"], g["gold_doi"]
        ax = None
        author = g["gold_authors"][0] if g["gold_authors"] else None
    if doi and doi.lower().startswith("10.48550/arxiv.") and not ax:
        ax = doi[len("10.48550/arxiv."):]
    by_doi = find_all_by_identifier(index, normalise_doi(doi)) if doi else ()
    by_ax = find_all_by_identifier(index, normalise_arxiv_id(ax)) if ax else ()
    key = normalise_title(title or "")
    by_title = find_by_title_key(index, key) if key else ()
    by_title_year = tuple(w for w in by_title
                          if year is None or w.year is None or abs(w.year - year) <= 1)
    ident = {w.work_id: w for w in (*by_doi, *by_ax)}
    tity = {w.work_id: w for w in by_title_year}
    members = sorted({m for (_, _, ms) in classes[wid] for m in ms} - {wid})
    present_members = [m for m in members
                       if find_by_work_id(index, OpenAlexId(m)) is not None]
    if ident:
        cls = "same_work_new_id_by_identifier"
    elif tity:
        cls = "same_work_new_id_by_title_year"
    else:
        cls = "not_present"
    cands = ident or tity
    rows.append({
        "old_id": wid, "source": src, "old_partition": old_file.get(wid),
        "title": title, "year": year, "doi": doi, "arxiv_id": ax,
        "first_author": author,
        "used_by": sorted({f"{n}:{'gold' if g == wid else 'member'}"
                           for (n, g, _) in classes[wid]}),
        "class": cls,
        "new_ids_by_identifier": sorted(ident),
        "new_ids_by_title_year": sorted(tity),
        "candidates": [describe(w) for w in cands.values()],
        "candidate_in_version_class": sorted(set(cands) & set(members)),
        "version_members_present_in_new": present_members,
    })

with open(S / "missing_map.jsonl", "w") as out:
    for row in rows:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
print(len(rows))
