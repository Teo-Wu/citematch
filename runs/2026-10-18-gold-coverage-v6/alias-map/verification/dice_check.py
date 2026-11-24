"""Title Dice and first-author surname check of every gold alias, read-only."""
import csv
import json
import re
import sys
import unicodedata
from pathlib import Path



def fold(s):
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def words(title):
    return set(re.findall(r"[a-z0-9]+", fold(title)))


def dice(a, b):
    wa, wb = words(a), words(b)
    if not wa or not wb:
        return 0.0
    return 2 * len(wa & wb) / (len(wa) + len(wb))


def name_tokens(name):
    return re.findall(r"[a-z]+", fold(name))


def surname(name):
    if not name:
        return None
    if "," in name:
        toks = name_tokens(name.split(",", 1)[0])
    else:
        toks = name_tokens(name)
    return toks[-1] if toks else None


def surname_ok(a, b):
    sa, sb = surname(a), surname(b)
    if sa is None or sb is None:
        return None
    return sa in name_tokens(b) or sb in name_tokens(a)


if __name__ == "__main__":
    MAP_DIR = Path(sys.argv[1])
    OUT = Path(sys.argv[2])
    rows = {json.loads(l)["old_id"]: json.loads(l) for l in open(MAP_DIR / "missing_map.jsonl")}
    tsv = list(csv.DictReader(open(MAP_DIR / "old_to_new.tsv"), delimiter="\t"))
    out = []
    for t in tsv:
        if "gold" not in t["used_by"]:
            continue
        r = rows[t["old_id"]]
        cands = {c["work_id"]: c for c in r["candidates"]}
        for nid in [x for x in t["recommended_new_ids"].split(",") if x]:
            c = cands[nid]
            d = dice(r["title"], c["title"])
            s = surname_ok(r["first_author"], c["first_author"])
            out.append({
                "old_id": t["old_id"], "new_id": nid, "used_by": t["used_by"],
                "dice": round(d, 3), "surname_ok": s,
                "old_title": r["title"], "new_title": c["title"],
                "old_author": r["first_author"], "new_author": c["first_author"],
                "old_year": r["year"], "new_year": c["year"],
                "arxiv_id": r["arxiv_id"], "new_arxiv_id": c["arxiv_id"],
                "new_doi": c["doi"], "flag": d < 0.5 or s is not True,
            })
    with open(OUT, "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    gold = {o["old_id"] for o in out}
    print("gold old ids:", len(gold), "pairs:", len(out),
          "flagged pairs:", sum(o["flag"] for o in out),
          "flagged old ids:", len({o["old_id"] for o in out if o["flag"]}))
    for o in out:
        if o["flag"]:
            print(o["old_id"], o["new_id"], o["dice"], o["surname_ok"], "|", o["old_title"][:60],
                  "|", (o["new_title"] or "")[:60], "|", o["old_author"], "/", o["new_author"],
                  o["old_year"], o["new_year"], o["arxiv_id"], o["new_arxiv_id"])
