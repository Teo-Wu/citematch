"""Write the alias map with a verdict per row; the mapping itself is unchanged."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from dice_check import dice, surname_ok  # noqa: E402

MAP_DIR = Path(sys.argv[1])
OUT = Path(sys.argv[2])
NOTES = {
    "W6891905181": "Anfossi: cond-mat/0503600 is the PRB 73 085113 paper; same "
                   "title, authors; API arXiv-DOI lookup gives W2012002860",
    "W4378077874": "W3202731290 is the arXiv v1 record of 2110.01176 (old title, same "
                   "authors); W4385571280 is the ACL Findings version",
    "W6910804841": "PRA 77 042113 is the published, renamed quant-ph/0512167; API "
                   "lists arxiv.org/abs/quant-ph/0512167 as a location",
    "W6929213282": "author mismatch is OpenAlex noise: first author parsed as "
                   "'Max-Planck-Institut f&'; Cotti and Dubrovin are listed",
    "W4300551577": "member only; surname mismatch is a LaTeX escape in the old author (Kov\\'acs); same title",
    "W6929629490": "W3121450020 is the arXiv v1 record of 2101.06263 (old title, same "
                   "authors); W4295682181 is the PRL version",
}
rows = {json.loads(l)["old_id"]: json.loads(l) for l in open(MAP_DIR / "missing_map.jsonl")}
src = list(csv.DictReader(open(MAP_DIR / "old_to_new.tsv"), delimiter="\t"))
fields = list(src[0]) + ["min_title_dice", "surnames_agree", "verdict", "note"]
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields, delimiter="\t", lineterminator="\n")
    w.writeheader()
    for t in src:
        r = rows[t["old_id"]]
        cands = {c["work_id"]: c for c in r["candidates"]}
        ids = [x for x in t["recommended_new_ids"].split(",") if x]
        ds = [dice(r["title"], cands[i]["title"]) for i in ids]
        ss = [surname_ok(r["first_author"], cands[i]["first_author"]) for i in ids]
        t["min_title_dice"] = f"{min(ds):.3f}" if ds else ""
        t["surnames_agree"] = "" if not ss else str(all(s is True for s in ss)).lower()
        flagged = bool(ids) and (min(ds) < 0.5 or not all(s is True for s in ss))
        if not ids:
            t["verdict"] = "unmapped"
        elif flagged:
            t["verdict"] = "keep_checked"
        else:
            t["verdict"] = "keep"
        t["note"] = NOTES.get(t["old_id"], "")
        w.writerow(t)
