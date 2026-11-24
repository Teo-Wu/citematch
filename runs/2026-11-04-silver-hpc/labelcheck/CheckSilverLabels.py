"""Apply the automatic dev207 gold-check rule to every silver label.

The rule is the one that built the dev207 gold set (``qc_label`` of
``data/dev207/gold/source/gold_dev_seed42.jsonl``): three signals between the
reference string and the gold work, namely a surname hit (any author surname
of the gold work occurs in the string), the title overlap (share of the gold
title's tokens longer than four characters that occur in the string) and the
year check (year in the string against the year of the gold work). The rule
was written in the earlier pilot (``refcheck.gold_target_qc``, thresholds 0.20
and 0.50); this script is a faithful port of it, with the same helpers, so
the silver pass rate is comparable with the dev207 one. The input is the
masked silver string that the chain sees.

Labels: ``validated`` (pass), ``mapping_suspicious`` (title, author and year
all disagree) and ``unassessable`` (signals too weak to decide either way).

Run from the repository root root::

    .venv/bin/python runs/2026-11-04-silver-hpc/labelcheck/CheckSilverLabels.py
"""

from __future__ import annotations

import gzip
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from citematch.core.contracts import OpenAlexId, Work
from citematch.storage import index_store
from citematch.storage.openalex import read_corpus_hash

RUN = Path("runs/2026-11-04-silver-hpc")
OUT = RUN / "labelcheck"
INDEX = Path(os.environ["INDEX_CACHE"]) / (
    "634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538"
)
SUSPICIOUS = 0.20
STRONG = 0.50
TITLE_TOKEN_MIN = 4
YEAR_PATTERN = re.compile(r"(?<!\d)(\d{4})(?:[a-z])?(?![0-9A-Za-z])")
INITIAL = re.compile(r"[a-z](?:\.[a-z])*")


def is_punct(char: str) -> bool:
    """Tell whether a character is Unicode punctuation (category P)."""
    return unicodedata.category(char).startswith("P")


def strip_punct(token: str) -> str:
    """Strip leading and trailing punctuation from a token."""
    start, end = 0, len(token)
    while start < end and is_punct(token[start]):
        start += 1
    while end > start and is_punct(token[end - 1]):
        end -= 1
    return token[start:end]


def normalize_title(text: str) -> str:
    """NFKC, lower-case, delete punctuation, collapse white space."""
    low = unicodedata.normalize("NFKC", text).lower()
    return " ".join("".join(c for c in low if not is_punct(c)).split())


def scan_surname(name: str) -> str:
    """Return the last token that is not an initial, punctuation removed."""
    for token in reversed(name.split()):
        stripped = strip_punct(token)
        if not stripped or INITIAL.fullmatch(stripped.lower()):
            continue
        return "".join(c for c in stripped.lower() if not is_punct(c))
    return ""


def surname(name: str) -> str:
    """Return the lower-case surname of one author string."""
    if "," in name:
        cand = scan_surname(name.split(",", 1)[0])
        if cand:
            return cand
    return scan_surname(name)


def raw_year(text: str) -> int | None:
    """Return the first four-digit year in 1900-2030, else None."""
    for m in YEAR_PATTERN.finditer(text):
        if 1900 <= int(m.group(1)) <= 2030:
            return int(m.group(1))
    return None


def assess(raw: str, work: Work) -> tuple[str, str, bool, float, str]:
    """Return label, reason, surname hit, title overlap and year check."""
    title = work.title or ""
    authors = list(work.authors or ())
    low = raw.lower()
    hit = any(
        len(s) > 1 and s in low for s in (surname(a) for a in authors)
    )
    toks = [t for t in normalize_title(title).split() if len(t) > TITLE_TOKEN_MIN]
    rawset = set(normalize_title(raw).split())
    overlap = sum(t in rawset for t in toks) / len(toks) if toks else 0.0
    ry = raw_year(raw)
    if ry is None or work.year is None:
        yc = "missing"
    else:
        d = abs(ry - work.year)
        yc = "equal" if d == 0 else "close" if d <= 1 else "far"
    weak = overlap < SUSPICIOUS and not hit
    strong = hit or overlap >= STRONG
    both = hit and overlap >= STRONG
    if weak and yc == "far":
        return "mapping_suspicious", "all_signals_mismatch", hit, overlap, yc
    if not title and not authors:
        return "unassessable", "no_gold_metadata", hit, overlap, yc
    if weak:
        return "unassessable", "weak_signals_year_" + yc, hit, overlap, yc
    ok = (strong and yc != "far") or (yc == "far" and both)
    if not ok:
        return "unassessable", "no_strong_signal_year_far", hit, overlap, yc
    return "validated", "ok", hit, overlap, yc


def main() -> int:
    """Check all silver entries and write results and counts."""
    index = index_store.load_index(
        INDEX, read_corpus_hash(RUN / "inputs/corpus_hash.txt")
    )
    meta = {}
    for line in (RUN / "silver/silver_meta.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        meta[d["entry_id"]] = d
    cls = {}
    for line in (RUN / "silver/strata.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        cls[d["entry_id"]] = d["class"]
    raws: dict[str, str] = {}
    for p in sorted((RUN / "silver").glob("*/in/*/*.jsonl")):
        if p.parts[-4] == "negatives":
            continue
        for line in p.open(encoding="utf-8"):
            d = json.loads(line)
            for key, e in d["bib_entries"].items():
                raws[f"{d['paper_id']}#{key}"] = e["bib_entry_raw"]
    cache: dict[str, Work | None] = {}
    rows = []
    for eid, m in meta.items():
        wid = m["label_work"]
        if wid not in cache:
            cache[wid] = index_store.find_by_work_id(index, OpenAlexId(wid))
        work = cache[wid]
        raw = raws[eid]
        if work is None:
            res = ("unassessable", "gold_work_not_in_index", False, 0.0, "missing")
        else:
            res = assess(raw, work)
        rows.append(
            {
                "entry_id": eid, "split": m["split"], "class": cls.get(eid, "?"),
                "era": m["era"], "year": m["year"], "label_source": m["label_source"],
                "work": wid, "label": res[0], "reason": res[1],
                "surname_hit": res[2], "title_overlap": round(res[3], 3),
                "year_check": res[4],
            }
        )
    with gzip.open(OUT / "results.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    write_summary(rows)
    return 0


def pct(a: int, b: int) -> str:
    """Format a share."""
    return f"{100 * a / b:5.1f}%" if b else "   n/a"


def write_summary(rows: list[dict]) -> None:
    """Write summary.txt."""
    out: list[str] = []
    n = len(rows)
    lab = Counter(r["label"] for r in rows)
    out.append(f"Silver label check (dev207 automatic rule), {n} entries")
    out.append("pass = validated; fail = mapping_suspicious; "
               "unassessable = signals too weak to decide")
    out.append("")
    for k in ("validated", "unassessable", "mapping_suspicious"):
        out.append(f"{k:20s} {lab[k]:6d} {pct(lab[k], n)}")
    out.append("")

    def table(title: str, keyf) -> None:
        g: dict = defaultdict(Counter)
        for r in rows:
            g[keyf(r)][r["label"]] += 1
        out.append(title)
        out.append(f"{'group':44s} {'n':>6s} {'pass':>7s} {'unassess':>9s} "
                   f"{'suspicious':>11s}")
        for k in sorted(g):
            c = g[k]
            t = sum(c.values())
            out.append(f"{str(k):44s} {t:6d} {pct(c['validated'], t):>7s} "
                       f"{pct(c['unassessable'], t):>9s} "
                       f"{pct(c['mapping_suspicious'], t):>11s}")
        out.append("")

    table("By class x era", lambda r: f"{r['class']} | {r['era']}")
    table("By class", lambda r: r["class"])
    table("By era", lambda r: r["era"])
    table("By split", lambda r: r["split"])
    table("By label source", lambda r: r["label_source"])
    table("By citing-paper year", lambda r: r["year"])
    fails = [r for r in rows if r["label"] != "validated"]
    out.append("Failure modes (non-validated entries)")
    for k, v in Counter(r["reason"] for r in fails).most_common():
        out.append(f"  {k:32s} {v:6d} {pct(v, len(fails))} of failures")
    out.append("")
    out.append("Failure modes by class")
    g2: dict = defaultdict(Counter)
    for r in fails:
        g2[r["class"]][r["reason"]] += 1
    for k in sorted(g2):
        out.append(f"  {k}: " + ", ".join(f"{a}={b}" for a, b in g2[k].most_common()))
    out.append("")
    out.append("Signals over all entries (surname_hit, year_check)")
    for k, v in sorted(Counter((r["surname_hit"], r["year_check"]) for r in rows).items()):
        out.append(f"  {k}: {v}")
    (OUT / "summary.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:12]))


if __name__ == "__main__":
    sys.exit(main())
