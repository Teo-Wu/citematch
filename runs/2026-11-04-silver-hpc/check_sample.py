"""Sanity checks and weight tables for the HPC unarXive sample.

Run from the repository root root:
``python3 -I runs/2026-11-04-silver-hpc/check_sample.py``. It reads
``sample/`` and the excluded-id list, prints the check results and writes
``weights.tsv`` and ``checks.txt`` next to this script.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "sample" / "unarxive_sample.jsonl.gz"
MANIFEST = HERE / "sample" / "unarxive_sample.jsonl.gz.manifest.json"
EXCLUDED = HERE.parents[1] / "tools" / "dataset" / "export_excluded_ids.txt"
EXCLUDED_YEAR = 1998
FRAME_2018 = 121882
STAGING_2018 = 91008
LOG: list[str] = []


def say(text: str) -> None:
    LOG.append(text)
    print(text)


def id_year(paper_id: str) -> int:
    """Return the id year: old-style ids ``cat/YYMMnnn``, new ``YYMM.nnnn``."""
    match = re.fullmatch(r"(?:[a-z.\-]+/)?(\d{2})(\d{2})[\d.]*\d", paper_id)
    if match is None:
        raise ValueError(paper_id)
    yy = int(match.group(1))
    return 1900 + yy if yy >= 91 else 2000 + yy


def main() -> int:
    manifest = json.loads(MANIFEST.read_text())
    excluded = {
        line.strip()
        for line in EXCLUDED.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }
    papers = [json.loads(x) for x in gzip.open(SAMPLE, "rt")]
    failures = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        failures += not ok
        say(f"{'PASS' if ok else 'FAIL'}  {name} {detail}".rstrip())

    check("paper count equals manifest", len(papers) == manifest["papers_written"],
          f"({len(papers)})")
    check("paper ids unique", len({p["paper_id"] for p in papers}) == len(papers))
    # 1. written counts per (year, role)
    got: Counter[tuple[str, int]] = Counter()
    for p in papers:
        for role in p["roles"]:
            got[(role, p["year"])] += 1
    want = {(s["role"], s["year"]): s["written"] for s in manifest["strata"]}
    diff = {k: (got.get(k, 0), want.get(k, 0))
            for k in set(got) | set(want) if got.get(k, 0) != want.get(k, 0)}
    check("written counts per (year, role) equal manifest", not diff,
          f"({len(want)} strata; diff {diff})")
    # 2. entries
    n_entries = sum(len(p["bib_entries"]) for p in papers)
    check("bib entry count equals manifest", n_entries == manifest["per_source"]["staging"]["entries"], f"({n_entries})")
    # NOTE: every id container must be empty; entries carry only raw text and
    # the extracted contained_* lists, so any non-empty "ids" key is a failure.
    with_ids = sum(
        1 for p in papers for e in p["bib_entries"].values() if e.get("ids")
    )
    check("no bib entry carries ids", with_ids == 0, f"({with_ids})")
    # 3. excluded ids
    hit = sorted(p["paper_id"] for p in papers if p["paper_id"] in excluded)
    check("no excluded id present", not hit, f"({len(excluded)} listed; hits {hit})")
    # 4. per-paper fields
    missing = [p["paper_id"] for p in papers
               if not (p.get("parse") and p.get("source") and p.get("weights"))]
    check("parse, source and weights present on every paper", not missing,
          f"(missing {missing[:5]})")
    check("weights keys equal roles", all(set(p["weights"]) == set(p["roles"]) for p in papers))
    # 5. years
    bad = [p["paper_id"] for p in papers if id_year(p["paper_id"]) != p["year"]]
    check("year field equals id year", not bad, f"(bad {bad[:5]})")
    bad = [p["paper_id"] for p in papers
           if (1900 + p["month"] // 100 if p["month"] // 100 >= 91
               else 2000 + p["month"] // 100) != id_year(p["paper_id"])]
    check("year from month equals id year", not bad, f"(bad {bad[:5]})")
    check("manifest year_mismatch_id_vs_month is 0",
          manifest["year_mismatch_id_vs_month"] == 0)
    # frame decision totals
    m_main = sum(v for (r, y), v in got.items() if r == "M" and y >= 2000)
    pool = sum(v for (r, y), v in got.items() if r == "pool")
    say(f"INFO  M written 2000-2024: {m_main}; pool written: {pool}; "
        f"1998 papers: {sum(1 for p in papers if p['year'] == EXCLUDED_YEAR)}")
    # The 1300 of the frame decision counts the one 1998 paper; 1299 are 2000-2024.
    check("M is 1300 (1299 in 2000-2024 plus one 1998) and pool is 2423",
          (m_main + 1, pool) == (1300, 2423))
    months_2018 = sorted({p["month"] for p in papers if p["year"] == 2018})
    say(f"INFO  2018 months present: {months_2018}")
    # Weights. Design weight = eligible papers present in staging / written.
    # Staging presence per year comes from the manifest; excluded ids are
    # removed by id year (2018: only months 1801-1810, the staging range).
    # This assumes every excluded id of those months is present in staging,
    # which the manifest does not record.
    wt = {(s["role"], s["year"]): s for s in manifest["strata"]}
    staged = {int(y): n for y, n in manifest["staging"]["papers_per_year"].items()}
    excl_year: Counter[int] = Counter()
    for pid in excluded:
        y = id_year(pid)
        if y == 2018 and int(re.sub(r"\D", "", pid)[2:4]) > 10:
            continue
        excl_year[y] += 1
    design: dict[tuple[str, int], float] = {}
    rows = ["role\tyear\tn\tstaging_papers\tstaging_excluded\tstaging_eligible\t"
            "design_weight\tframe_eligible\tpoststrat_frame_weight\tframe_minus_staging\tnote"]
    for (role, year) in sorted(got, key=lambda k: (k[0], k[1])):
        n = got[(role, year)]
        s_el = staged[year] - excl_year[year]
        f_el = wt[(role, year)]["eligible"]
        design[(role, year)] = s_el / n
        note = ""
        if year == EXCLUDED_YEAR:
            note = "excluded stratum (frame decision); staging holds 9801-9802 only"
        if year == 2018:
            note = ("staging stops at 1810; frame_weight is the post-stratified "
                    "weight and assumes Nov-Dec papers are exchangeable with Jan-Oct")
        rows.append(
            f"{role}\t{year}\t{n}\t{staged[year]}\t{excl_year[year]}\t{s_el}\t"
            f"{s_el / n:.4f}\t{f_el}\t{f_el / n:.4f}\t{f_el - s_el}\t{note}"
        )
    (HERE / "weights.tsv").write_text("\n".join(rows) + "\n")
    gaps = {y: wt[("M", y)]["eligible"] - (staged[y] - excl_year[y])
            for y in sorted(staged) if ("M", y) in wt and 2000 <= y <= 2024}
    say(f"INFO  frame minus staging-eligible per year: {gaps}")
    # Per-paper weights are the manifest (frame) weights; compare for the record.
    off = [p["paper_id"] for p in papers for r, w in p["weights"].items()
           if abs(w - wt[(r, p["year"])]["weight"]) > 1e-6]
    check("paper weights equal manifest frame weights", not off, f"({off[:5]})")
    # Kish design effect for M, 2000-2024, with staging design weights
    ws = [design[("M", p["year"])] for p in papers
          if "M" in p["roles"] and p["year"] >= 2000]
    deff = len(ws) * sum(w * w for w in ws) / sum(ws) ** 2
    say(f"INFO  Kish design effect M 2000-2024 (staging design weights): "
        f"n={len(ws)}, deff={deff:.3f}, effective n={len(ws) / deff:.1f}")
    ws = [wt[("M", p["year"])]["eligible"] / got[("M", p["year"])] for p in papers
          if "M" in p["roles"] and p["year"] >= 2000]
    say(f"INFO  Kish design effect M 2000-2024 (frame weights): "
        f"deff={len(ws) * sum(w * w for w in ws) / sum(ws) ** 2:.3f}")
    per = defaultdict(int)
    for p in papers:
        per[p["parse"]] += 1
    say(f"INFO  papers per parse: {dict(per)}; per source: "
        f"{dict(Counter(p['source'] for p in papers))}")
    (HERE / "checks.txt").write_text("\n".join(LOG) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
