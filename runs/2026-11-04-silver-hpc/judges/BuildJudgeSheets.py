"""Write the blinded judge sheets of stage H5a.

- ``hand288/sheet.jsonl``: a byte copy of ``hand/sheet.jsonl`` (item id and raw
  string only; the key stays in ``hand/key.jsonl``).
- ``silvercheck100/sheet.jsonl``: 100 silver entries for the label-correctness
  check, drawn with ``random.Random(42)`` without replacement inside each era,
  proportional to the era sizes (largest remainder), then shuffled and numbered
  ``S001`` to ``S100``. A row shows the masked string and the metadata of the
  work that the silver label names. The key (entry, era, class, label source,
  automatic check label) is ``keys/silvercheck100_key.jsonl``.

Run from the repository root root::

    .venv/bin/python runs/2026-11-04-silver-hpc/judges/BuildJudgeSheets.py
"""

from __future__ import annotations

import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from citematch.core.contracts import OpenAlexId
from citematch.storage import index_store
from citematch.storage.openalex import read_corpus_hash

RUN = Path("runs/2026-11-04-silver-hpc")
OUT = RUN / "judges"
INDEX = Path(os.environ["INDEX_CACHE"]) / (
    "634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538"
)
SEED = 42
TOTAL = 100


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Share ``total`` draws over the eras by the largest-remainder rule."""
    n = sum(sizes.values())
    exact = {k: total * v / n for k, v in sizes.items()}
    got = {k: int(x) for k, x in exact.items()}
    for k in sorted(exact, key=lambda k: (-(exact[k] - got[k]), k)):
        if sum(got.values()) >= total:
            break
        got[k] += 1
    return got


def main() -> int:
    """Write both sheets and the key of the silver check."""
    (OUT / "hand288").mkdir(parents=True, exist_ok=True)
    (OUT / "silvercheck100").mkdir(parents=True, exist_ok=True)
    (OUT / "keys").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RUN / "hand/sheet.jsonl", OUT / "hand288/sheet.jsonl")

    check = {}
    with (RUN / "labelcheck/results.jsonl.gz").open("rb") as raw:
        import gzip

        for line in gzip.open(raw, "rt", encoding="utf-8"):
            r = json.loads(line)
            check[r["entry_id"]] = r
    raws: dict[str, str] = {}
    for p in sorted((RUN / "silver").glob("*/in/*/*.jsonl")):
        if p.parts[-4] == "negatives":
            continue
        for line in p.open(encoding="utf-8"):
            d = json.loads(line)
            for key, e in d["bib_entries"].items():
                raws[f"{d['paper_id']}#{key}"] = e["bib_entry_raw"]
    by_era: dict[str, list[str]] = {}
    for eid in sorted(check):
        by_era.setdefault(check[eid]["era"], []).append(eid)
    quota = allocate({k: len(v) for k, v in by_era.items()}, TOTAL)
    rng = random.Random(SEED)
    chosen: list[str] = []
    for era in sorted(by_era):
        chosen += rng.sample(by_era[era], quota[era])
    rng.shuffle(chosen)

    index = index_store.load_index(
        INDEX, read_corpus_hash(RUN / "inputs/corpus_hash.txt")
    )
    with (OUT / "silvercheck100/sheet.jsonl").open("w", encoding="utf-8") as sheet, (
        OUT / "keys/silvercheck100_key.jsonl"
    ).open("w", encoding="utf-8") as key:
        for i, eid in enumerate(chosen, 1):
            c = check[eid]
            work = index_store.find_by_work_id(index, OpenAlexId(c["work"]))
            assert work is not None, c["work"]
            item = f"S{i:03d}"
            row = {
                "item_id": item,
                "raw": raws[eid],
                "gold_work_id": c["work"],
                "gold_title": work.title,
                "gold_authors": list(work.authors or ()),
                "gold_year": work.year,
                "gold_venue": work.venue,
                "gold_doi": work.doi,
            }
            sheet.write(json.dumps(row, ensure_ascii=False) + "\n")
            k = {"item_id": item, "entry_id": eid}
            for f in ("split", "era", "class", "year", "label_source", "label",
                      "reason", "surname_hit", "title_overlap", "year_check"):
                k[f if f != "label" else "auto_check"] = c[f]
            key.write(json.dumps(k, ensure_ascii=False) + "\n")
    print(quota, Counter(check[e]["class"] for e in chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
