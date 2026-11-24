"""Build the blind sheet of the pairs of the final test89 runs that are pending.

Ad-hoc script of this run record (test-set protocol, section 20, "Adjudication").
It pools, as ``tools/provenance/BuildAdjudicationSheet.py`` does (section 14,
point 6), the decided work and the first 5 candidates of every decision of the
runs H1, H2, H3 and H4, and drops every pair that is already covered:

- the pair is in the key file of the existing adjudication
  (``runs/2026-10-18-test89-final/inputs/adjudication-test89/key.jsonl``), in the key file of the
  v7 sheet (``KEY_V7``) or is one of the two author verdicts of 2026-10-17;
- the candidate is a work of the gold alias map that stands for the gold work
  or a member of its version class (same work by identifier);
- the candidate is a work of the gold alias map for an old id that the key
  file holds with the same gold work (same identifier, same verdict).

The rest is written as the blind sheet, in the format of the existing one, and
the key file. The key file names the runs and must stay out of the repository
until the author has returned the verdicts. Run it from the repository root
with ``uv run python``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, "tools/provenance")
import BuildAdjudicationSheet as sheet_tool  # noqa: E402

from citematch.core.contracts import OpenAlexId  # noqa: E402
from citematch.storage.index_store import find_by_work_id, load_index  # noqa: E402
from citematch.storage.openalex import read_corpus_hash  # noqa: E402

TOP_K = 5
R = Path("runs/2026-10-18-test89-final")
PIPE = R / "pipeline"
CT = "chain_exact_title+title_bm25+biblio"
RUNS = [
    ("H1", PIPE / "gemma" / CT),
    ("H2", PIPE / "gemma" / "exact_title"),
    ("H3", PIPE / "grobid" / CT),
    ("H4", PIPE / "llama" / CT),
]
LABELS = Path("data/test89/gold/labels.jsonl")
GOLD_SOURCE = Path("data/test89/gold/source/gold_test_seed42.jsonl")
CLASSES = Path("data/test89/gold/version_classes.jsonl")
KEY = Path("runs/2026-10-18-test89-final/inputs/adjudication-test89/key.jsonl")
KEY_V7 = Path("<openalex-root>/test89v7-adjudication-key/key.jsonl")
ALIAS = Path("runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv")
AUTHOR_2026_10_17 = {
    ("W2047414078", "W627792901"),
    ("W6891977675", "W7100001666"),
}
IDX = Path(
    "<openalex-root>/index-cache/"
    "634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538"
)
HASH = PIPE / "gemma" / "corpus_hash.txt"


def read_aliases() -> dict[str, set[str]]:
    """Return the recommended new ids per old id of the gold alias map."""
    aliases: dict[str, set[str]] = {}
    with ALIAS.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            new = {i.strip() for i in row["recommended_new_ids"].split(",")}
            aliases[row["old_id"]] = {i for i in new if i}
    return aliases


def main(out_dir: Path, key_out: Path) -> None:
    """Write the sheet to ``out_dir`` and the key file to ``key_out``."""
    gold = sheet_tool.read_gold(LABELS)
    pool = sheet_tool.collect_pool(RUNS, gold, TOP_K)
    known = {(str(k["gold"]), str(k["candidate"])) for k in sheet_tool.read_jsonl(KEY)}
    known |= {(str(k["gold"]), str(k["candidate"])) for k in sheet_tool.read_jsonl(KEY_V7)}
    known |= AUTHOR_2026_10_17
    aliases = read_aliases()
    members: dict[str, set[str]] = {}
    for row in sheet_tool.read_jsonl(CLASSES):
        gold_id = str(row["gold"]["value"])  # type: ignore[index]
        members[gold_id] = {str(m["value"]) for m in row["members"]}  # type: ignore[union-attr]
    pending = {}
    covered = {"key": 0, "alias_member": 0, "alias_key": 0}
    for (gold_id, cand), proposed in pool.items():
        if (gold_id, cand) in known:
            covered["key"] += 1
        elif any(cand in aliases.get(m, ()) for m in members.get(gold_id, {gold_id})):
            covered["alias_member"] += 1
        elif any(
            cand in new and (gold_id, old) in known for old, new in aliases.items()
        ):
            covered["alias_key"] += 1
        else:
            pending[(gold_id, cand)] = proposed
    index = load_index(IDX, read_corpus_hash(HASH))
    fallback = sheet_tool.read_gold_fallback(GOLD_SOURCE)
    ids = sorted({w for pair in pending for w in pair})
    described = {
        w: sheet_tool.describe(w, find_by_work_id(index, OpenAlexId(w)), fallback)
        for w in ids
    }
    rows, keys = sheet_tool.build(pending, described, seed=42)
    out_dir.mkdir(parents=True, exist_ok=True)
    columns = ["pair_id", "group"]
    columns += [f"{s}_{f}" for s in ("a", "b") for f in sheet_tool.FIELDS]
    columns += list(sheet_tool.JUDGE_COLUMNS)
    with (out_dir / "sheet.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    key_out.parent.mkdir(parents=True, exist_ok=True)
    with key_out.open("w", encoding="utf-8") as out:
        for key in keys:
            out.write(json.dumps(key, ensure_ascii=False) + "\n")
    print(f"pooled pairs\t{len(pool)}")
    print(f"covered by the key file or the author verdicts\t{covered['key']}")
    print(f"covered by alias of gold or member\t{covered['alias_member']}")
    print(f"covered by alias of a keyed candidate\t{covered['alias_key']}")
    print(f"pending pairs\t{len(pending)}")
    print(f"groups\t{len({r['group'] for r in rows})}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
