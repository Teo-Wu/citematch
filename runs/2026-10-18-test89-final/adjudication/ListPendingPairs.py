"""List the pairs of the final test89 runs that no adjudication covers yet.

Ad-hoc script of this run record. It reuses ``BuildPendingSheet.py`` of
the earlier test89-v7 record (``inputs/adjudication-test89-v7``) with the runs
of this record (H1, H2, H3, H4), and
treats as covered, besides the existing adjudication and the author verdicts of
2026-10-17, the 14 pairs that the three blind judges of the v7 record judged
(key file at ``KEY_V7``). Prints one line per pending pair and the counts; with
an argument it also writes the pairs as a key file for ``Summarize.py`` (keep it
out of the repository). Run it from the repository root with ``uv run python``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, "runs/2026-10-18-test89-final/inputs/adjudication-test89-v7")
import BuildPendingSheet as v7  # noqa: E402

R = Path("runs/2026-10-18-test89-final")
PIPE = R / "pipeline"
CT = "chain_exact_title+title_bm25+biblio"
KEY_V7 = Path("<openalex-root>/test89v7-adjudication-key/key.jsonl")


def main() -> None:
    """Print the pending pairs of the runs of this record."""
    sheet = v7.sheet_tool
    gold = sheet.read_gold(v7.LABELS)
    runs = [
        ("H1", PIPE / "gemma" / CT),
        ("H2", PIPE / "gemma" / "exact_title"),
        ("H3", PIPE / "grobid" / CT),
        ("H4", PIPE / "llama" / CT),
    ]
    pool = sheet.collect_pool(runs, gold, v7.TOP_K)
    known = {(str(k["gold"]), str(k["candidate"])) for k in sheet.read_jsonl(v7.KEY)}
    known |= {(str(k["gold"]), str(k["candidate"])) for k in sheet.read_jsonl(KEY_V7)}
    known |= v7.AUTHOR_2026_10_17
    aliases = v7.read_aliases()
    members: dict[str, set[str]] = {}
    for row in sheet.read_jsonl(v7.CLASSES):
        gold_id = str(row["gold"]["value"])  # type: ignore[index]
        members[gold_id] = {str(m["value"]) for m in row["members"]}  # type: ignore[union-attr]
    pending = []
    for (gold_id, cand), proposed in sorted(pool.items()):
        if (gold_id, cand) in known:
            continue
        if any(cand in aliases.get(m, ()) for m in members.get(gold_id, {gold_id})):
            continue
        if any(cand in new and (gold_id, old) in known for old, new in aliases.items()):
            continue
        pending.append(((gold_id, cand), proposed))
    print(f"pooled pairs\t{len(pool)}")
    print(f"pending pairs\t{len(pending)}")
    for (gold_id, cand), proposed in pending:
        print(f"{gold_id}\t{cand}\t{proposed}")
    if len(sys.argv) > 1:
        out = Path(sys.argv[1])
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as handle:
            for (gold_id, cand), _ in pending:
                row = {"gold": gold_id, "candidate": cand}
                handle.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
