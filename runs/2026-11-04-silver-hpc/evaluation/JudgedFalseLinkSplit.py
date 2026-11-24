"""Split the false links on the judged negatives by entry form.

Reads the 84 judge-verified negatives of ``chain-hand`` (input ``n2.jsonl`` and
the chain decisions ``n2/decisions.jsonl``), classifies each raw entry with
``classify_form`` and counts the linked ones per form (a decision with a work
id is a link). Writes ``judged-falselink-split.json`` with the Wilson 95 %
interval per group. The total must equal ``negative`` of
``chain-hand/evaluation/strata-chain.json``. Run from the repository root root with
``uv run python runs/2026-11-04-silver-hpc/evaluation/JudgedFalseLinkSplit.py``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from citematch.evaluation.citation_type_rules import classify_form

HAND = Path("runs/2026-11-04-silver-hpc/chain-hand")
CHAIN = HAND / "pipeline/chain_exact_title+title_bm25+biblio"
OUT = Path("runs/2026-11-04-silver-hpc/evaluation/judged-falselink-split.json")
Z = 1.959964


def wilson(k: int, n: int) -> list[float]:
    """Return the 95 % Wilson interval of ``k`` of ``n``."""
    p = k / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * (p * (1 - p) / n + Z * Z / (4 * n * n)) ** 0.5 / (1 + Z * Z / n)
    return [centre - half, centre + half]


def main() -> None:
    raw: dict[str, str] = {}
    for path in sorted((HAND / "input/in").glob("*/n2.jsonl")):
        for line in path.open():
            paper = json.loads(line)
            for key, entry in paper["bib_entries"].items():
                raw[f"{paper['paper_id']}#{key}"] = entry["bib_entry_raw"]
    linked: dict[str, bool] = {}
    for path in sorted(CHAIN.glob("*/n2/decisions.jsonl")):
        for line in path.open():
            d = json.loads(line)
            linked[d["entry_id"]] = d["work_id"] is not None
    assert set(raw) == set(linked), "inputs and decisions differ"
    n: Counter[str] = Counter()
    k: Counter[str] = Counter()
    for entry_id, text in raw.items():
        form = classify_form(text)
        for g in (form.value, "all"):
            n[g] += 1
            k[g] += linked[entry_id]
    result = {
        g: {
            "n": n[g],
            "linked": k[g],
            "rate": k[g] / n[g],
            "wilson": wilson(k[g], n[g]),
        }
        for g in sorted(n)
    }
    OUT.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({g: (k[g], n[g]) for g in sorted(n)}))


if __name__ == "__main__":
    main()
