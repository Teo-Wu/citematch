"""Count the checkpoint numbers of stage H2 and write them as JSON and text.

The numbers are: the entries, the id-bearing entries (an arXiv id or a DOI
found in the raw string or the structured fields, with the identifier
patterns of ``BuildSilverSet.find_ids``) and the entries that ``resolve_ids``
resolved, per era and per five-year bin of the citing paper, for all papers
and for role M; the silver size per class and era; the judged stratum per
flag and year bin; and the leakage check of the silver manifest. Counts are
unweighted. Run from the repository root root after ``run.sh``:
``uv run --frozen python runs/2026-11-04-silver-hpc/Checkpoint.py``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType

RUN = Path(__file__).parent
ROOT = RUN.parents[1]


def _load(name: str) -> ModuleType:
    path = ROOT / "tools" / "dataset" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def get_bin(year: int) -> str:
    """Return the five-year bin of a year, 2000-2004 and so on."""
    if year < 2000:
        return str(year)
    first = year - year % 5
    return f"{first}-{first + 4}"


def main() -> int:
    """Count, then write ``checkpoint.json`` and print the tables."""
    silver_tool = _load("BuildSilverSet")
    sources = silver_tool.read_sample(silver_tool.find_sample_chunks(RUN / "split"))
    resolved_paths = sorted((RUN / "resolve_ids").glob("*/*/*/resolved.jsonl"))
    works, ambiguous = silver_tool.read_label_works(resolved_paths)
    resolved = set(works) | set(ambiguous)
    table: dict[str, Counter[str]] = {}
    for s in sources:
        bearing = bool(silver_tool.find_ids(s.entry).ordered)
        hit = s.entry.entry_id in resolved
        scopes = ["all"] + (["M"] if "M" in s.paper.roles else [])
        for scope in scopes:
            for axis, value in (("era", s.era), ("bin", get_bin(s.year))):
                for key in (f"{scope}|{axis}|{value}", f"{scope}|total|all"):
                    if axis == "bin" and key.endswith("|all"):
                        continue
                    row = table.setdefault(key, Counter())
                    row["entries"] += 1
                    row["id_bearing"] += bearing
                    row["resolved"] += hit
                    row["resolved_not_bearing"] += hit and not bearing
    resolution = {
        key: {
            **row,
            "rate": round(row["resolved"] / row["id_bearing"], 4)
            if row["id_bearing"]
            else None,
        }
        for key, row in sorted(table.items())
    }
    silver_manifest = json.loads((RUN / "silver" / "manifest.json").read_text())
    hand_manifest = json.loads((RUN / "hand" / "manifest.json").read_text())
    report = {
        "resolution": resolution,
        "silver_selected": silver_manifest["selected"],
        "silver_by_class_era": silver_manifest["selected_by_class_era"],
        "silver_rejected": silver_manifest["rejected"],
        "silver_negatives": silver_manifest["negatives"],
        "leakage_check": silver_manifest["leakage_check"],
        "hand_items": hand_manifest["items"],
        "hand_by_flag_bin": hand_manifest["era_bins"],
    }
    (RUN / "checkpoint.json").write_text(json.dumps(report, indent=1) + "\n")
    for key, row in resolution.items():
        print(key, dict(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
