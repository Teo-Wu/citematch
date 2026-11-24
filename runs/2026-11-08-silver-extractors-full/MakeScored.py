"""Write the scored rows of one extractor of the silver extractor comparison.

A copy of ``runs/2026-11-08-f5c-silver/MakeScored.py`` for the test split
only, with the extractor as the argument. The decisions of ``gemma`` are those
of the F5c record (``runs/2026-11-08-f5c-silver/chain-test/pipeline``); those
of ``llama`` and ``grobid`` are in ``<extractor>/pipeline`` of this record.
As F5c does, the script keeps the rows of the positive chunk whose entry is a
kept positive of the D1 labels of F5b, so that ``Evaluate.py`` sees one label
per entry, and writes them to ``<extractor>/scored/<year>/``. The N2 chunks
are used unchanged.

It stops if a kept positive is missing from the run, or if its entry row
differs from the one that F5b scored (same masked reference and the same
preparation for every extractor). Usage, from the repository root:
``python3 MakeScored.py gemma|llama|grobid``.
"""

import json
import sys
from pathlib import Path

N = Path("runs/2026-11-08-silver-extractors-full")
F5B = Path("runs/2026-11-08-f5b-silver")
F5C = Path("runs/2026-11-08-f5c-silver")
CT = "chain_exact_title+title_bm25+biblio"
SPLIT = "test"
EXTRACTORS = ("gemma", "llama", "grobid")


def read_jsonl(path: Path) -> list[dict]:
    """Read every non-empty line of a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSONL, creating the parent directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_pipeline(extractor: str) -> Path:
    """Return the pipeline directory that holds the decisions of an extractor."""
    if extractor == "gemma":
        return F5C / f"chain-{SPLIT}" / "pipeline"
    return N / extractor / "pipeline"


def main(extractor: str) -> None:
    """Write the entries, decisions and retrievals of the kept positives."""
    kept = {
        row["entry_id"]
        for row in read_jsonl(F5B / f"chain-{SPLIT}" / "gold" / "labels.jsonl")
    }
    pipeline = get_pipeline(extractor)
    out = N / extractor / "scored"
    seen: set[str] = set()
    for entries_path in sorted(pipeline.glob(f"prep/*/{SPLIT}/entries.jsonl")):
        year = entries_path.parent.parent.name
        rows = [r for r in read_jsonl(entries_path) if r["entry_id"] in kept]
        old = F5B / f"chain-{SPLIT}" / "scored" / year / "entries.jsonl"
        if rows != read_jsonl(old):
            sys.exit(f"entry rows differ from F5b in {year}")
        seen.update(r["entry_id"] for r in rows)
        write_jsonl(out / year / "entries.jsonl", rows)
        for name in ("decisions", "retrievals"):
            source = pipeline / CT / year / SPLIT / f"{name}.jsonl"
            write_jsonl(
                out / year / f"{name}.jsonl",
                [r for r in read_jsonl(source) if r["entry_id"] in kept],
            )
    if seen != kept:
        sys.exit(f"{len(kept - seen)} kept positives missing from the run")
    print(extractor, "kept", len(kept))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in EXTRACTORS:
        sys.exit("usage: MakeScored.py gemma|llama|grobid")
    main(sys.argv[1])
