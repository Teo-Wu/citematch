"""Write the scored rows of one split of the F5c silver evaluation.

F5c scores its own decisions (``chain-<split>/pipeline`` of this record)
against the D1 labels of F5b (``runs/2026-11-08-f5b-silver/chain-<split>``).
As F5b's ``MakeGold.py`` does, this script keeps the rows of the positive
chunk whose entry is a kept positive, so that ``Evaluate.py`` sees one
label per entry, and writes them to ``chain-<split>/scored/<year>/``. The N2
chunks are used unchanged.

It stops if a kept positive is missing from the F5c run, or if its entry
row differs from the one that F5b scored (same masked reference and same
preparation as RW4-M). Usage, from the repository root:
``python3 MakeScored.py SPLIT``.
"""

import json
import sys
from pathlib import Path

N = Path("runs/2026-11-08-f5c-silver")
F5B = Path("runs/2026-11-08-f5b-silver")
CT = "chain_exact_title+title_bm25+biblio"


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


def main(split: str) -> None:
    """Write the entries, decisions and retrievals of the kept positives."""
    kept = {
        row["entry_id"]
        for row in read_jsonl(F5B / f"chain-{split}" / "gold" / "labels.jsonl")
    }
    pipeline = N / f"chain-{split}" / "pipeline"
    out = N / f"chain-{split}" / "scored"
    seen: set[str] = set()
    for entries_path in sorted(pipeline.glob(f"prep/*/{split}/entries.jsonl")):
        year = entries_path.parent.parent.name
        rows = [r for r in read_jsonl(entries_path) if r["entry_id"] in kept]
        old = F5B / f"chain-{split}" / "scored" / year / "entries.jsonl"
        if rows != read_jsonl(old):
            sys.exit(f"entry rows differ from F5b in {year}")
        seen.update(r["entry_id"] for r in rows)
        write_jsonl(out / year / "entries.jsonl", rows)
        for name in ("decisions", "retrievals"):
            source = pipeline / CT / year / split / f"{name}.jsonl"
            write_jsonl(
                out / year / f"{name}.jsonl",
                [r for r in read_jsonl(source) if r["entry_id"] in kept],
            )
    if seen != kept:
        sys.exit(f"{len(kept - seen)} kept positives missing from the F5c run")
    print(split, "kept", len(kept))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("dev", "test"):
        sys.exit("usage: MakeScored.py dev|test")
    main(sys.argv[1])
