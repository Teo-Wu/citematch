"""Write the scored rows of every variant of the silver step ablation.

As F5c's ``MakeScored.py`` does, this script keeps the rows of the positive
chunk whose entry is a kept positive (the D1 labels of F5b), so that the
evaluation tools see one label per entry. The kept entries are read from the
entry rows that F5c scored (``runs/2026-11-08-f5c-silver/chain-test/scored``),
which F5c checked against F5b. For every variant the decisions and the
retrievals of the positive chunk are filtered to those entries and written to
``OUT/<variant>/<year>/``. The N2 chunks are used unchanged by the caller.

It stops if a kept positive has no decision in a variant. Usage, from the
repository root: ``python3 Scored.py OUT VARIANT=DIR [VARIANT=DIR ...]``,
where ``DIR`` holds the year directories of the variant.
"""

import json
import sys
from pathlib import Path

F5C_SCORED = Path("runs/2026-11-08-f5c-silver/chain-test/scored")
SPLIT = "test"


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


def main(out: Path, variants: list[tuple[str, Path]]) -> None:
    """Write the decisions and retrievals of the kept positives per variant."""
    years = sorted(p.parent.name for p in F5C_SCORED.glob("*/entries.jsonl"))
    for name, source in variants:
        total = 0
        for year in years:
            kept = {
                row["entry_id"]
                for row in read_jsonl(F5C_SCORED / year / "entries.jsonl")
            }
            for kind in ("decisions", "retrievals"):
                rows = [
                    row
                    for row in read_jsonl(source / year / SPLIT / f"{kind}.jsonl")
                    if row["entry_id"] in kept
                ]
                if {row["entry_id"] for row in rows} != kept:
                    sys.exit(f"{name} {year}: kept positives missing in {kind}")
                write_jsonl(out / name / year / f"{kind}.jsonl", rows)
            total += len(kept)
        print(name, "kept", total)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: Scored.py OUT VARIANT=DIR [VARIANT=DIR ...]")
    pairs = [arg.split("=", 1) for arg in sys.argv[2:]]
    main(Path(sys.argv[1]), [(name, Path(path)) for name, path in pairs])
