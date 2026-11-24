"""Count the kept positives without an extracted title, per extractor and era.

For every extractor whose extractions exist (``gemma`` from the F5c record,
``llama`` and ``grobid`` from this record), the script counts the kept
positives of the D1 labels of F5b whose extraction has no title (status
``no_result``, or a row without a title), overall and per era bin of the
citing paper (the bins of the era headline: 2000-2014, 2015-2022, 2023+;
years from ``entry-years.jsonl`` of F5b). It prints one tab-separated table.
Usage, from the repository root: ``python3 NoTitle.py``.
"""

import json
from pathlib import Path

N = Path("runs/2026-11-08-silver-extractors-full")
F5B = Path("runs/2026-11-08-f5b-silver/chain-test")
F5C = Path("runs/2026-11-08-f5c-silver/chain-test/pipeline")
BINS = (
    ("2000-2014", 2000, 2014),
    ("2015-2022", 2015, 2022),
    ("2023+", 2023, 9999),
)


def read_jsonl(path: Path) -> list[dict]:
    """Read every non-empty line of a JSONL file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def get_bin(year: int) -> str:
    """Return the era bin of a citing-paper year."""
    for name, low, high in BINS:
        if low <= year <= high:
            return name
    raise ValueError(f"year {year} is in no era bin")


def main() -> None:
    """Print the share of kept positives without a title per extractor and bin."""
    kept = {r["entry_id"] for r in read_jsonl(F5B / "gold" / "labels.jsonl")}
    era = {
        r["entry_id"]: get_bin(r["year"])
        for r in read_jsonl(F5B / "entry-years.jsonl")
        if r["entry_id"] in kept
    }
    roots = {
        "gemma": F5C,
        "llama": N / "llama" / "pipeline",
        "grobid": N / "grobid" / "pipeline",
    }
    names = ["all"] + [name for name, _, _ in BINS]
    print("extractor\t" + "\t".join(f"{n} (no title / n)" for n in names))
    for extractor, root in roots.items():
        paths = sorted(root.glob("extract/*/test/extractions.jsonl"))
        if not paths:
            continue
        total = dict.fromkeys(names, 0)
        missing = dict.fromkeys(names, 0)
        for path in paths:
            for row in read_jsonl(path):
                if row["entry_id"] not in kept:
                    continue
                untitled = row["status"] != "ok" or not row.get("title")
                for name in ("all", era[row["entry_id"]]):
                    total[name] += 1
                    missing[name] += untitled
        cells = [
            f"{100 * missing[n] / total[n]:.1f} % ({missing[n]}/{total[n]})"
            for n in names
        ]
        print(extractor + "\t" + "\t".join(cells))


if __name__ == "__main__":
    main()
