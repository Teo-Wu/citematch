"""Build an extraction-only input from every item of the judge sheet.

The judged stratum has no verdicts yet, but the extraction of an entry
depends only on its raw string (the cache key holds no entry id). This
script writes all sheet items of ``hand/key.jsonl`` as unlabelled papers in
the layout of ``HandStratum.py merge`` (``in/<year>/sheet.jsonl``), so the
stage ``prefetch`` of ``run.sh`` can extract them now. After the merge,
``MakeInput.py`` builds the real input from ``hand/merged``, and the chain
replays these answers from the same cache.

Usage: python MakeSheetInput.py KEY_JSONL OUT_DIR
"""

import json
import sys
from pathlib import Path


def main(key: Path, out: Path) -> None:
    papers: dict[tuple[str, str], dict] = {}
    for line in key.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        paper = papers.setdefault(
            (str(row["year"]), str(row["paper_id"])),
            {"paper_id": row["paper_id"], "bib_entries": {}},
        )
        paper["bib_entries"][row["bib_key"]] = {
            "bib_entry_raw": row["raw"],
            # The key holds texts; the chunk format wants objects.
            "contained_arXiv_ids": [{"id": t} for t in row["contained_arXiv_ids"]],
            "contained_links": [{"url": t} for t in row["contained_links"]],
        }
    for year in sorted({y for y, _ in papers}):
        path = out / "in" / year / "sheet.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for (y, _), paper in sorted(papers.items()):
                if y == year:
                    handle.write(json.dumps(paper, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
