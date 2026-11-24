"""Build the scoring inputs of one split of the F5b silver evaluation.

F5b rescores the stored decisions of ``runs/2026-11-08-rework4-silver``
(RW4-M) against the silver set rebuilt with the D1 rule
(``silver/`` of this record, ``BuildSilverSet.py --index``). The D1 rule only
drops entries, so no new extraction or model call is needed. This script
checks that, and writes under ``chain-<split>/`` of this record:

- ``gold/labels.jsonl``, ``gold/version_classes.jsonl`` and
  ``gold/gold_source.jsonl``: as ``runs/2026-11-04-silver-hpc/chain/MakeInput.py``
  writes them, from the new silver set;
- ``strata.jsonl``: the strata rows of the kept positives and of the N2
  entries of the split;
- ``entry-years.jsonl``: ``entry_id`` and ``year`` of every kept positive,
  for ``EvaluateStrata.py --entry-years``;
- ``scored/<year>/{entries,decisions,retrievals}.jsonl``: the RW4-M rows of
  the positive chunk, restricted to the kept positives, so that
  ``Evaluate.py`` sees one label per entry. The N2 chunks are used unchanged
  from the RW4-M record.

It stops if a kept positive is not in the RW4-M run, if its masked
reference differs from the one the RW4-M run extracted, or if a label
changed. Usage, from the repository root: ``python3 MakeGold.py SPLIT``.
"""

import json
import sys
from pathlib import Path

ARXIV_DOI_PREFIX = "10.48550/arxiv."
N = Path("runs/2026-11-08-f5b-silver")
OLD_SILVER = Path("runs/2026-11-04-silver-hpc/silver")
RW4 = Path("runs/2026-11-08-rework4-silver")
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
    """Write the gold, strata, entry years and filtered rows of a split."""
    silver = N / "silver"
    out = N / f"chain-{split}"
    labels = read_jsonl(silver / split / "gold" / "labels.jsonl")
    kept = {row["entry_id"] for row in labels}
    old_labels = {
        row["entry_id"]: row
        for row in read_jsonl(OLD_SILVER / split / "gold" / "labels.jsonl")
    }
    if kept - set(old_labels):
        sys.exit(f"{len(kept - set(old_labels))} new positives: extraction needed")
    if any(old_labels[row["entry_id"]] != row for row in labels):
        sys.exit("a label changed")
    # The masked reference of every kept positive must be the one that RW4-M
    # extracted; then its stored decision applies unchanged.
    masked = {}
    for chunk in (silver / split / "in").glob("*/*.jsonl"):
        for paper in read_jsonl(chunk):
            for key, entry in paper["bib_entries"].items():
                masked[f"{paper['paper_id']}#{key}"] = entry["bib_entry_raw"]
    pipeline = RW4 / f"chain-{split}" / "pipeline"
    seen: set[str] = set()
    for entries_path in sorted(pipeline.glob(f"prep/*/{split}/entries.jsonl")):
        year = entries_path.parent.parent.name
        rows = [r for r in read_jsonl(entries_path) if r["entry_id"] in kept]
        for row in rows:
            if masked.get(row["entry_id"]) != row["raw"]:
                sys.exit(f"masked reference differs: {row['entry_id']}")
        seen.update(r["entry_id"] for r in rows)
        write_jsonl(out / "scored" / year / "entries.jsonl", rows)
        for name in ("decisions", "retrievals"):
            source = pipeline / CT / year / split / f"{name}.jsonl"
            write_jsonl(
                out / "scored" / year / f"{name}.jsonl",
                [r for r in read_jsonl(source) if r["entry_id"] in kept],
            )
    if seen != kept:
        sys.exit(f"{len(kept - seen)} kept positives missing from the RW4-M run")
    negative_ids = {
        row["entry_id"]
        for row in read_jsonl(silver / "negatives" / "cues.jsonl")
        if row["split"] == split
    }
    strata = [
        row
        for row in read_jsonl(silver / "strata.jsonl")
        if row["entry_id"] in kept
        or (row["class"] == "N2" and row["entry_id"] in negative_ids)
    ]
    assert len(strata) == len(kept) + len(negative_ids)
    write_jsonl(out / "strata.jsonl", strata)
    write_jsonl(out / "gold" / "labels.jsonl", labels)
    works = {row["work_id"]["value"] for row in labels}
    classes = [
        row
        for row in read_jsonl(silver / "version_classes.jsonl")
        if row["gold"]["value"] in works
    ]
    assert {row["gold"]["value"] for row in classes} == works
    write_jsonl(out / "gold" / "version_classes.jsonl", classes)
    source: list[dict] = []
    years: list[dict] = []
    for row in read_jsonl(silver / "silver_meta.jsonl"):
        if row["entry_id"] not in kept:
            continue
        years.append({"entry_id": row["entry_id"], "year": row["year"]})
        found = list(row["found_dois"]) + [
            ARXIV_DOI_PREFIX + a for a in row["found_arxiv_ids"]
        ]
        for doi in found:
            source.append({"gold_openalex_id": row["label_work"], "gold_doi": doi})
    assert len(years) == len(kept)
    write_jsonl(out / "gold" / "gold_source.jsonl", source)
    write_jsonl(out / "entry-years.jsonl", years)
    print(split, "kept", len(kept), "dropped", len(set(old_labels) - kept),
          "n2", len(negative_ids))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("dev", "test"):
        sys.exit("usage: MakeGold.py dev|test")
    main(sys.argv[1])
