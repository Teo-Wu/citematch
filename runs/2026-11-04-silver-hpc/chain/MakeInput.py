"""Build the inputs of the production-chain run on one silver split.

H2 copy of ``runs/2026-11-03-silver-poc/chain/MakeInput.py``; the only change
is the split argument (``dev`` or ``test``), which replaces the fixed test
split in every path, chunk name and filter below. Reads the silver set of
this record and writes, under ``--out``:

- ``in/<year>/<split>.jsonl``: the masked silver papers of the split
  (positives only);
- ``in/<year>/n2.jsonl``: the papers with the N2 natural negatives (entries
  without gold label), a separate chunk so that ``Evaluate.py`` can score the
  positives alone. They are the unverified cue negatives of the split
  (``negatives/in/<year>/<split>.jsonl``, unmasked) and, if present, the
  judge-verified negatives (``negatives/in/<year>/verified.jsonl``). The
  verified ones come from the hand stratum, which holds no development
  papers, so all of them are used. A paper that is in both files is written
  once, with the entries of both;
- ``gold/labels.jsonl``: the silver labels of the split;
- ``gold/version_classes.jsonl``: the classes of ``silver/version_classes.jsonl``
  (written by ``BuildSilverSet.py --index``: the gold work and its other
  index records) for the gold works of the split;
- ``gold/gold_source.jsonl``: per gold work every DOI and arXiv id found in the
  original strings (``silver_meta.jsonl``), in the format of
  ``BuildIdentityBuckets.py --gold-source``, so that all versions that carry
  such an identifier share the bucket of the gold work;
- ``strata.jsonl``: the strata rows of exactly these entries.

Usage: python MakeInput.py SILVER_DIR OUT_DIR SPLIT
"""

import json
import sys
from pathlib import Path

ARXIV_DOI_PREFIX = "10.48550/arxiv."


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(silver: Path, out: Path, split: str) -> None:
    labels = read_jsonl(silver / split / "gold" / "labels.jsonl")
    test_ids = {row["entry_id"] for row in labels}
    for year_dir in sorted((silver / split / "in").iterdir()):
        write_jsonl(
            out / "in" / year_dir.name / f"{split}.jsonl",
            read_jsonl(year_dir / f"{split}.jsonl"),
        )
    negative_ids = {
        row["entry_id"]
        for row in read_jsonl(silver / "negatives" / "cues.jsonl")
        if row["split"] == split
    }
    # One paper line per paper and year: the cue negatives of the split
    # and the judge-verified negatives may share a paper.
    n2_papers: dict[tuple[str, str], dict] = {}
    for year_dir in sorted((silver / "negatives" / "in").iterdir()):
        # The judge-verified negatives come from test papers only (the hand
        # stratum leaves out the development papers), so the dev input has none.
        names = [f"{split}.jsonl"] + (["verified.jsonl"] if split == "test" else [])
        for name in names:
            chunk = year_dir / name
            if not chunk.is_file():
                continue
            for paper in read_jsonl(chunk):
                if name == "verified.jsonl":
                    negative_ids.update(
                        f"{paper['paper_id']}#{key}" for key in paper["bib_entries"]
                    )
                held = n2_papers.setdefault((year_dir.name, paper["paper_id"]), paper)
                if held is not paper:
                    held["bib_entries"].update(paper["bib_entries"])
    for year in sorted({y for y, _ in n2_papers}):
        write_jsonl(
            out / "in" / year / "n2.jsonl",
            [p for (y, _), p in sorted(n2_papers.items()) if y == year],
        )
    kept = [
        row
        for row in read_jsonl(silver / "strata.jsonl")
        if row["entry_id"] in test_ids
        or (row["class"] == "N2" and row["entry_id"] in negative_ids)
    ]
    assert len(kept) == len(test_ids) + len(negative_ids)
    write_jsonl(out / "strata.jsonl", kept)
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
    for row in read_jsonl(silver / "silver_meta.jsonl"):
        if row["entry_id"] not in test_ids:
            continue
        found = list(row["found_dois"]) + [
            ARXIV_DOI_PREFIX + a for a in row["found_arxiv_ids"]
        ]
        for doi in found:
            source.append({"gold_openalex_id": row["label_work"], "gold_doi": doi})
    write_jsonl(out / "gold" / "gold_source.jsonl", source)


if __name__ == "__main__":
    if sys.argv[3] not in ("dev", "test"):
        sys.exit("SPLIT must be dev or test")
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
