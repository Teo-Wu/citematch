"""Build the inputs of the production-chain run on the judged hand stratum.

Reads ``hand/merged`` of this record (the output of ``HandStratum.py merge``)
and writes, under ``--out``:

- ``in/<year>/hand.jsonl``: the papers with the judged positives (unmasked);
- ``in/<year>/n2.jsonl``: the papers with the judge-verified negatives (the
  entries without a gold label), a separate chunk so that ``Evaluate.py`` can
  score the positives alone;
- ``gold/labels.jsonl``: the labels of the positives;
- ``gold/version_classes.jsonl``: per gold work its other index records that
  carry its DOI or arXiv id (the function of ``BuildSilverSet.py``, computed
  from the index record of the gold work);
- ``gold/gold_source.jsonl``: per gold work the arXiv ids found in the raw
  strings, as DOIs of the form ``10.48550/arxiv.X``;
- ``strata.jsonl``: positives with the judged flag as class (old_style,
  book_chapter, thesis, report, web, negative_cue) and the verified negatives
  as class N2 with the axis ``verification: judged``;
- ``distribution.json``: the shares of the flags among the kept positives, the
  file that ``EvaluateStrata.py --distribution`` needs. The hand stratum is a
  quota sample, not a draw of the real mix, so only the per-class rows count.

Usage: uv run python MakeInput.py HAND_MERGED OUT_DIR INDEX_DIR CORPUS_HASH_FILE
"""

import json
import sys
from pathlib import Path

from citematch.core.contracts import CorpusHash, KeyScheme, OpenAlexId, VersionClass, WorkKey
from citematch.core.text import normalise_arxiv_id, normalise_doi
from citematch.storage import index_store
from citematch.storage.jsonl import write_version_classes

ARXIV_DOI_PREFIX = "10.48550/arxiv."
FLAGS = ("old_style", "book_chapter", "thesis", "report", "web", "negative_cue")
NEGATIVE_CLASS = "N2"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_classes(index, works: list[str], found: dict[str, set[str]]) -> list[VersionClass]:
    """One class per gold work, with the other index records of its identifiers."""
    classes = []
    for work_id in sorted(works):
        values = set(found.get(work_id, set()))
        work = index_store.find_by_work_id(index, OpenAlexId(work_id))
        assert work is not None, work_id
        for raw_id in (work.doi, work.arxiv_id):
            if raw_id:
                is_doi = raw_id.startswith("10.")
                values.add(normalise_doi(raw_id) if is_doi else normalise_arxiv_id(raw_id))
        for value in list(values):
            if value.startswith(ARXIV_DOI_PREFIX):
                values.add(normalise_arxiv_id(value[len(ARXIV_DOI_PREFIX):]))
        twins = {
            w.work_id
            for value in sorted(values)
            for w in index_store.find_all_by_identifier(index, value)
        } - {work_id}
        classes.append(
            VersionClass(
                WorkKey(KeyScheme.OPENALEX, work_id),
                tuple(WorkKey(KeyScheme.OPENALEX, w) for w in sorted(twins)),
            )
        )
    return classes


def main(hand: Path, out: Path, index_dir: Path, hash_file: Path) -> None:
    labels = read_jsonl(hand / "gold" / "labels.jsonl")
    gold = {row["entry_id"]: row["work_id"]["value"] for row in labels}
    strata = read_jsonl(hand / "strata.jsonl")
    negatives = {r["entry_id"] for r in strata if r["class"] == NEGATIVE_CLASS}
    assert not negatives & set(gold)
    found: dict[str, set[str]] = {}
    seen: set[str] = set()
    for chunk in sorted((hand / "in").glob("*/hand.jsonl")):
        year = chunk.parent.name
        positive_papers, negative_papers = [], []
        for paper in read_jsonl(chunk):
            for name, wanted, target in (
                ("pos", set(gold), positive_papers),
                ("neg", negatives, negative_papers),
            ):
                entries = {
                    k: v
                    for k, v in paper["bib_entries"].items()
                    if f"{paper['paper_id']}#{k}" in wanted
                }
                if entries:
                    target.append({**paper, "bib_entries": entries})
                    for k, v in entries.items():
                        eid = f"{paper['paper_id']}#{k}"
                        seen.add(eid)
                        if name == "pos":
                            found.setdefault(gold[eid], set()).update(
                                ARXIV_DOI_PREFIX + normalise_arxiv_id(a)
                                for a in v.get("contained_arXiv_ids", [])
                            )
        write_jsonl(out / "in" / year / "hand.jsonl", positive_papers)
        write_jsonl(out / "in" / year / "n2.jsonl", negative_papers)
    assert seen == set(gold) | negatives, "entries of strata and labels not all in in/"
    rows = []
    for row in strata:
        if row["class"] == NEGATIVE_CLASS:
            rows.append(
                {"entry_id": row["entry_id"], "class": NEGATIVE_CLASS,
                 "axes": {"verification": "judged"}}
            )
        else:
            flag = row["axes"]["flag"]
            assert flag in FLAGS, flag
            rows.append(
                {"entry_id": row["entry_id"], "class": flag,
                 "axes": {"flag": flag, "form": row["axes"]["form"]}}
            )
    write_jsonl(out / "strata.jsonl", rows)
    write_jsonl(out / "gold" / "labels.jsonl", labels)
    write_jsonl(
        out / "gold" / "gold_source.jsonl",
        [
            {"gold_openalex_id": w, "gold_doi": d}
            for w, ds in sorted(found.items())
            for d in sorted(ds)
        ],
    )
    index = index_store.load_index(
        index_dir, CorpusHash(hash_file.read_text(encoding="utf-8").strip())
    )
    write_version_classes(
        out / "gold" / "version_classes.jsonl", get_classes(index, sorted(set(gold.values())), found)
    )
    # The shares are those of the kept positives (negatives have no flag), so
    # the standardised overall is the pooled accuracy of this sample. The
    # sample is not a draw of the real mix, so low and high equal the share.
    counts = {f: sum(1 for r in rows if r["class"] == f) for f in FLAGS}
    total = sum(counts.values())
    report = {
        "flag": {
            "shares": {
                f: {"share": n / total, "low": n / total, "high": n / total}
                for f, n in counts.items()
            }
        }
    }
    (out / "distribution.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
