"""Sort the entries that only Gemma links correctly by Llama's extraction.

The script scores the kept positives of Gemma and Llama with the rule of
``tools/evaluation/PairedStats.py`` (shared buckets of ``evaluation/``) and,
for every entry that Gemma gets right and Llama does not, compares the two
extractions (the cached answers as the chain read them). Each such entry
gets the first kind that applies:

- ``extraction error``: Llama has no answer (``llama/allowed-errors.txt``);
- ``title dropped by the title check``: Llama's title was dropped;
- ``no title from Llama``: Llama has no title, Gemma has one;
- ``note instead of title``: the title is a remark of the model such as
  "the title is not specified" (it holds the word "title");
- ``venue as title``: Llama's title is venue-like (``is_venue_like`` of the
  extraction, against Llama's or Gemma's venue);
- ``author list as title``: most title words are author surnames;
- ``other text of the reference``: the title is another part of the raw
  string (numbers, a collaboration, a venue that ``is_venue_like`` misses);
- ``title not in the reference``: a title that the raw string does not hold
  (recalled by the model), where Gemma has no title;
- ``other title``: both have a title and they differ after normalisation;
- ``same title``: equal titles, so the difference is in another field;
- ``no title from either``: neither has a title.

It prints the counts per kind, overall and per era bin, and the counts per
class. Usage, from the repository root (with the repository root's module on the
path): ``python runs/2026-11-08-silver-extractors-full/Diagnose.py``.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from citematch.evaluation.scoring import Judge, read_scoring_buckets, score
from citematch.linking.extract import is_venue_like
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_labels,
    read_version_classes,
)

N = Path("runs/2026-11-08-silver-extractors-full")
E = N / "evaluation"
F5B = Path("runs/2026-11-08-f5b-silver/chain-test")
F5C = Path("runs/2026-11-08-f5c-silver/chain-test/pipeline")
G = F5B / "gold"
BINS = (
    ("2000-2014", 2000, 2014),
    ("2015-2022", 2015, 2022),
    ("2023+", 2023, 9999),
)
# Share of title words that must be author surnames for "author list".
AUTHOR_SHARE = 0.5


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


def read_extractions(root: Path) -> dict[str, dict]:
    """Return the extraction rows of the test chunks by entry id."""
    rows = {}
    for path in sorted(root.glob("extract/*/test/extractions.jsonl")):
        for row in read_jsonl(path):
            rows[row["entry_id"]] = row
    return rows


def normalise(text: str | None) -> str:
    """Return lower-case alphanumeric words joined by single spaces."""
    clean = "".join(c.lower() if c.isalnum() else " " for c in text or "")
    return " ".join(clean.split())


def is_author_list(title: str, authors: list[str]) -> bool:
    """Return whether most words of a title are surnames of the authors."""
    words = normalise(title).split()
    surnames = {normalise(a).split()[-1] for a in authors if normalise(a)}
    if not words or not surnames:
        return False
    return sum(w in surnames for w in words) / len(words) >= AUTHOR_SHARE


def get_kind(gemma: dict, llama: dict, raw: str) -> str:
    """Return the failure kind of one entry (see the module docstring)."""
    title = llama.get("title")
    other = gemma.get("title")
    if llama["status"] == "error":
        return "extraction error"
    if (llama.get("title_check") or {}).get("outcome") == "dropped":
        return "title dropped by the title check"
    if not title:
        return "no title from Llama" if other else "no title from either"
    if "title" in normalise(title).split():
        return "note instead of title"
    if is_venue_like(title, llama.get("venue")) or is_venue_like(
        title, gemma.get("venue")
    ):
        return "venue as title"
    authors = (llama.get("authors") or []) + (gemma.get("authors") or [])
    if is_author_list(title, authors):
        return "author list as title"
    if not other:
        if f" {normalise(title)} " in f" {normalise(raw)} ":
            return "other text of the reference"
        return "title not in the reference"
    if normalise(title) != normalise(other):
        return "other title"
    return "same title"


def main() -> None:
    """Print the failure kinds of the entries that only Gemma gets right."""
    paths = sorted((N / "gemma" / "scored").glob("*/entries.jsonl"))
    entries = [e for path in paths for e in read_bib_entries(path)]
    scoring = read_scoring_buckets(E / "buckets.jsonl", E / "version-groups.jsonl")
    judge = Judge(
        read_labels(G / "labels.jsonl"),
        read_version_classes(G / "version_classes.jsonl"),
        scoring.buckets,
        None,
        scoring.version_groups,
    )
    correct = {}
    for name in ("gemma", "llama"):
        decisions = [
            r
            for path in sorted((N / name / "scored").glob("*/decisions.jsonl"))
            for r in read_decisions(path)
        ]
        correct[name] = {
            str(row.entry_id): row.is_version_correct
            for row in score(entries, decisions, judge)
        }
    only = [
        e for e, ok in correct["gemma"].items() if ok and not correct["llama"][e]
    ]
    gemma_rows = read_extractions(F5C)
    llama_rows = read_extractions(N / "llama" / "pipeline")
    raw = {str(e.entry_id): e.raw for e in entries}
    years = read_jsonl(F5B / "entry-years.jsonl")
    era = {r["entry_id"]: get_bin(r["year"]) for r in years}
    klass = {r["entry_id"]: r["class"] for r in read_jsonl(F5B / "strata.jsonl")}
    kinds: Counter[str] = Counter()
    by_bin: Counter[tuple[str, str]] = Counter()
    by_class: Counter[str] = Counter()
    for entry in only:
        kind = get_kind(gemma_rows[entry], llama_rows[entry], raw[entry])
        kinds[kind] += 1
        by_bin[(kind, era[entry])] += 1
        by_class[klass.get(entry, "?")] += 1
    names = [name for name, _, _ in BINS]
    print(f"only gemma correct: {len(only)}")
    print("kind\tall\t" + "\t".join(names))
    for kind, count in kinds.most_common():
        cells = "\t".join(str(by_bin[(kind, n)]) for n in names)
        print(f"{kind}\t{count}\t{cells}")
    print("class\tonly gemma correct")
    for name, count in by_class.most_common():
        print(f"{name}\t{count}")


if __name__ == "__main__":
    main()
