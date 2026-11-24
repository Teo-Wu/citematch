"""Rebuild the benchmark input of a set with the unmasked reference text.

The benchmark inputs ``data/<set>/in/<year>/<set>.jsonl`` hold the gold
entries with masked reference text (DOIs and arXiv ids removed). The real use
of citematch sees the full text. This tool writes the same tree with the
``bib_entry_raw`` of every gold entry replaced by the unmasked text of the
gold source file, joined by ``paper_id`` and ``bib_key``.

The tool stops if a gold entry is not in the input, if an input entry is not
in the gold file, or if anything but ``bib_entry_raw`` of an entry would
differ. Papers keep their order and every file keeps its relative path.

Usage: UnmaskEntries.py --in-dir DIR --gold FILE --out-dir DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

RAW_FIELD = "bib_entry_raw"


def read_gold_texts(path: Path) -> dict[tuple[str, str], str]:
    """Return the unmasked text of every gold entry, by (paper id, bib key).

    Raises
    ------
    SystemExit:
        If an entry occurs twice or has no text.
    """
    texts: dict[tuple[str, str], str] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["paper_id"], row["bib_key"])
            if key in texts:
                raise SystemExit(f"gold entry {key} occurs twice in {path}")
            if not row.get(RAW_FIELD):
                raise SystemExit(f"gold entry {key} has no {RAW_FIELD}")
            texts[key] = row[RAW_FIELD]
    return texts


def unmask_paper(
    paper: dict[str, object],
    texts: dict[tuple[str, str], str],
    used: set[tuple[str, str]],
) -> dict[str, object]:
    """Return the paper with the unmasked text in every gold entry.

    Raises
    ------
    SystemExit:
        If an entry is not a gold entry, or the replaced entry would differ in
        any other field.
    """
    paper_id = str(paper["paper_id"])
    entries = paper["bib_entries"]
    assert isinstance(entries, dict)
    new_entries: dict[str, dict[str, object]] = {}
    for bib_key, entry in entries.items():
        key = (paper_id, bib_key)
        if key not in texts:
            raise SystemExit(f"input entry {key} is not in the gold file")
        used.add(key)
        new_entries[bib_key] = {**entry, RAW_FIELD: texts[key]}
        old_rest = {k: v for k, v in entry.items() if k != RAW_FIELD}
        new_rest = {k: v for k, v in new_entries[bib_key].items() if k != RAW_FIELD}
        if old_rest != new_rest:
            raise SystemExit(f"entry {key}: a field other than {RAW_FIELD} differs")
    return {**paper, "bib_entries": new_entries}


def unmask_tree(in_dir: Path, gold: Path, out_dir: Path) -> tuple[int, int]:
    """Write the unmasked tree and return (entries, entries that changed).

    Raises
    ------
    SystemExit:
        If a gold entry is not found in the input, or an input entry is not a
        gold entry.
    """
    texts = read_gold_texts(gold)
    used: set[tuple[str, str]] = set()
    changed = 0
    for source in sorted(in_dir.glob("*/*.jsonl")):
        target = out_dir / source.relative_to(in_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        with (
            source.open(encoding="utf-8") as handle,
            target.open("w", encoding="utf-8") as out,
        ):
            for line in handle:
                if not line.strip():
                    continue
                paper = json.loads(line)
                new = unmask_paper(paper, texts, used)
                for bib_key, entry in paper["bib_entries"].items():
                    new_raw = new["bib_entries"][bib_key][RAW_FIELD]
                    changed += entry[RAW_FIELD] != new_raw
                out.write(json.dumps(new, ensure_ascii=False) + "\n")
    missing = sorted(set(texts) - used)
    if missing:
        raise SystemExit(f"{len(missing)} gold entries not in the input: {missing[:3]}")
    return len(used), changed


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(prog="UnmaskEntries")
    parser.add_argument("--in-dir", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Write the unmasked tree and print the entry counts."""
    args = build_parser().parse_args(argv)
    if args.out_dir.resolve() == args.in_dir.resolve():
        raise SystemExit("--out-dir must differ from --in-dir")
    entries, changed = unmask_tree(args.in_dir, args.gold, args.out_dir)
    print(f"{entries} entries, {changed} with changed text")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
