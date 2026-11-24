"""Export the released links of lists of bibliography entries (HPC, read-only).

This script runs on the cluster that holds an unarXive release corpus (the
files ``<YYYY>/<YYMM>.jsonl`` of one release, for example the 2024 release).
It reads request lists written by ``tools/evaluation/ReleaseRequest.py`` and
writes, for every requested entry, the ``ids`` that the release stores for it
and a join status. The release is named by ``--release`` and the name is
written into every output line. It only reads the corpus and uses the
standard library only, so it can run as it is.

Each ``--request`` is ``NAME=FILE``; the corpus is read once for all lists and
the export of a list is ``<out-dir>/NAME.jsonl``.

Each request line has ``paper_id``, ``bib_key``, ``text_sha256`` and
``text_ws_sha256``. The first hash is the SHA-256 of the raw reference string
exactly as stored (UTF-8, no normalisation); the second is the same hash of
the string with every run of whitespace replaced by one space and the ends
stripped (see ``get_text_hashes``). The status is one of:

- ``found``: the paper and the key are in the release and the raw strings
  are equal;
- ``text_differs_whitespace_only``: the raw strings differ only in whitespace;
- ``text_differs``: the key is in the release but the raw string differs;
- ``key_missing``: the paper is in the release, the key is not;
- ``paper_missing``: the paper is in no corpus file.

Every output line has ``release``, ``paper_id``, ``bib_key``, ``status``,
``released_text_sha256`` (empty if the key is missing) and ``ids`` with the
released ``open_alex_id``, ``doi`` and ``arxiv_id``. The corpus file of a paper
is derived from the month in its arXiv id; a paper that is not there is looked
for in every corpus file, unless ``--no-fallback-scan`` is given.

After the export the script prints the status counts per list and the
field names that the found entries carry (including the names inside ``ids``),
so that the schema of the release is visible.

Usage: ExportReleasedLinks.py --release LABEL --request NAME=FILE...
       --corpus-root DIR --out-dir DIR [--workers N] [--no-fallback-scan]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import re
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path

STATUS_FOUND = "found"
STATUS_WHITESPACE = "text_differs_whitespace_only"
STATUS_DIFFERS = "text_differs"
STATUS_KEY_MISSING = "key_missing"
STATUS_PAPER_MISSING = "paper_missing"
ID_FIELDS = ("open_alex_id", "doi", "arxiv_id")
OLD_SCHEME_FIRST_YEAR = 91

# paper_id -> bib_key -> (raw string, released ids, field names of the entry)
Found = dict[str, dict[str, tuple[str, dict[str, str], tuple[str, ...]]]]


def get_text_hashes(raw: str) -> tuple[str, str]:
    """Return the exact and the whitespace-collapsed SHA-256 of a raw string.

    The exact hash is over the UTF-8 bytes of the string as stored. The second
    is over the string after ``" ".join(raw.split())``. This function is
    repeated in ``tools/evaluation/ReleaseRequest.py`` because this script
    must run on its own; a test checks that both give the same hashes.
    """
    exact = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    collapsed = " ".join(raw.split())
    return exact, hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def get_month_path(root: Path, paper_id: str) -> Path | None:
    """Return the corpus file of the month in an arXiv id, if it exists."""
    new = re.fullmatch(r"(\d{2})(\d{2})\.\d{4,5}(v\d+)?", paper_id)
    old = re.fullmatch(r"[a-z\-]+(\.[A-Za-z]+)?/(\d{2})(\d{2})\d{3}(v\d+)?", paper_id)
    if new:
        two, month = new.group(1), new.group(2)
    elif old:
        two, month = old.group(2), old.group(3)
    else:
        return None
    year = (1900 if int(two) >= OLD_SCHEME_FIRST_YEAR else 2000) + int(two)
    for suffix in (".jsonl", ".jsonl.gz"):
        path = root / f"{year:04d}" / f"{two}{month}{suffix}"
        if path.is_file():
            return path
    return None


def read_lines(path: Path) -> Iterator[str]:
    """Stream the lines of a plain or gzipped text file."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        yield from handle


def get_entries(paper: dict[str, object]) -> list[tuple[str, dict[str, object]]]:
    """Return the bibliography entries of a paper as (key, entry) pairs."""
    raw = paper.get("bib_entries")
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, list):
        items = [(str(i), e) for i, e in enumerate(raw)]
    else:
        return []
    return [(str(k), e) for k, e in items if isinstance(e, dict)]


def get_ids(entry: dict[str, object]) -> dict[str, str]:
    """Return the released ids of an entry as strings, empty if absent."""
    ids = entry.get("ids")
    source = ids if isinstance(ids, dict) else {}
    return {name: str(source.get(name) or "") for name in ID_FIELDS}


def get_field_names(entry: dict[str, object]) -> tuple[str, ...]:
    """Return the field names of an entry, ``ids.<name>`` for those inside ids."""
    names = [str(k) for k in entry]
    ids = entry.get("ids")
    if isinstance(ids, dict):
        names += [f"ids.{k}" for k in ids]
    return tuple(names)


def scan_file(job: tuple[Path, frozenset[str]]) -> Found:
    """Read one corpus file and return the wanted papers.

    Only lines that contain a wanted id as text are parsed. An old-style id
    may be written with an escaped slash, so both spellings are looked for.
    """
    path, wanted = job
    needles = sorted(wanted | {p.replace("/", "\\/") for p in wanted})
    found: Found = {}
    for line in read_lines(path):
        if not any(needle in line for needle in needles):
            continue
        try:
            paper = json.loads(line)
        except json.JSONDecodeError:
            continue
        paper_id = paper.get("paper_id") if isinstance(paper, dict) else None
        if not isinstance(paper_id, str) or paper_id not in wanted:
            continue
        if paper_id in found:
            continue
        found[paper_id] = {
            key: (
                str(entry.get("bib_entry_raw") or ""),
                get_ids(entry),
                get_field_names(entry),
            )
            for key, entry in get_entries(paper)
        }
    return found


def scan_files(jobs: Sequence[tuple[Path, frozenset[str]]], workers: int) -> Found:
    """Scan the files in parallel; the first record of a paper wins."""
    found: Found = {}
    if not jobs:
        return found
    with multiprocessing.get_context("fork").Pool(workers) as pool:
        for done, part in enumerate(pool.imap(scan_file, jobs), 1):
            for paper_id, entries in part.items():
                found.setdefault(paper_id, entries)
            if done % 100 == 0:
                print(f"scanned {done}/{len(jobs)} files", file=sys.stderr)
    return found


def read_request(path: Path) -> list[dict[str, str]]:
    """Read the request lines."""
    return [json.loads(line) for line in read_lines(path) if line.strip()]


def get_row(release: str, request: dict[str, str], found: Found) -> dict[str, object]:
    """Return the output line of one requested entry."""
    paper_id, bib_key = request["paper_id"], request["bib_key"]
    base: dict[str, object] = {
        "release": release,
        "paper_id": paper_id,
        "bib_key": bib_key,
    }
    empty = {name: "" for name in ID_FIELDS}
    entries = found.get(paper_id)
    if entries is None:
        return {
            **base,
            "status": STATUS_PAPER_MISSING,
            "released_text_sha256": "",
            "ids": empty,
        }
    if bib_key not in entries:
        return {
            **base,
            "status": STATUS_KEY_MISSING,
            "released_text_sha256": "",
            "ids": empty,
        }
    raw, ids, _ = entries[bib_key]
    exact, collapsed = get_text_hashes(raw)
    if exact == request["text_sha256"]:
        status = STATUS_FOUND
    elif collapsed == request["text_ws_sha256"]:
        status = STATUS_WHITESPACE
    else:
        status = STATUS_DIFFERS
    return {**base, "status": status, "released_text_sha256": exact, "ids": ids}


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(prog="ExportReleasedLinks")
    parser.add_argument("--release", required=True)
    parser.add_argument("--request", nargs="+", required=True, metavar="NAME=FILE")
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--no-fallback-scan", action="store_true")
    return parser


def main(argv: Sequence[str]) -> int:
    """Read the corpus, write one export per list and print the counts."""
    args = build_parser().parse_args(argv)
    if not args.corpus_root.is_dir():
        raise SystemExit(f"{args.corpus_root} is not a directory")
    requests: dict[str, list[dict[str, str]]] = {}
    for item in args.request:
        name, _, file = item.partition("=")
        if not name or not file or name in requests:
            raise SystemExit(f"bad or repeated --request {item!r}; use NAME=FILE")
        requests[name] = read_request(Path(file))
    wanted_ids = {r["paper_id"] for rows in requests.values() for r in rows}
    found = scan_corpus(args.corpus_root, wanted_ids, args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields: Counter[str] = Counter()
    for name, rows in requests.items():
        counts: Counter[str] = Counter()
        with (args.out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            for request in rows:
                row = get_row(args.release, request, found)
                counts[str(row["status"])] += 1
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                entry = found.get(request["paper_id"], {}).get(request["bib_key"])
                if entry is not None:
                    fields.update(entry[2])
        print(f"{name}: {len(rows)} requested")
        for status, count in sorted(counts.items()):
            print(f"  {status}\t{count}")
    print(f"release {args.release}; entry fields of the found entries:")
    for field, count in sorted(fields.items()):
        print(f"  {field}\t{count}")
    return 0


def scan_corpus(root: Path, wanted_ids: set[str], args: argparse.Namespace) -> Found:
    """Read the month files of the wanted papers, then the rest if needed."""
    by_file: dict[Path, set[str]] = {}
    for paper_id in sorted(wanted_ids):
        path = get_month_path(root, paper_id)
        if path is not None:
            by_file.setdefault(path, set()).add(paper_id)
    jobs = [(p, frozenset(ids)) for p, ids in sorted(by_file.items())]
    found = scan_files(jobs, args.workers)
    missing = wanted_ids - found.keys()
    if missing and not args.no_fallback_scan:
        print(
            f"{len(missing)} papers not in their month file; scanning all",
            file=sys.stderr,
        )
        scanned = set(by_file)
        everything = sorted(p for p in root.glob("*/*.jsonl*") if p not in scanned)
        found.update(
            scan_files([(p, frozenset(missing)) for p in everything], args.workers)
        )
    return found


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
