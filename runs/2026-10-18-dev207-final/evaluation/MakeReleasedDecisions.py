"""Turn the released unarXive ids of the dev207 references into decisions.

The released dataset links a bibliography entry to an OpenAlex work by the
field ``ids.open_alex_id``. This script writes one decision per entry of
dev207, in the format that ``tools/evaluation/Evaluate.py`` and
``tools/evaluation/PairedStats.py`` read, so the released links are scored with the same rule as the results of
citematch. An entry with an ``open_alex_id`` becomes status ``ok`` with that
OpenAlex work; an entry without one becomes status ``no_match``.

The released dataset was made with an older OpenAlex release, so some of its
work ids are missing from the current one (merged or removed records). With
``--index-dir`` every released work id is looked up in the current index. If
it is missing, the work is looked up by the released DOI, then by the
released arXiv id; if several works carry the identifier, the one with the
smallest numeric id is taken (works with the same DOI or arXiv id share an
identity bucket anyway). If nothing is found, the released id is kept as it
is. ``--mapping-out`` records the decision for every linked entry.

Entries that carry only a DOI or an arXiv id cannot be scored, because the
identity buckets know only OpenAlex ids. Such an entry stops the script, so
that it can be handled by hand; the released data of dev207 has none.

Usage: MakeReleasedResults.py ENTRIES... --released FILE --out FILE
       [--index-dir DIR --corpus-hash-file FILE --mapping-out FILE]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import (
    Decision,
    DecisionStatus,
    KeyScheme,
    OpenAlexId,
    WorkKey,
)
from citematch.storage.index_store import (
    TantivyIndex,
    find_all_by_identifier,
    find_by_work_id,
    load_index,
)
from citematch.storage.jsonl import read_bib_entries, write_decisions
from citematch.storage.openalex import read_corpus_hash

OPENALEX_PREFIX = "https://openalex.org/"


def map_to_current(
    index: TantivyIndex, work_id: OpenAlexId, ids: dict[str, str]
) -> tuple[OpenAlexId, str]:
    """Return the current work for a released work id and how it was found.

    The second value is ``kept`` (the id is in the index), ``via_doi``,
    ``via_arxiv`` or ``unmapped`` (the released id is returned unchanged).
    """
    if find_by_work_id(index, work_id) is not None:
        return work_id, "kept"
    for field, how in (("doi", "via_doi"), ("arxiv_id", "via_arxiv")):
        if ids.get(field):
            found = find_all_by_identifier(index, ids[field])
            if found:
                return found[0].work_id, how
    return work_id, "unmapped"


def main(argv: Sequence[str]) -> int:
    """Write the results; print how many entries were linked and how many not."""
    parser = argparse.ArgumentParser(prog="MakeReleasedResults")
    parser.add_argument("entries", type=Path, nargs="+")
    parser.add_argument("--released", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--corpus-hash-file", type=Path)
    parser.add_argument("--mapping-out", type=Path)
    args = parser.parse_args(argv)

    released: dict[str, dict[str, str]] = {}
    for line in args.released.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        released[f"{row['paper_id']}#{row['bib_key']}"] = row["ids"]
    entries = [e for path in args.entries for e in read_bib_entries(path)]
    index = None
    if args.index_dir is not None:
        index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    mapping: list[str] = []
    results: list[Decision] = []
    for entry in entries:
        ids = released.pop(str(entry.entry_id))
        open_alex_id = ids.get("open_alex_id", "")
        if open_alex_id:
            if not open_alex_id.startswith(OPENALEX_PREFIX):
                raise SystemExit(f"unexpected open_alex_id {open_alex_id!r}")
            released_id = OpenAlexId(open_alex_id[len(OPENALEX_PREFIX) :])
            current_id = released_id
            if index is not None:
                current_id, how = map_to_current(index, released_id, ids)
                mapping.append(f"{entry.entry_id}\t{released_id}\t{how}\t{current_id}")
            key = WorkKey(KeyScheme.OPENALEX, current_id)
            results.append(
                Decision(entry.entry_id, DecisionStatus.OK, key)
            )
        elif ids.get("doi") or ids.get("arxiv_id"):
            raise SystemExit(f"{entry.entry_id}: only a DOI or arXiv id is released")
        else:
            results.append(
                Decision(entry.entry_id, DecisionStatus.NO_MATCH)
            )
    if released:
        raise SystemExit(f"released rows without an entry: {sorted(released)}")
    write_decisions(args.out, results)
    if args.mapping_out is not None:
        header = "entry_id\treleased_id\tdecision\tcurrent_id\n"
        rows = "\n".join(mapping)
        args.mapping_out.write_text(f"{header}{rows}\n", encoding="utf-8")
    linked = sum(r.status is DecisionStatus.OK for r in results)
    print(f"{len(results)} entries, {linked} linked, {len(results) - linked} not")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
