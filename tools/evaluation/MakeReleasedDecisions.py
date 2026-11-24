"""Turn the released links of the requested entries into decisions.

Input: the request list of ``ReleaseRequest.py`` and the export of
``tools/dataset/ExportReleasedLinks.py``. Every requested entry must have
exactly one export line; otherwise the export is incomplete and the script
stops.

The join statuses ``found`` and ``text_differs_whitespace_only`` count as
joined: the released ``ids`` are taken for the entry. The other statuses
(``text_differs``, ``key_missing``, ``paper_missing``) are join losses; such an
entry gets no decision and is left out of the comparison. A joined entry whose
release has an ``open_alex_id`` becomes status ``ok`` with that work; a joined
entry without one becomes ``no_match``, also if the release holds a DOI or an
arXiv id (the 2022 matching did not link it). Those are counted in the report.

The released data was made with an older OpenAlex release, so some work ids are
missing from the current one. With ``--index-dir`` every released work id is
looked up in the current index; if it is missing, the work is looked up by
the released DOI, then by the released arXiv id (the smallest numeric id wins
when several works carry the identifier); if nothing is found the released id
is kept. ``--mapping-out`` records how every linked entry was mapped.

Layers: an export with a ``links`` object (2024 release) holds one list of raw
rows per layer: ``identifiers``, ``unarxive2022`` and ``unarxive2024_falcon``.
``--layer`` picks the layer whose link is judged; ``combined`` (the default)
uses the flat ``ids``, which the export fills with the precedence falcon, then
2022, then identifiers. Where a layer holds several rows for one entry, the
first row with an ``open_alex_id`` is taken; if no row has one, the first row
is used, so its DOI or arXiv id is still counted. An empty layer gives an
entry without ids. An export without ``links`` has only ``ids`` and accepts
only ``combined``.

Output: ``--out`` (decisions of the joined entries), ``--join-out`` (JSONL:
``entry_id``, ``status``, ``joined``) and ``--report-out`` (counts as JSON).

Usage: MakeReleasedDecisions.py --request FILE --export FILE --out FILE
       --join-out FILE --report-out FILE
       [--layer LAYER] [--index-dir DIR --corpus-hash-file FILE --mapping-out FILE]
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import (
    Decision,
    DecisionStatus,
    KeyScheme,
    OpenAlexId,
    WorkKey,
    make_entry_id,
)
from citematch.storage.index_store import (
    TantivyIndex,
    find_all_by_identifier,
    find_by_work_id,
    load_index,
)
from citematch.storage.jsonl import write_decisions
from citematch.storage.openalex import read_corpus_hash

OPENALEX_PREFIX = "https://openalex.org/"
JOINED_STATUSES = ("found", "text_differs_whitespace_only")
ALL_STATUSES = (*JOINED_STATUSES, "text_differs", "key_missing", "paper_missing")
LAYERS = ("identifiers", "unarxive2022", "unarxive2024_falcon", "combined")
ID_FIELDS = ("open_alex_id", "doi", "arxiv_id")


def get_layer_ids(row: dict, layer: str) -> dict[str, str]:
    """Return the ids of one export line for the chosen layer.

    ``combined`` returns the flat ``ids``. For a named layer the first row
    with an ``open_alex_id`` is used, else the first row, else no ids.

    Raises
    ------
    SystemExit:
        If a named layer is asked of an export without ``links``.
    """
    if layer == "combined":
        return {k: str(v or "") for k, v in dict(row["ids"]).items()}
    if "links" not in row:
        raise SystemExit(f"layer {layer!r} needs an export with a links object")
    rows = list(row["links"].get(layer) or [])
    chosen = next((r for r in rows if r.get("open_alex_id")), rows[0] if rows else {})
    return {k: str(chosen.get(k) or "") for k in ID_FIELDS}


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


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read the non-empty lines of a plain or gzipped JSONL file."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_export(path: Path, request: Sequence[dict[str, object]]) -> dict[str, dict]:
    """Return the export lines by entry id, one for every requested entry.

    Raises
    ------
    SystemExit:
        If a requested entry has no export line, has two, or if the export
        holds a line that was not requested.
    """
    rows: dict[str, dict] = {}
    for row in read_jsonl(path):
        entry_id = f"{row['paper_id']}#{row['bib_key']}"
        if entry_id in rows:
            raise SystemExit(f"export has two lines for {entry_id}")
        rows[entry_id] = row
    wanted = {f"{r['paper_id']}#{r['bib_key']}" for r in request}
    if wanted != rows.keys():
        raise SystemExit(
            f"export is incomplete: {len(wanted - rows.keys())} requested entries "
            f"missing, {len(rows.keys() - wanted)} lines not requested"
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(prog="MakeReleasedDecisions")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--join-out", type=Path, required=True)
    parser.add_argument("--report-out", type=Path, required=True)
    parser.add_argument("--layer", choices=LAYERS, default="combined")
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--corpus-hash-file", type=Path)
    parser.add_argument("--mapping-out", type=Path)
    return parser


def main(argv: Sequence[str]) -> int:
    """Write the decisions, the join table and the report."""
    args = build_parser().parse_args(argv)

    request = read_jsonl(args.request)
    export = read_export(args.export, request)
    index = None
    if args.index_dir is not None:
        index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    decisions: list[Decision] = []
    mapping: list[str] = []
    join_lines: list[str] = []
    status_counts: Counter[str] = Counter()
    linked_how: Counter[str] = Counter()
    n_other_ids_only = 0
    for item in request:
        entry_id = make_entry_id(str(item["paper_id"]), str(item["bib_key"]))
        row = export[entry_id]
        status = str(row["status"])
        if status not in ALL_STATUSES:
            raise SystemExit(f"{entry_id}: unknown export status {status!r}")
        joined = status in JOINED_STATUSES
        status_counts[status] += 1
        join_lines.append(
            json.dumps({"entry_id": entry_id, "status": status, "joined": joined})
        )
        if not joined:
            continue
        ids = get_layer_ids(row, args.layer)
        open_alex_id = ids.get("open_alex_id", "")
        if not open_alex_id:
            n_other_ids_only += bool(ids.get("doi") or ids.get("arxiv_id"))
            decisions.append(Decision(entry_id, DecisionStatus.NO_MATCH))
            continue
        if not open_alex_id.startswith(OPENALEX_PREFIX):
            raise SystemExit(f"{entry_id}: unexpected open_alex_id {open_alex_id!r}")
        released_id = OpenAlexId(open_alex_id[len(OPENALEX_PREFIX) :])
        current_id, how = released_id, "no_index"
        if index is not None:
            current_id, how = map_to_current(index, released_id, ids)
            mapping.append(f"{entry_id}\t{released_id}\t{how}\t{current_id}")
        linked_how[how] += 1
        key = WorkKey(KeyScheme.OPENALEX, current_id)
        decisions.append(Decision(entry_id, DecisionStatus.OK, key))
    write_decisions(args.out, decisions)
    args.join_out.write_text("\n".join(join_lines) + "\n", encoding="utf-8")
    n_linked = sum(d.status is DecisionStatus.OK for d in decisions)
    releases = sorted({str(r.get("release", "")) for r in export.values()})
    report = {
        "release": releases,
        "layer": args.layer,
        "n_requested": len(request),
        "n_joined": len(decisions),
        "join_status": {s: status_counts[s] for s in ALL_STATUSES},
        "n_linked": n_linked,
        "n_not_linked": len(decisions) - n_linked,
        "n_not_linked_with_doi_or_arxiv_id": n_other_ids_only,
        "mapping": dict(sorted(linked_how.items())),
    }
    args.report_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.mapping_out is not None:
        header = "entry_id\treleased_id\tdecision\tcurrent_id\n"
        args.mapping_out.write_text(
            header + "\n".join(mapping) + "\n", encoding="utf-8"
        )
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
