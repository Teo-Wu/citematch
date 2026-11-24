"""Compare the falcon links with masked citematch on the entries falcon linked.

This is a by-hand tool for the silver test part. The entries are the joined
entries for which the layer ``unarxive2024_falcon`` of the 2024 export holds a
link (``MakeReleasedDecisions.py --layer unarxive2024_falcon``). Both falcon
and citematch (the masked decisions of the F5c chain) are judged with the rule
of ``ScoreReleased.py``: version-aware, with the identity buckets, version
groups and alias map of the silver evaluation. Each entry is *correct*,
*wrong* or *unlinked*.

The figures are given for all such entries and for these groups:

* ``year``: the year of the citing paper (``2023``, ``2024`` or ``earlier``);
* ``identifier``: the identifier axis of the strata file (``arxiv``, ``doi``,
  ``both``, ``url_only`` or ``none``), which says whether the reference text
  carries an identifier; ``text`` is the same split as ``with`` (any
  identifier) against ``none``;
* ``role``: the role of the entry in the silver sample (``M`` or ``pool``;
  an entry with both roles counts in both groups).

The tool holds its own logic and imports no other tool.

Output: ``--out`` (JSON); the text report goes to standard output.

Usage: FalconFocus.py --released FILE --decisions FILE... --labels FILE
       --classes FILE --buckets FILE --version-groups FILE --alias-map FILE
       --strata FILE --entry-years FILE --meta FILE --out FILE
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from citematch.core.contracts import DecisionStatus, EntryId
from citematch.evaluation.scoring import (
    Judge,
    build_judge,
    read_alias_map,
    read_scoring_buckets,
)
from citematch.storage.jsonl import read_decisions, read_labels, read_version_classes

CORRECT, WRONG, UNLINKED = "correct", "wrong", "unlinked"
FIRST_NEW_YEAR = 2023
LAST_NEW_YEAR = 2024


def read_jsonl(path: Path) -> list[dict]:
    """Read the non-empty lines of a plain or gzipped JSONL file."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def get_year_group(year: int) -> str:
    """Return ``2023``, ``2024`` or ``earlier`` for the citing paper year."""
    if FIRST_NEW_YEAR <= year <= LAST_NEW_YEAR:
        return str(year)
    return "earlier" if year < FIRST_NEW_YEAR else "later"


def get_state(judge: Judge, entry_id: str, decision: object) -> str:
    """Return correct, wrong or unlinked for one decision."""
    if (
        decision is None
        or decision.status is not DecisionStatus.OK  # type: ignore[attr-defined]
        or decision.work_id is None  # type: ignore[attr-defined]
    ):
        return UNLINKED
    _, version = judge.judge(EntryId(entry_id), decision.work_id)  # type: ignore[attr-defined]
    return CORRECT if version else WRONG


def summarise(ids: Sequence[str], falcon: dict[str, str], cm: dict[str, str]) -> dict:
    """Count both systems and the pairs on the given entries."""
    pairs = Counter((falcon[i] == CORRECT, cm[i] == CORRECT) for i in ids)
    return {
        "n": len(ids),
        "falcon": {s: sum(falcon[i] == s for i in ids) for s in (CORRECT, WRONG)},
        "citematch": {
            s: sum(cm[i] == s for i in ids) for s in (CORRECT, WRONG, UNLINKED)
        },
        "paired": {
            "both_correct": pairs[(True, True)],
            "only_falcon": pairs[(True, False)],
            "only_citematch": pairs[(False, True)],
            "neither": pairs[(False, False)],
        },
    }


def format_report(groups: dict[str, dict]) -> str:
    """Return the tab-separated text table of the groups."""
    head = "group\tn\tfalcon_correct\tfalcon_wrong\tcm_correct\tcm_wrong"
    head += "\tcm_unlinked\tboth\tonly_falcon\tonly_cm\tneither"
    lines = [head]
    for name, g in groups.items():
        f, c, p = g["falcon"], g["citematch"], g["paired"]
        lines.append(
            f"{name}\t{g['n']}\t{f[CORRECT]}\t{f[WRONG]}\t{c[CORRECT]}\t{c[WRONG]}"
            f"\t{c[UNLINKED]}\t{p['both_correct']}\t{p['only_falcon']}"
            f"\t{p['only_citematch']}\t{p['neither']}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(prog="FalconFocus")
    parser.add_argument("--released", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--buckets", type=Path, required=True)
    parser.add_argument("--version-groups", type=Path, required=True)
    parser.add_argument("--alias-map", type=Path, required=True)
    parser.add_argument("--strata", type=Path, required=True)
    parser.add_argument("--entry-years", type=Path, required=True)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Write the falcon-focus table."""
    args = build_parser().parse_args(argv)

    judge = build_judge(
        read_labels(args.labels),
        read_version_classes(args.classes),
        read_scoring_buckets(args.buckets, args.version_groups),
        read_alias_map(args.alias_map),
    )
    released = {str(d.entry_id): d for d in read_decisions(args.released)}
    cm_decisions = {
        str(d.entry_id): d for p in args.decisions for d in read_decisions(p)
    }
    entries = [
        i
        for i, d in released.items()
        if d.status is DecisionStatus.OK and d.work_id is not None
    ]
    falcon = {i: get_state(judge, i, released[i]) for i in entries}
    cm = {i: get_state(judge, i, cm_decisions.get(i)) for i in entries}
    years = {str(r["entry_id"]): int(r["year"]) for r in read_jsonl(args.entry_years)}
    ident = {
        str(r["entry_id"]): str(r["axes"]["identifier"])
        for r in read_jsonl(args.strata)
        if "identifier" in r["axes"]
    }
    roles = {str(r["entry_id"]): list(r["roles"]) for r in read_jsonl(args.meta)}
    members: dict[str, list[str]] = {"all": list(entries)}
    for i in entries:
        text = ident.get(i, "unknown")
        keys = [
            f"year={get_year_group(years[i])}",
            f"identifier={text}",
            f"text={'none' if text == 'none' else 'with'}",
        ] + [f"role={r}" for r in roles.get(i, ["unknown"])]
        for key in keys:
            members.setdefault(key, []).append(i)
    groups = {n: summarise(ids, falcon, cm) for n, ids in sorted(members.items())}
    args.out.write_text(json.dumps(groups, indent=2) + "\n", encoding="utf-8")
    print(format_report(groups))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
