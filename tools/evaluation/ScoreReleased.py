"""Score the released links and citematch on the same joined entries.

The joined entries are those of ``MakeReleasedDecisions.py`` (``--join``, the
lines with ``joined`` true). Both systems are scored with the same rule, the
version-aware judge of ``citematch.evaluation.scoring`` with the identity
buckets, version groups and alias map of the silver evaluation. The released
decisions are one file (``--released``); the citematch decisions are the
``--decisions`` files (the decisions of other entries are ignored).

Each entry is *correct* (version-aware), *wrong* (a work was named and it is
not correct) or *unlinked* (no decision, ``no_match`` or ``error``). Strict
correctness is reported besides. The paired table counts the entries on which
both are correct, only citematch, only the release, or neither.

The figures are given for all joined entries and for every group of the kinds
``identifier`` (the kind of the masked identifier of the strata file; rows
without that axis, such as the verification rows of the silver file, are
skipped and their entries fall into ``unknown``: arXiv id
or DOI), ``era`` (the era bin of the citing paper year, ``HEADLINE_ERA_BINS``)
and ``parse``. The kinds ``identifier`` and ``era`` need ``--strata`` and
``--entry-years`` and are left out without them (dev207 and test89 have
neither); ``parse`` is left out where the request has none. ``--label`` names
the set and the release in the result. The join coverage (``--join`` over the
request) is given in the same groups: how many entries were requested, how
many joined and the join status counts. Join losses are reported, never
dropped silently.

Output: one JSON file (``--out``); the text report goes to standard output.

Usage: ScoreReleased.py --request FILE --join FILE --released FILE
       --decisions FILE... --labels FILE --classes FILE --buckets FILE
       [--version-groups FILE --alias-map FILE] [--strata FILE]
       [--entry-years FILE] [--label TEXT] --out FILE
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from citematch.core.constants import HEADLINE_ERA_BINS
from citematch.core.contracts import Decision, DecisionStatus, EntryId
from citematch.evaluation.scoring import (
    Judge,
    build_judge,
    read_alias_map,
    read_scoring_buckets,
    wilson,
)
from citematch.storage.jsonl import read_decisions, read_labels, read_version_classes

KINDS = ("identifier", "era", "parse")
CORRECT, WRONG, UNLINKED = "correct", "wrong", "unlinked"


@dataclass(frozen=True)
class Outcome:
    """The result of one system on one entry."""

    state: str
    is_strict: bool


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read the non-empty lines of a plain or gzipped JSONL file."""
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def get_era_bin(year: int) -> str:
    """Return the name of the era bin that holds a year."""
    for name, first, last in HEADLINE_ERA_BINS:
        if first <= year and (last is None or year <= last):
            return name
    return "other"


def get_outcome(judge: Judge, entry_id: EntryId, decision: Decision | None) -> Outcome:
    """Return correct, wrong or unlinked for a decision, and strict correctness."""
    if (
        decision is None
        or decision.status is not DecisionStatus.OK
        or decision.work_id is None
    ):
        return Outcome(UNLINKED, False)
    strict, version = judge.judge(entry_id, decision.work_id)
    return Outcome(CORRECT if version else WRONG, strict)


def get_groups(
    entry_ids: Sequence[str],
    request: Mapping[str, Mapping[str, object]],
    identifier: Mapping[str, str],
    years: Mapping[str, int],
) -> dict[str, list[str]]:
    """Return the entry ids of every group ``kind=value``, and of ``all``."""
    groups: dict[str, list[str]] = {"all": list(entry_ids)}
    for entry_id in entry_ids:
        values: dict[str, str] = {}
        if identifier:
            values["identifier"] = identifier.get(entry_id, "unknown")
        if years:
            values["era"] = get_era_bin(years[entry_id])
        if request[entry_id].get("parse"):
            values["parse"] = str(request[entry_id]["parse"])
        for kind, value in values.items():
            groups.setdefault(f"{kind}={value}", []).append(entry_id)
    return groups


def interval(hits: int, n: int) -> dict[str, float] | None:
    """Return the Wilson interval of ``hits`` over ``n`` as a dict, or None."""
    result = wilson(hits, n)
    if result is None:
        return None
    return {"value": result.value, "low": result.low, "high": result.high}


def summarise_group(
    ids: Sequence[str],
    released: Mapping[str, Outcome],
    citematch: Mapping[str, Outcome],
) -> dict[str, object]:
    """Return the figures of both systems and the paired table of a group."""
    n = len(ids)
    figures: dict[str, object] = {"n": n}
    for name, outcomes in (("released", released), ("citematch", citematch)):
        counts = Counter(outcomes[i].state for i in ids)
        figures[name] = {
            "correct": counts[CORRECT],
            "wrong": counts[WRONG],
            "unlinked": counts[UNLINKED],
            "strict_correct": sum(outcomes[i].is_strict for i in ids),
            "accuracy": interval(counts[CORRECT], n),
        }
    paired = Counter(
        (released[i].state == CORRECT, citematch[i].state == CORRECT) for i in ids
    )
    figures["paired"] = {
        "both_correct": paired[(True, True)],
        "only_citematch": paired[(False, True)],
        "only_released": paired[(True, False)],
        "neither": paired[(False, False)],
    }
    return figures


def get_coverage(
    request: Sequence[Mapping[str, object]],
    join: Mapping[str, Mapping[str, object]],
    identifier: Mapping[str, str],
    years: Mapping[str, int],
) -> dict[str, dict[str, object]]:
    """Return per group how many entries were requested and joined, by status."""
    index = {f"{r['paper_id']}#{r['bib_key']}": r for r in request}
    groups = get_groups(list(index), index, identifier, years)
    coverage: dict[str, dict[str, object]] = {}
    for name, ids in groups.items():
        status = Counter(str(join[i]["status"]) for i in ids)
        joined = sum(bool(join[i]["joined"]) for i in ids)
        coverage[name] = {
            "requested": len(ids),
            "joined": joined,
            "joined_share": joined / len(ids) if ids else None,
            "status": dict(sorted(status.items())),
        }
    return coverage


def format_report(result: Mapping[str, object]) -> str:
    """Return the text report of the result."""
    lines = ["group\trequested\tjoined\tsystem\tcorrect\twrong\tunlinked\tacc"]
    coverage = result["coverage"]
    assert isinstance(coverage, dict)
    scores = result["scores"]
    assert isinstance(scores, dict)
    for name, cover in coverage.items():
        score = scores.get(name)
        for system in ("released", "citematch"):
            if score is None:
                lines.append(f"{name}\t{cover['requested']}\t{cover['joined']}\t-")
                break
            fig = score[system]
            acc = fig["accuracy"]
            share = f"{acc['value']:.4f}" if acc else "-"
            lines.append(
                f"{name}\t{cover['requested']}\t{cover['joined']}\t{system}\t"
                f"{fig['correct']}\t{fig['wrong']}\t{fig['unlinked']}\t{share}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(prog="ScoreReleased")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--join", type=Path, required=True)
    parser.add_argument("--released", type=Path, required=True)
    parser.add_argument("--decisions", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--buckets", type=Path, required=True)
    parser.add_argument("--version-groups", type=Path)
    parser.add_argument("--alias-map", type=Path)
    parser.add_argument("--strata", type=Path)
    parser.add_argument("--entry-years", type=Path)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Score both systems on the joined entries and write the result."""
    args = build_parser().parse_args(argv)

    request = read_jsonl(args.request)
    request_by_id = {f"{r['paper_id']}#{r['bib_key']}": r for r in request}
    join = {str(r["entry_id"]): r for r in read_jsonl(args.join)}
    years = {
        str(r["entry_id"]): int(str(r["year"]))
        for r in (read_jsonl(args.entry_years) if args.entry_years else [])
    }
    identifier = {
        str(r["entry_id"]): str(r["axes"]["identifier"])  # type: ignore[index]
        for r in (read_jsonl(args.strata) if args.strata else [])
        if "identifier" in r["axes"]  # type: ignore[operator]
    }
    joined = [i for i in request_by_id if join[i]["joined"]]
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    aliases = read_alias_map(args.alias_map) if args.alias_map else None
    judge = build_judge(
        read_labels(args.labels), read_version_classes(args.classes), scoring, aliases
    )
    released_by_id = {str(d.entry_id): d for d in read_decisions(args.released)}
    cm_by_id = {
        str(d.entry_id): d for path in args.decisions for d in read_decisions(path)
    }
    released = {
        i: get_outcome(judge, EntryId(i), released_by_id.get(i)) for i in joined
    }
    citematch = {i: get_outcome(judge, EntryId(i), cm_by_id.get(i)) for i in joined}
    groups = get_groups(joined, request_by_id, identifier, years)
    result: dict[str, object] = {
        "label": args.label,
        "scores": {
            n: summarise_group(ids, released, citematch) for n, ids in groups.items()
        },
        "coverage": get_coverage(request, join, identifier, years),
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(format_report(result))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
