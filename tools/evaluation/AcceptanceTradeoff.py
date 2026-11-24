"""Count what acceptance rules on the links of the BM25 title step would do.

This is a by-hand tool, outside the pipeline. It reads the stored outputs of
one chain run (no model call, no index) and writes, for one data set, a table
per rule and threshold: how many correct links of the BM25 step the rule keeps
or loses, and how many wrong links it removes. The rules and the counting are
in ``citematch.evaluation.acceptance``; the scoring rule is that of
``citematch.evaluation.scoring``. The production chain is not changed.

A rejected link would fall through to the metadata step. With
``--fallback-pipeline`` the outcome of the metadata step alone (the ``biblio``
directory of that pipeline) is used for the same entry; without it the entry
counts as unlinked, which slightly underestimates what the rejection gives
back.

Groups. Without ``--entry-prefix`` only entries with a gold work are counted
(group ``present``). With ``--entry-prefix`` the entries whose id starts with
it are counted, and those without gold work form the group ``absent``, in
which every link is wrong.

Output: ``<out>/<name>.json`` and ``<out>/<name>.txt``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from citematch.core.contracts import EntryId
from citematch.evaluation.acceptance import (
    Bm25Link,
    Effect,
    build_rules,
    evaluate_rule,
    read_bm25_links,
    read_outcomes,
)
from citematch.evaluation.scoring import (
    build_judge,
    read_alias_map,
    read_scoring_buckets,
)
from citematch.storage.jsonl import read_labels, read_version_classes

Json = object
FALLBACK_STEP = "biblio"


def parse_grid(text: str) -> list[float]:
    """Parse ``START:STOP:STEP`` into the values START, START+STEP, ... STOP."""
    start, stop, step = (float(part) for part in text.split(":"))
    if step <= 0 or stop < start:
        raise argparse.ArgumentTypeError(f"bad grid {text!r}")
    count = round((stop - start) / step)
    return [round(start + i * step, 6) for i in range(count + 1)]


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="name of the data set")
    parser.add_argument("--pipeline", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--buckets", type=Path, required=True)
    parser.add_argument("--version-groups", type=Path, default=None)
    parser.add_argument("--alias-map", type=Path, default=None)
    parser.add_argument("--entry-prefix", default=None)
    parser.add_argument("--fallback-pipeline", type=Path, default=None)
    parser.add_argument("--score-grid", type=parse_grid, default=parse_grid("0:120:5"))
    parser.add_argument(
        "--similarity-grid", type=parse_grid, default=parse_grid("0:1:0.1")
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser


def split_groups(
    links: Sequence[Bm25Link], gold: Mapping[EntryId, object], with_absent: bool
) -> dict[str, list[Bm25Link]]:
    """Split the links into ``present`` and, if wanted, ``absent``."""
    groups = {"present": [x for x in links if x.entry_id in gold]}
    if with_absent:
        groups["absent"] = [x for x in links if x.entry_id not in gold]
    return groups


def render_text(name: str, groups: Mapping[str, Mapping[str, Json]]) -> str:
    """Render the tables of one data set as text."""
    lines = [f"data set {name}"]
    for group, body in groups.items():
        effects = body["rules"]
        assert isinstance(effects, list)
        lines += [
            "",
            f"group {group}: {body['n_links']} BM25 links, "
            f"{body['n_correct']} correct, {body['n_wrong']} wrong",
            f"{'rule':<22}{'param':>7}{'c.kept':>8}{'c.lost':>8}"
            f"{'w.kept':>8}{'w.removed':>10}",
        ]
        for e in effects:
            param = "-" if e["parameter"] is None else f"{e['parameter']:g}"
            lines.append(
                f"{e['name']:<22}{param:>7}{e['correct_kept']:>8}"
                f"{e['correct_lost']:>8}{e['wrong_kept']:>8}"
                f"{e['wrong_removed']:>10}"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str]) -> int:
    """Count the effect of every rule on one data set and write the tables.

    Returns
    -------
    int:
        0 on success.
    """
    args = build_parser().parse_args(argv)
    labels = read_labels(args.labels)
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    aliases = read_alias_map(args.alias_map) if args.alias_map else None
    judge = build_judge(labels, read_version_classes(args.classes), scoring, aliases)
    gold = {label.entry_id: label.work_id for label in labels}
    prefix = args.entry_prefix

    def is_wanted(entry_id: EntryId) -> bool:
        """Tell whether the entry belongs to the counted set."""
        return entry_id in gold if prefix is None else entry_id.startswith(prefix)

    fallback = None
    if args.fallback_pipeline is not None:
        fallback = read_outcomes(
            sorted(args.fallback_pipeline.glob(f"{FALLBACK_STEP}/*/*/decisions.jsonl")),
            judge.judge,
            gold,
        )
    links = read_bm25_links(
        args.pipeline, judge.judge, gold, entry_ids=is_wanted, fallback=fallback
    )
    rules = build_rules(args.score_grid, args.similarity_grid)
    groups: dict[str, dict[str, Json]] = {}
    for group, members in split_groups(links, gold, prefix is not None).items():
        effects: list[Effect] = [evaluate_rule(members, rule) for rule in rules]
        n_correct = sum(1 for x in members if x.outcome == "correct")
        groups[group] = {
            "n_links": len(members),
            "n_correct": n_correct,
            "n_wrong": len(members) - n_correct,
            "rules": [asdict(e) | {"name": str(e.name)} for e in effects],
        }
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "name": args.name,
        "fallback": "metadata step alone" if fallback is not None else "unlinked",
        "groups": groups,
    }
    (args.out / f"{args.name}.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.out / f"{args.name}.txt").write_text(
        render_text(args.name, groups), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
