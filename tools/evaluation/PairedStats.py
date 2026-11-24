"""Compute Wilson intervals, exact McNemar tests and a paper bootstrap, by hand.

This tool is not part of the pipeline. It is the statistics script of the
planned final evaluation, promoted from the ad-hoc scripts of the
dev207 run records. It scores every run with the rule of
``citematch.evaluation.scoring``, which ``tools/evaluation/Evaluate.py`` also uses, so
the correctness of an entry is the same as in the metrics files.

A run is one set of decisions, given as ``NAME=PATH[,PATH...]``
(``--run``). The tool reports, for each run, the version-aware accuracy over
all entries with its 95 % Wilson interval. For each ``--compare A B`` it
reports the discordant pairs (entries only A gets right, entries only B gets
right) and the two-sided exact McNemar p-value. For each ``--contrast A B C D``
it reports the difference of drops ``(A - B) - (C - D)`` in correct entries,
with a bootstrap 95 % interval that resamples citing papers (the part of the
entry id before ``#``) with replacement. The bootstrap uses ``--resamples``
draws (default 10000) and ``--seed`` (default 42), and the interval is the
2.5th and 97.5th order statistic of the draws.

Output: a text summary on standard output and, with ``--out``, the same
numbers as one JSON file. Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

from citematch.core.contracts import EntryId, InvariantError
from citematch.evaluation.scoring import (
    build_judge,
    read_alias_map,
    read_scoring_buckets,
    score,
    wilson,
)
from citematch.storage.jsonl import (
    open_atomic_text,
    read_bib_entries,
    read_decisions,
    read_labels,
    read_version_classes,
)

DEFAULT_SEED = 42
DEFAULT_RESAMPLES = 10000


def mcnemar(
    first: Mapping[EntryId, bool], second: Mapping[EntryId, bool]
) -> tuple[int, int, float]:
    """Return the discordant pairs and the two-sided exact McNemar p-value.

    The result is ``(only_first, only_second, p)``. Without discordant pairs
    ``p`` is 1.0.
    """
    only_first = sum(1 for e, ok in first.items() if ok and not second[e])
    only_second = sum(1 for e, ok in second.items() if ok and not first[e])
    n = only_first + only_second
    if n == 0:
        return only_first, only_second, 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_first, only_second) + 1))
    return only_first, only_second, min(1.0, 2 * tail / 2**n)


def bootstrap_contrast(
    correct: Sequence[Mapping[EntryId, bool]],
    entries: Sequence[EntryId],
    resamples: int,
    seed: int,
) -> tuple[int, int, int]:
    """Bootstrap ``(A - B) - (C - D)`` over citing papers.

    Parameters
    ----------
    correct:
        The correctness maps of A, B, C and D, in this order.
    entries:
        All entry ids, in input order.
    resamples:
        The number of bootstrap draws.
    seed:
        The seed of the random generator.

    Returns
    -------
    tuple[int, int, int]:
        The observed difference and the 2.5th and 97.5th order statistic.
    """
    a, b, c, d = correct

    def contrast(chosen: Sequence[EntryId]) -> int:
        return sum(a[e] - b[e] - c[e] + d[e] for e in chosen)

    papers: dict[str, list[EntryId]] = defaultdict(list)
    for entry in entries:
        papers[str(entry).split("#")[0]].append(entry)
    keys = list(papers)
    rng = random.Random(seed)
    draws = sorted(
        contrast([e for p in (rng.choice(keys) for _ in keys) for e in papers[p]])
        for _ in range(resamples)
    )
    low = draws[(resamples * 25 + 999) // 1000 - 1]
    high = draws[resamples * 975 // 1000 - 1]
    return contrast(entries), low, high


def parse_run(spec: str) -> tuple[str, list[Path]]:
    """Split ``NAME=PATH[,PATH...]`` into its two parts."""
    parts = spec.split("=", 1)
    if len(parts) != 2 or not all(parts):
        raise argparse.ArgumentTypeError(f"expected NAME=PATH[,PATH...]: {spec}")
    return parts[0], [Path(p) for p in parts[1].split(",")]


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="PairedStats")
    parser.add_argument("--entries", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--buckets", type=Path, required=True)
    parser.add_argument(
        "--version-groups",
        type=Path,
        default=None,
        help="version groups of BuildIdentityBuckets.py; required by buckets "
        "with a sidecar, else off by default",
    )
    parser.add_argument("--alias-map", type=Path, default=None)
    parser.add_argument("--run", type=parse_run, action="append", required=True)
    parser.add_argument("--compare", nargs=2, action="append", default=[])
    parser.add_argument("--contrast", nargs=4, action="append", default=[])
    parser.add_argument("--resamples", type=int, default=DEFAULT_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path)
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, compute the statistics, print and optionally write them.

    Returns
    -------
    int:
        The process exit code: 0 on success.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    entries = [e for path in args.entries for e in read_bib_entries(path)]
    labels = read_labels(args.labels)
    classes = read_version_classes(args.classes)
    scoring = read_scoring_buckets(args.buckets, args.version_groups)
    entry_ids = [e.entry_id for e in entries]
    aliases = read_alias_map(args.alias_map) if args.alias_map else None
    judge = build_judge(labels, classes, scoring, aliases)

    correct: dict[str, dict[EntryId, bool]] = {}
    report: dict[str, object] = {"n": len(entries), "runs": {}}
    if scoring.version_groups_sha256 is not None:
        report["version_groups_sha256"] = scoring.version_groups_sha256
    runs: dict[str, object] = {}
    for name, paths in args.run:
        if name in correct:
            parser.error(f"run name given twice: {name}")
        results = [r for path in paths for r in read_decisions(path)]
        rows = score(entries, results, judge)
        correct[name] = {row.entry_id: row.is_version_correct for row in rows}
        hits = sum(correct[name].values())
        interval = wilson(hits, len(entries))
        if interval is None:
            raise InvariantError("the entries hold no entry")
        low, high = interval.low, interval.high
        runs[name] = {"version_correct": hits, "low": low, "high": high}
        print(f"{name}: {hits}/{len(entries)} ({low:.4f} to {high:.4f})")
    report["runs"] = runs

    for names in [*args.compare, *args.contrast]:
        for name in names:
            if name not in correct:
                parser.error(f"unknown run name: {name}")
    compares: list[dict[str, object]] = []
    for first, second in args.compare:
        only_first, only_second, p = mcnemar(correct[first], correct[second])
        compares.append(
            {"first": first, "second": second, "only_first": only_first,
             "only_second": only_second, "p": p}
        )
        print(f"{first} vs {second}: ({only_first}, {only_second}, {p})")
    report["compare"] = compares
    contrasts: list[dict[str, object]] = []
    for names in args.contrast:
        observed, low, high = bootstrap_contrast(
            [correct[n] for n in names], entry_ids, args.resamples, args.seed
        )
        a, b, c, d = names
        contrasts.append(
            {"runs": names, "observed": observed, "low": low, "high": high}
        )
        print(f"({a} - {b}) - ({c} - {d}): {observed} ({low} to {high})")
    report["contrast"] = contrasts

    if args.out is not None:
        with open_atomic_text(args.out) as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
