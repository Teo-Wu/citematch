"""Print the provisional results table of the test89 final runs and check the sums.

Usage: Summarize.py RECORD_DIR KEY_FILE. Scores every run with the version-aware
rule (``citematch.evaluation.scoring``), the buckets and the gold alias map of
``evaluate.sh``, and splits the entries of a run into: correct, wrong (a link
whose pair is adjudicated), pending (a link that is not correct and whose
pair of gold work and linked work is on the pending sheet), not linked
(no_match), error. The key file only tells which pairs are pending;
nothing about the runs is printed from it. Stops with a message if the five
columns of a run do not add up to the number of entries, or the decided counts
of the steps of a chain do not add up to its links.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

from citematch.core.contracts import DecisionStatus
from citematch.evaluation.scoring import Judge, read_alias_map, score
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_identity_buckets,
    read_labels,
    read_version_classes,
)

CT = "chain_exact_title+title_bm25+biblio"
RUNS = [
    ("H1 full chain, Gemma", "gemma", CT),
    ("H2 exact_title alone, Gemma", "gemma", "exact_title"),
    ("H3 chain, GROBID", "grobid", CT),
    ("H4 chain, Llama", "llama", CT),
]
DATA = Path("data/test89")
ALIAS = Path("runs/2026-10-18-gold-coverage-v6/alias-map/old_to_new.tsv")


def steps_of(directory: Path) -> tuple[Counter[str], Counter[str]]:
    """Return the ok count per step line and the entries per decider."""
    ok: Counter[str] = Counter()
    decided: Counter[str] = Counter()
    for path in sorted(directory.glob("*/test89/steps.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "step":
                ok[row["step"]] += row["ok"] + row["error"]
            else:
                decided[str(row["decided_by"])] += 1
    return ok, decided


def main(record: Path, key_file: Path) -> int:
    """Print the table and check the sums."""
    evaluation = record / "evaluation"
    pending = {
        (str(k["gold"]), str(k["candidate"]))
        for k in map(json.loads, key_file.read_text().splitlines())
    }
    judge = Judge(
        read_labels(DATA / "gold" / "labels.jsonl"),
        read_version_classes(DATA / "gold" / "version_classes.jsonl"),
        read_identity_buckets(evaluation / "buckets.jsonl"),
        read_alias_map(ALIAS),
    )
    entries = [
        e
        for p in sorted((record / "pipeline" / "gemma" / "prep").glob("*/test89/entries.jsonl"))
        for e in read_bib_entries(p)
    ]
    print("| run | correct | wrong | pending | not linked | error | sum | strict | links | steps: decided per step |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, extractor, tag in RUNS:
        directory = record / "pipeline" / extractor / tag
        decisions = [
            d for p in sorted(directory.glob("*/test89/decisions.jsonl"))
            for d in read_decisions(p)
        ]
        by_entry = {d.entry_id: d for d in decisions}
        c: Counter[str] = Counter()
        strict = 0
        for row in score(entries, decisions, judge):
            decision = by_entry[row.entry_id]
            strict += row.is_strict_correct
            if row.is_version_correct:
                c["correct"] += 1
            elif decision.status is DecisionStatus.OK:
                assert decision.work_id is not None
                pair = (judge.gold[row.entry_id].value, decision.work_id.value)
                c["pending" if pair in pending else "wrong"] += 1
            elif decision.status is DecisionStatus.NO_MATCH:
                c["not linked"] += 1
            else:
                c["error"] += 1
        total = sum(c.values())
        links = c["correct"] + c["wrong"] + c["pending"]
        text = ""
        if tag.startswith("chain_"):
            ok, decided = steps_of(directory)
            if sum(ok.values()) != links or any(ok[s] != decided[s] for s in ok):
                raise SystemExit(f"{label}: the steps do not add up to the links")
            text = ", ".join(f"{s} {n}" for s, n in ok.items())
        if total != len(entries):
            raise SystemExit(f"{label}: the outcomes add up to {total}")
        print(
            f"| {label} | {c['correct']} | {c['wrong']} | {c['pending']} | "
            f"{c['not linked']} | {c['error']} | {total} | "
            f"{strict} | {links} | {text} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
