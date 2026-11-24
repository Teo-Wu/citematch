"""Print the results table of the rerun and check that the counts add up.

Usage: summarize.py EVALUATION_DIR PIPELINE_DIR. Reads the metrics files and
the steps.jsonl of the chains. Stops with a message if, for a run, correct plus
wrong plus not linked plus error is not the number of entries, or if the
decided counts of the steps do not add up to the decisions of the chain.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

RUNS = [
    ("gemma-chain", "gemma", "chain_exact_title+title_bm25+biblio"),
    ("gemma-exact_title", "gemma", "exact_title"),
    ("gemma-title_bm25", "gemma", "title_bm25"),
    ("gemma-biblio", "gemma", "biblio"),
    ("llama-chain", "llama", "chain_exact_title+title_bm25+biblio"),
    ("grobid-chain", "grobid", "chain_exact_title+title_bm25+biblio"),
    ("released-mapped", None, None),
    ("released-raw", None, None),
]


def steps_of(pipeline: Path, extractor: str, tag: str) -> tuple[Counter[str], Counter[str], Counter[str]]:
    """Return the ok counts of the step lines and the entries per decider.

    An error is final, so the step that raised it is the decider of that entry;
    the step's error count is therefore added to its ok count in the second
    value's comparison.
    """
    ok: Counter[str] = Counter()
    decided: Counter[str] = Counter()
    final: Counter[str] = Counter()
    for path in sorted((pipeline / extractor / tag).glob("*/dev207/steps.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["kind"] == "step":
                ok[row["step"]] += row["ok"]
                final[row["step"]] += row["ok"] + row["error"]
            else:
                decided[str(row["decided_by"])] += 1
    return ok, decided, final


def main(argv: list[str]) -> int:
    evaluation, pipeline = Path(argv[0]), Path(argv[1])
    print("| run | correct (VA) | strict | wrong | not_linked | error | linked | steps: decided per step |")
    print("|---|---|---|---|---|---|---|---|")
    for name, extractor, tag in RUNS:
        m = json.loads((evaluation / f"metrics-{name}.json").read_text())
        n = m["n"]
        correct = round(m["accuracy_version_aware"]["value"] * n)
        strict = round(m["accuracy_strict"]["value"] * n)
        wrong = m["n_ok"] - correct
        not_linked = m["n_no_match"] + m["n_missing"]
        if correct + wrong + not_linked + m["n_error"] != n or wrong < 0:
            raise SystemExit(f"{name}: the counts do not add up to {n}")
        text = ""
        if extractor is not None and tag.startswith("chain_"):
            ok, decided, final = steps_of(pipeline, extractor, tag)
            if sum(ok.values()) != m["n_ok"] or any(
                final[s] != decided[s] for s in final
            ):
                raise SystemExit(f"{name}: the steps do not add up to the chain")
            text = ", ".join(f"{s} {c}" for s, c in ok.items())
        print(f"| {name} | {correct} | {strict} | {wrong} | {not_linked} | {m['n_error']} | {m['n_ok']} | {text} |")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
