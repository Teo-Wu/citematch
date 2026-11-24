"""Split the HPC sample into the development and test layout of the tools.

The HPC export is one gzipped JSONL file with every sampled paper. The
dataset tools read the layout ``<out>/<split>/<year>/<chunk>.jsonl`` of
``SamplePapers.py``. This script writes each paper once, unchanged, into
``<out>/<split>/<year>/hpc.jsonl``. The split is the frozen split of
``citematch.evaluation.sampling.get_split`` with the given seed, so
``HandStratum.py`` leaves out the same development papers. The year is the
``year`` field of the paper. A paper in both roles (M and pool) is still
written once, because its entries must have one entry id each.

Run from the repository root root:
``uv run --frozen python runs/2026-11-04-silver-hpc/SplitSample.py
runs/2026-11-04-silver-hpc/sample/unarxive_sample.jsonl.gz
runs/2026-11-04-silver-hpc/split --seed 42``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from citematch.evaluation.sampling import Split, get_split

CHUNK_NAME = "hpc.jsonl"


def main(argv: Sequence[str]) -> int:
    """Write the split directories and a manifest with counts and hashes."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("sample", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args(argv)
    lines: dict[tuple[str, int], list[str]] = {}
    seen: set[str] = set()
    counts: Counter[str] = Counter()
    with gzip.open(args.sample, "rt", encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            paper = json.loads(line)
            paper_id = str(paper["paper_id"])
            if paper_id in seen:
                raise SystemExit(f"paper {paper_id} occurs twice")
            seen.add(paper_id)
            split = get_split(args.seed, paper_id)
            year = int(paper["year"])
            text = line if line.endswith("\n") else line + "\n"
            lines.setdefault((split.value, year), []).append(text)
            for role in paper["roles"]:
                counts[f"{split.value}/{role}"] += 1
            counts[split.value] += 1
    hashes: dict[str, str] = {}
    for (split_name, year), split_lines in sorted(lines.items()):
        target = args.out / split_name / str(year) / CHUNK_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        text = "".join(split_lines)
        target.write_text(text, encoding="utf-8")
        hashes[f"{split_name}/{year}/{CHUNK_NAME}"] = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()
    for split in Split:
        (args.out / split.value).mkdir(parents=True, exist_ok=True)
    manifest = {"seed": args.seed, "counts": dict(sorted(counts.items())),
                "files": hashes}
    (args.out / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest["counts"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
