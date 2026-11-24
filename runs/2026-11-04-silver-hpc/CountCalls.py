"""Count the model calls that the stage ``run`` of each H2 chain will make.

For every chain input (chain-dev, chain-test, chain-hand) the entries are read
as the pipeline's prep step reads them, the cache key of each is computed with
the production Gemma parameters (``make_cache_key``: the key depends on the
raw string and the model only), and the keys are looked up in the chain's
SQLite answer store, which ``prepare`` seeded with the Gemma answers of the
POC record. Calls = distinct keys not in the store. Writes ``calls.json``.
Run from the repository root root after the three ``prepare`` stages:
``uv run --frozen python runs/2026-11-04-silver-hpc/CountCalls.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from citematch.core.config import ExtractParams
from citematch.core.constants import PROMPT_VERSION
from citematch.integration.prep import prepare_chunk
from citematch.linking.extract import make_cache_key
from citematch.storage.answer_store import AnswerStore

RUN = Path(__file__).parent
MODEL = "google/gemma-4-26B-A4B-it"


def main() -> int:
    """Count entries, distinct keys, store hits and calls per input."""
    result: dict[str, dict[str, int]] = {}
    union: set[str] = set()
    for name in ("chain-dev", "chain-test", "chain-hand"):
        chain = RUN / name
        input_dir = Path((chain / "inputdir.txt").read_text().strip()).name if (
            chain / "inputdir.txt"
        ).is_file() else "input"
        cache = chain / "llm-cache"
        params = ExtractParams(PROMPT_VERSION, MODEL, cache, None, 1)
        store = AnswerStore(cache)
        entries = [
            e
            for chunk in sorted((chain / input_dir / "in").glob("*/*.jsonl"))
            for e in prepare_chunk(chunk)
        ]
        keys = {make_cache_key(params, e) for e in entries}
        missing = {k for k in keys if store.get(k) is None}
        union |= missing
        result[name] = {
            "entries": len(entries),
            "distinct_raw": len(keys),
            "in_poc_store": len(keys) - len(missing),
            "calls": len(missing),
        }
        store.close()
    result["all_three_distinct_calls"] = {"calls": len(union)}
    (RUN / "calls.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
