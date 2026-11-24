"""Shared file and index helpers of the dataset tools.

The tools that build the synthetic set and its inputs open the local index,
write JSON lines and record a manifest with hashes and the git commit. This
module holds these steps once, so that every tool does them the same way.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from citematch.core.constants import CORPUS_HASH_FILE, HASH_KEY
from citematch.core.contracts import CheckError, CorpusHash, TantivyIndex
from citematch.storage import index_store
from citematch.storage.jsonl import open_atomic_text


def open_index(index_dir: Path) -> tuple[TantivyIndex, CorpusHash]:
    """Open the local index read-only, accepting the corpus hash of its stamp.

    Returns
    -------
    index: TantivyIndex
        The opened index.
    corpus_hash: CorpusHash
        The corpus hash that the stamp file of the index names.

    Raises
    ------
    CheckError:
        If the stamp file holds no corpus hash.
    """
    stamp = json.loads((index_dir / CORPUS_HASH_FILE).read_text(encoding="utf-8"))
    if not isinstance(stamp, dict) or HASH_KEY not in stamp:
        raise CheckError(f"the index stamp has no {HASH_KEY}")
    corpus_hash = CorpusHash(str(stamp[HASH_KEY]))
    return index_store.load_index(index_dir, corpus_hash), corpus_hash


def write_jsonl(
    path: Path, rows: Sequence[Mapping[str, object]], *, sort_keys: bool = False
) -> None:
    """Write one JSON object per line, atomically, creating the directory.

    Keys keep their insertion order unless ``sort_keys`` is set.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_atomic_text(path) as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, sort_keys=sort_keys) + "\n"
            )
