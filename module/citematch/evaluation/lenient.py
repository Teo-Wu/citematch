"""The same-title lenient scoring rule of the evaluation tools.

A link counts under this rule if the linked record has the same title as the
gold record, whatever the authors, the year or the identifiers. It is an
upper bound of the accuracy: it also accepts other works with a generic title.
"""

from __future__ import annotations

import difflib
import gzip
import json
from pathlib import Path

from citematch.core.constants import LENIENT_TITLE_RATIO
from citematch.core.contracts import RecordFormatError
from citematch.core.text import normalise_title


def read_work_titles(path: Path) -> dict[str, str]:
    """Read the titles of a works file (JSONL, optionally gzipped) by work id.

    A work without a title is left out.

    Raises
    ------
    RecordFormatError:
        If a line is not a JSON object with a ``work_id``.
    """
    titles: dict[str, str] = {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                work_id = str(record["work_id"])
                title = record.get("title")
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                raise RecordFormatError(path, number, "bad works line") from error
            if isinstance(title, str) and title:
                titles[work_id] = title
    return titles


def is_same_title(gold_title: str, linked_title: str) -> bool:
    """Tell whether two titles are the same under the lenient rule.

    The titles are put in the normalised title form (lower case, punctuation
    removed) and compared with ``difflib.SequenceMatcher``; a ratio of at
    least ``LENIENT_TITLE_RATIO`` counts as the same title.
    """
    a = normalise_title(gold_title)
    b = normalise_title(linked_title)
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= LENIENT_TITLE_RATIO
