"""Per-entry error isolation shared by all batch functions.

Every step processes a whole chunk of entries in one call. If the work on
one entry raises an ``ItemError``, that must not stop the other entries:
the failure is turned into an error row for that entry only. If too large
a share of the entries fails, the step stops with a ``StageHaltError``.
This module holds the one helper that does this, so that no step
implements it again.

The denominator of the ratio is the number of items of one call. The ratio
is a required config value.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from citematch.core.contracts import (
    EntryId,
    ErrorInfo,
    ErrorKind,
    ItemError,
    MalformedExtractionError,
    StageHaltError,
    TransientItemError,
)


def describe_error(error: ItemError) -> ErrorInfo:
    """Convert a caught ``ItemError`` into the record stored in an error row.

    ``error_type`` is the class name of the exception and ``message`` is
    ``str(error)``, so the row says which kind of failure occurred and why.

    ``kind`` follows the exception class, and the most specific class wins
    because ``MalformedExtractionError`` is a subclass of
    ``PermanentItemError``. A ``TransientItemError`` maps to
    ``ErrorKind.TRANSIENT``, a ``MalformedExtractionError`` maps to
    ``ErrorKind.MALFORMED_EXTRACTION``, and a ``PermanentItemError`` maps to
    ``ErrorKind.PERMANENT``. A bare ``ItemError`` that is none of these
    subclasses also maps to ``ErrorKind.PERMANENT``, so it is not retried.
    """
    if isinstance(error, TransientItemError):
        kind = ErrorKind.TRANSIENT
    elif isinstance(error, MalformedExtractionError):
        kind = ErrorKind.MALFORMED_EXTRACTION
    else:
        kind = ErrorKind.PERMANENT
    return ErrorInfo(kind, type(error).__name__, str(error))


def run_isolated[Item, Row](
    items: Sequence[Item],
    get_id: Callable[[Item], EntryId],
    process: Callable[[Item], Row],
    make_error_row: Callable[[EntryId, ErrorInfo], Row],
    max_error_ratio: float,
) -> Sequence[Row]:
    """Process every item, turning an ``ItemError`` into an error row.

    Parameters
    ----------
    items:
        The items of one chunk.
    get_id:
        Returns the entry identifier of an item, for the error row.
    process:
        The work for one item; it may raise ``ItemError``.
    make_error_row:
        Builds the error row of the step's record type.
    max_error_ratio:
        Fraction of failed items above which the step stops.

    Only ``ItemError`` is caught. Any other exception propagates unchanged,
    because it signals a bug or a broken environment rather than a failed
    entry.

    Returns
    -------
    Sequence[Row]:
        One row per item, in the order of ``items``.

    Raises
    ------
    StageHaltError:
        If the share of failed items exceeds ``max_error_ratio``. The error
        carries all rows in its ``rows`` field. The stage script writes them
        to ``<output>.halted.jsonl``, logs, exits non-zero and never writes
        the regular output, so no work is lost. The ratio is per
        chunk: failed items divided by all items given to this call.
    """
    rows: list[Row] = []
    failed = 0
    for item in items:
        try:
            rows.append(process(item))
        except ItemError as error:
            failed += 1
            rows.append(make_error_row(get_id(item), describe_error(error)))
    if items and failed / len(items) > max_error_ratio:
        raise StageHaltError(
            f"{failed} of {len(items)} items failed, "
            f"more than the allowed ratio {max_error_ratio}",
            rows,
        )
    return rows
