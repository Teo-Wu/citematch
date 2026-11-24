"""Contract tests for ``core/isolation.py``."""

import pytest
from builders import entry_id
from citematch.core.contracts import (
    EntryId,
    ErrorInfo,
    ErrorKind,
    ItemError,
    MalformedExtractionError,
    PermanentItemError,
    StageHaltError,
    TransientItemError,
)
from citematch.core.isolation import describe_error, run_isolated


def _get_id(n: int) -> EntryId:
    return entry_id(n)


def _error_row(eid: EntryId, info: ErrorInfo) -> str:
    return f"ERR {eid} {info.kind.value}"


def _run(items: list[int], failing: set[int], ratio: float) -> list[str]:
    def process(n: int) -> str:
        if n in failing:
            raise PermanentItemError(f"item {n}")
        return f"ok {n}"

    return list(run_isolated(items, _get_id, process, _error_row, ratio))


def test_failed_item_becomes_error_row_in_place() -> None:
    # expects: one row per item in input order; an ItemError gives an error row for that
    # item only; an empty chunk gives no rows
    rows = _run([1, 2, 3], {2}, ratio=0.5)
    assert rows == ["ok 1", f"ERR {entry_id(2)} permanent", "ok 3"]
    assert _run([], set(), ratio=0.0) == []


def test_halts_only_when_ratio_is_exceeded_and_carries_all_rows() -> None:
    # expects: 1 of 4 failed with ratio 0.25 does not halt ("above which"); 2 of 4
    # raises StageHaltError whose rows hold every item in order, error rows included
    assert len(_run([1, 2, 3, 4], {1}, ratio=0.25)) == 4
    with pytest.raises(StageHaltError) as caught:
        _run([1, 2, 3], {1, 2}, ratio=0.5)
    assert list(caught.value.rows) == [
        f"ERR {entry_id(1)} permanent",
        f"ERR {entry_id(2)} permanent",
        "ok 3",
    ]


def test_describe_error_maps_class_name_message_and_kind() -> None:
    # expects: error_type is the class name, message is str(exception); Transient,
    # Permanent and MalformedExtraction map to their own ErrorKind, a bare ItemError to
    # PERMANENT
    info = describe_error(MalformedExtractionError("no title field"))
    assert (info.error_type, info.message) == (
        "MalformedExtractionError",
        "no title field",
    )
    assert info.kind is ErrorKind.MALFORMED_EXTRACTION
    assert describe_error(TransientItemError("t")).kind is ErrorKind.TRANSIENT
    assert describe_error(PermanentItemError("p")).kind is ErrorKind.PERMANENT
    assert describe_error(ItemError("i")).kind is ErrorKind.PERMANENT
