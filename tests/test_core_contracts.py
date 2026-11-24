"""Contract tests for ``core/contracts.py``."""

from pathlib import Path

import pytest
from builders import BIB_KEY, work
from citematch.core.contracts import (
    Candidate,
    CandidateSummary,
    Decision,
    DecisionStatus,
    EntryId,
    ErrorInfo,
    ErrorKind,
    Extraction,
    ExtractStatus,
    InvariantError,
    KeyScheme,
    RecordFormatError,
    RetrievalResult,
    RetrievalStatus,
    WorkKey,
    make_entry_id,
    split_entry_id,
)


def test_entry_id_joins_paper_id_and_bib_key_and_splits_back() -> None:
    # expects: the id is "<paper_id>#<bib_key>", splitting gives the parts back (also
    # when the paper id contains '#'), an id without '#' raises ValueError
    assert make_entry_id("1809.10617", BIB_KEY) == f"1809.10617#{BIB_KEY}"
    for paper_id in ["1809.10617", "math/0301234", "odd#paper"]:
        assert split_entry_id(make_entry_id(paper_id, BIB_KEY)) == (paper_id, BIB_KEY)
    with pytest.raises(ValueError):
        split_entry_id(EntryId("no-separator-here"))


def test_match_result_rejects_impossible_states() -> None:
    # expects: OK without work_id, ERROR without error, work_id or error on other
    # statuses raise InvariantError
    eid = EntryId(f"p#{BIB_KEY}")
    info = ErrorInfo(ErrorKind.PERMANENT, "X", "boom")
    with pytest.raises(InvariantError):
        Decision(eid, DecisionStatus.OK)
    with pytest.raises(InvariantError):
        Decision(eid, DecisionStatus.ERROR)
    with pytest.raises(InvariantError):
        Decision(
            eid,
            DecisionStatus.NO_MATCH,
            work_id=WorkKey(KeyScheme.DOI, "10.1/x"),
        )
    with pytest.raises(InvariantError):
        Decision(eid, DecisionStatus.NO_MATCH, error=info)


def test_extract_and_retrieval_records_tie_error_to_status() -> None:
    # expects: error is set exactly when status is ERROR, for Extraction and
    # RetrievalResult
    eid = EntryId(f"p#{BIB_KEY}")
    info = ErrorInfo(ErrorKind.TRANSIENT, "X", "boom")
    with pytest.raises(InvariantError):
        Extraction(eid, status=ExtractStatus.ERROR)
    with pytest.raises(InvariantError):
        Extraction(eid, status=ExtractStatus.OK, error=info)
    with pytest.raises(InvariantError):
        RetrievalResult(eid, RetrievalStatus.ERROR)
    assert RetrievalResult(eid, RetrievalStatus.ERROR, error=info).error == info


def test_record_format_error_keeps_path_and_line() -> None:
    # expects: RecordFormatError keeps path and line; the message is "path:line: reason"
    error = RecordFormatError(Path("a.jsonl"), 3, "bad")
    assert (error.path, error.line) == (Path("a.jsonl"), 3)
    assert str(error) == "a.jsonl:3: bad"


def test_match_result_candidate_fields_are_exclusive() -> None:
    # expects: candidates and candidate_summary both filled raises InvariantError;
    # either alone is valid
    eid = EntryId(f"p#{BIB_KEY}")
    cands = (Candidate(work(1), 1.0),)
    summary = (CandidateSummary(work(1).work_id, 1.0),)
    with pytest.raises(InvariantError):
        Decision(
            eid,
            DecisionStatus.NO_MATCH,
            candidates=cands,
            candidate_summary=summary,
        )
    assert Decision(
        eid, DecisionStatus.NO_MATCH, candidates=cands
    ).candidates == cands
    assert Decision(
        eid, DecisionStatus.NO_MATCH, candidate_summary=summary
    ).candidate_summary == summary
