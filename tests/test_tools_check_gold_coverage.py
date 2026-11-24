"""Contract tests of the by-hand tool ``tools/evaluation/CheckGoldCoverage.py``.

The tool is loaded by path because nothing may import a tool by name. The
API is replaced by a mocked resolver; no test uses the network.
"""


from citematch.core.contracts import KeyScheme, OpenAlexId, WorkKey
from golden import load_script

tool = load_script("tools", "evaluation/CheckGoldCoverage")


def _key(value: str, scheme: KeyScheme = KeyScheme.OPENALEX) -> WorkKey:
    return WorkKey(scheme, value)


def _resolve(work_id: OpenAlexId) -> object:
    table = {
        "W2": tool.Resolution(tool.Outcome.MERGED, OpenAlexId("W20")),
        "W3": tool.Resolution(tool.Outcome.DELETED),
        "W4": tool.Resolution(tool.Outcome.UNRESOLVED, detail="HTTP 500"),
    }
    return table[work_id]


def test_check_coverage_counts_present_merged_deleted_and_unresolved() -> None:
    # expects: ids the index holds are present; each missing id is counted once by its
    # API outcome, per set and role
    sets = {
        "dev": tool.collect_ids(
            [_key("W1"), _key("W2"), _key("W3")],
            [_key("W1"), _key("W2"), _key("W4")],
        ),
        "test": tool.collect_ids([_key("W2"), _key("10.1/x", KeyScheme.DOI)], []),
    }
    asked: list[str] = []

    def resolve(work_id: OpenAlexId) -> object:
        asked.append(work_id)
        return _resolve(work_id)

    result = tool.check_coverage(sets, lambda work_id: work_id == "W1", resolve)
    gold = result["sets"]["dev"]["gold"]
    assert (gold["total"], gold["present"], gold["merged"], gold["deleted"]) == (
        3,
        1,
        1,
        1,
    )
    members = result["sets"]["dev"]["version_member"]
    assert (members["present"], members["merged"], members["unresolved"]) == (1, 1, 1)
    assert result["sets"]["test"]["gold"]["merged"] == 1
    assert result["other_scheme"] == {"dev": 0, "test": 1}
    assert sorted(asked) == ["W2", "W3", "W4"]


def test_merged_mapping_lists_old_and_new_id_with_users() -> None:
    # expects: only merged ids appear in the TSV, with the new id and the sets that use
    # the old one
    sets = {
        "dev": tool.collect_ids([_key("W2"), _key("W3")], []),
        "test": tool.collect_ids([_key("W2")], []),
    }
    result = tool.check_coverage(sets, lambda work_id: False, _resolve)
    assert tool.format_merged(result) == (
        "old_id\tnew_id\tused_by\nW2\tW20\tdev:gold,test:gold\n"
    )


def test_report_names_every_count() -> None:
    # expects: the text report has one line per set and role with the five counts
    sets = {"dev": tool.collect_ids([_key("W1"), _key("W3")], [])}
    result = tool.check_coverage(sets, lambda work_id: work_id == "W1", _resolve)
    assert "dev gold: 2 ids, 1 present, 0 merged, 1 deleted" in tool.format_report(
        result
    )
