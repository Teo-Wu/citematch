"""Tests of the by-hand tool ``tools/evaluation/PairedStats.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest
from citematch.core.contracts import EntryId
from golden import load_script

tool = load_script("tools", "evaluation/PairedStats")


def _ids(n: int) -> list[EntryId]:
    return [EntryId(f"p{i}#b{i}") for i in range(n)]


def _pair(
    only_first: int, only_second: int, both: int = 0
) -> tuple[dict[EntryId, bool], dict[EntryId, bool]]:
    ids = _ids(only_first + only_second + both)
    first: dict[EntryId, bool] = {}
    second: dict[EntryId, bool] = {}
    for i, entry in enumerate(ids):
        first[entry] = i < only_first or i >= only_first + only_second
        second[entry] = only_first <= i
    return first, second


@pytest.mark.parametrize(
    ("only_first", "only_second", "both", "p"),
    [
        (15, 0, 0, 2 / 2**15),
        (6, 0, 0, 0.03125),
        (0, 0, 4, 1.0),
        (3, 3, 0, 1.0),  # capped at one, not 2 * 42 / 64
        (2, 7, 3, 0.1796875),
    ],
)
def test_mcnemar_p_value_table(
    only_first: int, only_second: int, both: int, p: float
) -> None:
    # expects: the exact two-sided p of the discordant pairs, also with the runs
    # swapped, and p = 1 for empty maps
    first, second = _pair(only_first, only_second, both)
    assert tool.mcnemar(first, second) == (only_first, only_second, pytest.approx(p))
    assert tool.mcnemar(second, first) == (only_second, only_first, pytest.approx(p))
    assert tool.mcnemar({}, {}) == (0, 0, 1.0)


def test_mcnemar_ignores_entries_both_get_wrong() -> None:
    # expects: entries wrong in both runs are not discordant
    ids = _ids(3)
    first = {ids[0]: True, ids[1]: False, ids[2]: False}
    second = {ids[0]: False, ids[1]: False, ids[2]: False}
    assert tool.mcnemar(first, second) == (1, 0, 1.0)


def _contrast_inputs() -> tuple[list[dict[EntryId, bool]], list[EntryId]]:
    ids = [EntryId(f"paper{i // 2}#b{i}") for i in range(12)]
    a = {e: i % 2 == 0 for i, e in enumerate(ids)}
    b = {e: i % 3 == 0 for i, e in enumerate(ids)}
    c = {e: i % 4 != 0 for i, e in enumerate(ids)}
    d = {e: i % 5 == 0 for i, e in enumerate(ids)}
    return [a, b, c, d], ids


def test_bootstrap_observed_value_is_the_plain_contrast() -> None:
    # expects: the first number is sum(A - B - C + D) over all entries, whatever
    # the seed
    correct, ids = _contrast_inputs()
    a, b, c, d = correct
    expected = sum(a[e] - b[e] - c[e] + d[e] for e in ids)
    assert tool.bootstrap_contrast(correct, ids, 100, 1)[0] == expected
    assert tool.bootstrap_contrast(correct, ids, 100, 2)[0] == expected


def test_bootstrap_interval_is_reproducible_ordered_and_seed_dependent() -> None:
    # expects: one seed gives one interval with low <= high; other seeds differ
    correct, ids = _contrast_inputs()
    first = tool.bootstrap_contrast(correct, ids, 200, 7)
    assert first == tool.bootstrap_contrast(correct, ids, 200, 7)
    assert first[1] <= first[2]
    others = {tool.bootstrap_contrast(correct, ids, 200, s)[1:] for s in range(10)}
    assert len(others) > 1


def test_bootstrap_resamples_whole_papers_and_has_no_spread_for_equal_pairs() -> None:
    # expects: one paper holding all entries gives the observed value in every
    # draw, and A == B, C == D give difference 0 with interval [0, 0]
    ids = [EntryId(f"only#b{i}") for i in range(4)]
    yes = {e: True for e in ids}
    zero = {e: False for e in ids}
    assert tool.bootstrap_contrast([yes, zero, zero, zero], ids, 50, 3) == (4, 4, 4)
    several = _ids(6)
    x = {e: i % 2 == 0 for i, e in enumerate(several)}
    y = {e: i % 3 == 0 for i, e in enumerate(several)}
    assert tool.bootstrap_contrast([x, x, y, y], several, 100, 42) == (0, 0, 0)


def test_parse_run_splits_name_and_paths_and_rejects_malformed_specs() -> None:
    # expects: NAME=PATH,PATH gives a name and two paths; a spec without two
    # non-empty parts is an argparse type error
    name, paths = tool.parse_run("base=a.jsonl,b.jsonl")
    assert (name, paths) == ("base", [Path("a.jsonl"), Path("b.jsonl")])
    for spec in ("only", "a=", "=x"):
        with pytest.raises(argparse.ArgumentTypeError):
            tool.parse_run(spec)
