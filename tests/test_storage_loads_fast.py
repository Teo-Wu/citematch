"""Tests for ``loads_fast``, the orjson-backed reader for raw JSON records."""

from __future__ import annotations

import json

import pytest
from citematch.storage.records import loads_fast

RECORDS = [
    '{"id": "https://openalex.org/W1", "title": "Über \\u00e9 \\ud83d\\ude00 日本語"}',
    '{"a": {"b": [1, 2.5, null, true, {"c": []}]}, "d": "x"}',
    '{"score": 1.7976931348623157e308, "tiny": 5e-324, "neg": -0.0, "n": 1e22}',
    '{"big": 9223372036854775807, "small": -9223372036854775808}',
    '[1, 2, 3]',
    '"text"',
    '{"abstract_inverted_index": {"a": [0, 5], "b": [1]}}',
]


@pytest.mark.parametrize("text", RECORDS)
def test_matches_stdlib(text: str) -> None:
    """The parsed value equals what ``json.loads`` returns, from str or bytes."""
    expected = json.loads(text)
    assert loads_fast(text) == expected
    assert loads_fast(text.encode("utf-8")) == expected


def test_invalid_json_is_value_error_and_nan_falls_back_to_stdlib() -> None:
    """Broken JSON raises ``ValueError``; NaN and infinity, which ``orjson``
    rejects, are still read as the stdlib reads them."""
    with pytest.raises(ValueError):
        loads_fast('{"a": ')
    value = loads_fast('{"x": NaN, "y": Infinity, "z": 1e400}')
    assert isinstance(value, dict)
    assert value["x"] != value["x"]
    assert value["y"] == float("inf")
    assert value["z"] == float("inf")


def test_documented_differences_from_the_stdlib() -> None:
    """A 128-bit integer becomes a float, and repeated keys keep the last value."""
    text = "123456789012345678901234567890"
    assert json.loads(text) == 123456789012345678901234567890
    assert loads_fast(text) == pytest.approx(1.2345678901234568e29)
    assert isinstance(loads_fast(text), float)
    assert loads_fast('{"a": 1, "a": 2}') == {"a": 2}
