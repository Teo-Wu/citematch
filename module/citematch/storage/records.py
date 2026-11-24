"""Strict reading of JSON values into typed fields, and the ``Work`` format.

Every reader in ``storage`` has to turn a parsed JSON value into a record and
reject anything that does not fit. This module holds the shared tool for that,
``Fields``, which hands out the entries of one JSON object with their type
checked and which refuses unknown keys, and the one place that knows how a
``Work`` is written as JSON. The corpus, the stored index records and
the record files all use that format, so they cannot drift apart.

All failures here are plain ``ValueError`` s without a location. The caller
that knows the file and the line wraps them into a ``RecordFormatError``.
The keys of a line of the OpenAlex data are the field names of ``Work``.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from enum import StrEnum

import orjson

from citematch.core.constants import OPENALEX_URL_PREFIX
from citematch.core.contracts import OpenAlexId, Work


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a JSON object, refusing a key that appears twice."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def loads_strict(text: str) -> object:
    """Parse one JSON text; an object that repeats a key is an error.

    The standard parser keeps the last of two equal keys without a word,
    which would hide a broken writer. Raises ``ValueError`` (``JSONDecodeError``
    is one) for invalid JSON and for duplicate keys.
    """
    return json.loads(text, object_pairs_hook=_reject_duplicate_keys)


def loads_fast(text: str | bytes) -> object:
    """Parse one JSON text quickly; for reading only, never for writing.

    Uses ``orjson``, which is several times faster than the standard parser
    on large raw records. Unlike ``loads_strict`` it does not reject repeated
    keys; the last one wins, as with ``json.loads``. Text that ``orjson``
    refuses (``NaN``, ``Infinity``, numbers beyond the float range, lone
    surrogates) is parsed again by the standard parser, so everything that
    ``json.loads`` accepts still loads. One difference remains: an integer
    beyond 64 bits is read by ``orjson`` as a float, not as an exact ``int``.
    Raises ``ValueError`` (``JSONDecodeError`` is one) for invalid JSON.
    """
    try:
        return orjson.loads(text)
    except orjson.JSONDecodeError:
        return json.loads(text)


class Fields:
    """The entries of one JSON object, read with type checks.

    Every getter marks its key as used. ``finish`` then rejects the object if
    it holds keys that no getter asked for, so a typo or a schema change on
    disk becomes an error instead of silently lost data.
    """

    def __init__(self, value: object) -> None:
        """Wrap a parsed JSON value that must be an object."""
        if not isinstance(value, dict):
            raise ValueError(f"expected a JSON object, got {type(value).__name__}")
        self._data: dict[str, object] = value
        self._used: set[str] = set()

    def _take(self, key: str) -> object:
        """Return the raw value under ``key`` and mark the key as used."""
        if key not in self._data:
            raise ValueError(f"missing key {key!r}")
        self._used.add(key)
        return self._data[key]

    def is_present(self, key: str) -> bool:
        """Return whether the object holds ``key``, without marking it as used."""
        return key in self._data

    def get_str(self, key: str) -> str:
        """Return the string stored under ``key``."""
        value = self._take(key)
        if not isinstance(value, str):
            raise ValueError(f"key {key!r} must be a string")
        return value

    def get_opt_str(self, key: str) -> str | None:
        """Return the string or ``null`` stored under ``key``."""
        value = self._take(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"key {key!r} must be a string or null")
        return value

    def get_opt_int(self, key: str) -> int | None:
        """Return the integer or ``null`` stored under ``key``."""
        value = self._take(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"key {key!r} must be an integer or null")
        return value

    def get_opt_bool(self, key: str) -> bool | None:
        """Return the boolean or ``null`` stored under ``key``."""
        value = self._take(key)
        if value is not None and not isinstance(value, bool):
            raise ValueError(f"key {key!r} must be a boolean or null")
        return value

    def get_opt_float(self, key: str) -> float | None:
        """Return the number or ``null`` stored under ``key`` as a float."""
        value = self._take(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"key {key!r} must be a number or null")
        return float(value)

    def get_int(self, key: str) -> int:
        """Return the integer stored under ``key``."""
        value = self.get_opt_int(key)
        if value is None:
            raise ValueError(f"key {key!r} must be an integer")
        return value

    def get_float(self, key: str) -> float:
        """Return the number stored under ``key`` as a float."""
        value = self.get_opt_float(key)
        if value is None:
            raise ValueError(f"key {key!r} must be a number")
        return value

    def get_bool(self, key: str) -> bool:
        """Return the boolean stored under ``key``."""
        value = self._take(key)
        if not isinstance(value, bool):
            raise ValueError(f"key {key!r} must be a boolean")
        return value

    def get_opt_str_tuple(self, key: str) -> tuple[str, ...] | None:
        """Return the list of strings or ``null`` stored under ``key``."""
        value = self._take(key)
        if value is None:
            return None
        return _as_str_tuple(key, value)

    def get_str_tuple(self, key: str) -> tuple[str, ...]:
        """Return the list of strings stored under ``key``."""
        return _as_str_tuple(key, self._take(key))

    def get_if_present[T, D](
        self, key: str, getter: Callable[[str], T], default: D
    ) -> T | D:
        """Return ``getter(key)``, or ``default`` if the key is absent."""
        if key not in self._data:
            return default
        return getter(key)

    def skip(self, *keys: str) -> None:
        """Mark keys as known without reading them, so ``finish`` accepts them."""
        self._used.update(keys)

    def get_enum[E: StrEnum](self, key: str, kind: type[E]) -> E:
        """Return the enum member whose value is stored under ``key``."""
        return kind(self.get_str(key))

    def get_object(self, key: str) -> Fields:
        """Return the nested object stored under ``key``."""
        return Fields(self._take(key))

    def get_opt_object(self, key: str) -> Fields | None:
        """Return the nested object or ``null`` stored under ``key``."""
        value = self._take(key)
        return None if value is None else Fields(value)

    def get_objects(self, key: str) -> tuple[Fields, ...]:
        """Return the list of nested objects stored under ``key``."""
        value = self._take(key)
        if not isinstance(value, list):
            raise ValueError(f"key {key!r} must be a list")
        return tuple(Fields(item) for item in value)

    def finish(self) -> None:
        """Reject the object if it holds keys that were never read."""
        unknown = sorted(set(self._data) - self._used)
        if unknown:
            raise ValueError(f"unknown keys {unknown}")


def _as_str_tuple(key: str, value: object) -> tuple[str, ...]:
    """Check that a JSON value is a list of strings and return it as a tuple."""
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"key {key!r} must be a list of strings")
    return tuple(item for item in value if isinstance(item, str))


def to_short_work_id(value: str) -> OpenAlexId:
    """Convert an OpenAlex id to the short form, ``W123``.

    The long URL form ``https://openalex.org/W123`` is shortened. Anything
    that is not ``W`` followed by ASCII digits only is rejected.
    """
    short = value.removeprefix(OPENALEX_URL_PREFIX)
    digits = short[1:]
    if not (short.startswith("W") and digits.isascii() and digits.isdigit()):
        raise ValueError(f"not an OpenAlex work id: {value!r}")
    return OpenAlexId(short)


def work_to_dict(work: Work) -> dict[str, object]:
    """Return the JSON-ready form of a work: its fields by name."""
    return dataclasses.asdict(work)


def work_from_fields(fields: Fields) -> Work:
    """Build a work from an object in the format of ``work_to_dict``.

    The identifier may be given in the long URL form; it is stored short.
    The bibliographic fields (``volume``, ``first_page``, ``last_page``,
    ``issn_l``) may be absent, so that files stored before they existed load.
    """
    work = Work(
        to_short_work_id(fields.get_str("work_id")),
        title=fields.get_opt_str("title"),
        authors=fields.get_opt_str_tuple("authors"),
        venue=fields.get_opt_str("venue"),
        year=fields.get_opt_int("year"),
        doi=fields.get_opt_str("doi"),
        arxiv_id=fields.get_opt_str("arxiv_id"),
        pubmed_id=fields.get_opt_str("pubmed_id"),
        pmc_id=fields.get_opt_str("pmc_id"),
        cited_by_count=fields.get_opt_int("cited_by_count"),
        volume=fields.get_if_present("volume", fields.get_opt_str, None),
        first_page=fields.get_if_present("first_page", fields.get_opt_str, None),
        last_page=fields.get_if_present("last_page", fields.get_opt_str, None),
        issn_l=fields.get_if_present("issn_l", fields.get_opt_str, None),
    )
    fields.finish()
    return work
