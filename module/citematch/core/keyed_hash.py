"""Seeded BLAKE2b keyed hashes, the one source of every keyed choice.

A keyed choice orders or draws items by a hash of the run seed, a purpose and
the item, so a fixed seed gives the same result on every machine and run,
whatever the order of the input.
"""

from __future__ import annotations

import hashlib

_SEPARATOR = "\x1f"
_KEY_RANGE = 2**64


def get_key(seed: int, purpose: str, item_id: str) -> int:
    """Return the keyed 64-bit hash of an item for one purpose.

    The key is the BLAKE2b digest of the seed, the purpose and the item id,
    read as an unsigned big-endian integer. It is stable across processes,
    machines and Python versions, which the built-in ``hash`` is not.

    Raises
    ------
    ValueError:
        If the purpose contains the separator character.
    """
    if _SEPARATOR in purpose:
        raise ValueError(f"purpose must not contain {_SEPARATOR!r}: {purpose!r}")
    text = _SEPARATOR.join((str(seed), purpose, item_id))
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def get_unit(seed: int, purpose: str, item_id: str) -> float:
    """Return the keyed hash of an item as a number in ``[0, 1)``."""
    return get_key(seed, purpose, item_id) / _KEY_RANGE


def get_hash_key(seed: int, purpose: str, item: str) -> str:
    """Return the keyed BLAKE2b order key of an item for one purpose.

    Unlike ``get_key`` the key is a 128-bit hex string, which orders items as
    text.

    Raises
    ------
    ValueError:
        If the purpose contains the separator character.
    """
    if _SEPARATOR in purpose:
        raise ValueError(f"purpose must not contain the separator: {purpose!r}")
    text = f"{seed}{_SEPARATOR}{purpose}{_SEPARATOR}{item}".encode()
    return hashlib.blake2b(text, digest_size=16).hexdigest()
