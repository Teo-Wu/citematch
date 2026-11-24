"""Fingerprints of a run: the git commit, local edits and the hash of a file.

The tools record them in their manifests, so that a result can be traced to
the code and the input files that made it. This module holds these steps
once, for every tool and for the scoring code.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from citematch.core.contracts import ConfigError

_BLOCK_SIZE = 1 << 20


def get_sha256(path: Path) -> str:
    """Return the hex SHA-256 digest of the bytes of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(_BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def get_commit(root: Path) -> str:
    """Return the git commit that the checkout at ``root`` stands on.

    Raises
    ------
    ConfigError:
        If git cannot be run or ``root`` is no checkout.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
    except (OSError, subprocess.CalledProcessError) as error:
        raise ConfigError(f"cannot read the git commit: {error}") from error
    return result.stdout.strip()


def is_dirty(root: Path) -> bool:
    """Return whether the checkout at ``root`` has uncommitted changes.

    Changed, staged and untracked files that git does not ignore all count,
    because each of them can change what the code does.

    Raises
    ------
    ConfigError:
        If git cannot be run or ``root`` is no checkout.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
    except (OSError, subprocess.CalledProcessError) as error:
        raise ConfigError(f"cannot read the git status: {error}") from error
    return bool(result.stdout.strip())


def get_code_state(root: Path) -> dict[str, str | bool]:
    """Return the manifest entries ``commit`` and ``dirty`` of the checkout.

    ``dirty`` is true if the working tree differs from the commit, which
    ``commit`` alone would hide.
    """
    return {"commit": get_commit(root), "dirty": is_dirty(root)}
