"""Tests of the code state that the tool manifests record."""

from __future__ import annotations

import subprocess
from pathlib import Path

from citematch.storage.fingerprint import get_code_state


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def test_code_state_reports_local_edits(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    _git(tmp_path, "add", "a.txt")
    _git(
        tmp_path,
        "-c", "user.name=t", "-c", "user.email=tester",
        "commit", "-q", "-m", "first",
    )  # fmt: skip
    clean = get_code_state(tmp_path)
    assert clean["dirty"] is False
    (tmp_path / "a.txt").write_text("two\n", encoding="utf-8")
    dirty = get_code_state(tmp_path)
    assert dirty["dirty"] is True
    assert dirty["commit"] == clean["commit"]
