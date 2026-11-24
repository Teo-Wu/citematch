"""Tests for ``tools/dataset/SearchOpenAlex.py`` on a small fixture index."""

from __future__ import annotations

from pathlib import Path

import pytest
from citematch.core.constants import CORPUS_HASH_FILE
from citematch.core.contracts import CorpusHash, OpenAlexId, Work
from citematch.storage import index_store
from golden import load_script


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    works = [
        Work(
            OpenAlexId("W1"),
            title="Monte Carlo study of lattice gauge theory",
            authors=("Michael J. Creutz",),
            venue="Phys Rev D",
            year=1981,
            doi="10.1103/physrevd.23.1815",
            volume="23",
            first_page="1815",
            last_page="1823",
        ),
        Work(
            OpenAlexId("W2"),
            title="Monte Carlo methods for lattice models",
            authors=("Anna Smith",),
            year=1990,
        ),
    ]
    out = tmp_path / "index"
    index_store.build_index(works, CorpusHash("h1"), out)
    return out


def _run(index_dir: Path, *args: str) -> int:
    tool = load_script("tools", "dataset/SearchOpenAlex")
    return int(tool.main(["--index-dir", str(index_dir), *args]))


def test_search_filters_by_year_and_author(
    index_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(index_dir, "search", "monte carlo lattice", "--year", "1980") == 0
    out = capsys.readouterr().out
    assert "W1" in out and "W2" not in out
    assert _run(index_dir, "search", "monte carlo", "--author", "Smith") == 0
    out = capsys.readouterr().out
    assert "W2" in out and "W1" not in out


def test_biblio_work_and_doi(
    index_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(index_dir, "biblio", "--volume", "23", "--page", "1815") == 0
    assert "W1" in capsys.readouterr().out
    assert _run(index_dir, "work", "w2") == 0
    assert "Anna Smith" in capsys.readouterr().out
    assert _run(index_dir, "doi", "https://doi.org/10.1103/PhysRevD.23.1815") == 0
    assert "1815-1823" in capsys.readouterr().out


def test_nothing_found_gives_exit_code_one(index_dir: Path) -> None:
    assert _run(index_dir, "work", "W999") == 1
    assert (index_dir / CORPUS_HASH_FILE).is_file()


def test_the_index_directory_comes_from_the_argument_or_the_environment(
    index_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # expects: without --index-dir the tool reads CITEMATCH_INDEX_DIR, and with neither
    # it stops with a usage error
    monkeypatch.setenv("CITEMATCH_INDEX_DIR", str(index_dir))
    assert load_script("tools", "dataset/SearchOpenAlex").main(["work", "w2"]) == 0
    monkeypatch.delenv("CITEMATCH_INDEX_DIR")
    with pytest.raises(SystemExit) as stop:
        load_script("tools", "dataset/SearchOpenAlex").main(["work", "w2"])
    assert stop.value.code == 2
