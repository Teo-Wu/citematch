"""Tests of the tool ``FabricateAbsent`` on a tiny real index and a fake model.

The tool is loaded by path because nothing may import a tool by name. The
model is a fake client behind the real answer cache, so no test touches the
network.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import pytest
from citematch.core.constants import FABRICATE_MODEL, FABRICATE_RETRY_SENTENCES
from citematch.core.contracts import (
    CheckError,
    EntryId,
    ExtractionAnswer,
    OpenAlexId,
    PermanentItemError,
    TantivyIndex,
    Work,
)
from citematch.core.text import get_content_words, get_jaccard
from citematch.evaluation.fabricate import (
    draw_identifiers,
    draw_pages,
    fabricated_work_from_fields,
)
from citematch.linking.extract import CachingExtractionClient
from citematch.storage.records import Fields
from golden import load_script
from linking_helpers import forbid_network, make_index

tool = load_script("tools", "dataset/FabricateAbsent")


def _work(n: int, title: str, author: str, **changes: object) -> Work:
    fields: dict[str, object] = {
        "title": title,
        "authors": (author,),
        "venue": "Physical Review B",
        "year": 2010,
    }
    fields.update(changes)
    return Work(OpenAlexId(f"W{n}"), **fields)  # type: ignore[arg-type]


SEED_B0 = "Magnetic order in frustrated spin chains"
SEED_B1_SECOND = "Phonon scattering in silicon nanowires heat transport"
SEED_B1_FALLBACK = "Electronic structure of layered cuprate superconductors"
WORKS = [
    _work(1, SEED_B0, "Anna Smith"),
    _work(2, SEED_B1_SECOND, "Eve Brown"),
    _work(3, SEED_B1_FALLBACK, "Finn Gray"),
    _work(4, "Optical lattices for cold atoms", "Gus Hall"),
    _work(
        10,
        "Quantum transport with graphene ribbons",
        "Bob Jones",
        volume="81",
        first_page="450",
        last_page="459",
        doi="10.1103/physrevb.81.450",
    ),
    _work(11, "Topological insulators surface states", "Carla Diaz", volume="12"),
    _work(12, "Dielectric response of thin oxide films", "A. Smith"),
]
TARGETS = [
    ("synth-0000#b0", "W1", "journal", "B0", "absent"),
    ("synth-0000#b1", "W2", "journal", "B1", "absent"),
    ("synth-0000#b2", "W3", "journal", "B1", "absent"),
    ("synth-0000#b3", "W4", "journal", "B0", "present"),
]
# The answers of the fake model per seed title and request (first, retry).
ANSWERS = {
    (SEED_B0, False): '{"title": "Strain engineering of graphene membranes"}',
    (SEED_B1_SECOND, False): json.dumps({"title": SEED_B1_SECOND}),
    (SEED_B1_SECOND, True): (
        '{"title": "Phonon scattering in silicon nanowires and thermal conductivity"}'
    ),
    (SEED_B1_FALLBACK, False): json.dumps({"title": SEED_B1_FALLBACK}),
    (SEED_B1_FALLBACK, True): "not json",
}


class FakeModel:
    """Answers from ``ANSWERS``; counts the requests."""

    def __init__(self, model: str = FABRICATE_MODEL) -> None:
        self.model = model
        self.calls = 0

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        self.calls += 1
        messages = body["messages"]
        assert isinstance(messages, list)
        system, seed = str(messages[0]["content"]), str(messages[1]["content"])
        retry = any(system.endswith(s) for s in FABRICATE_RETRY_SENTENCES.values())
        return ExtractionAnswer(ANSWERS[(seed, retry)], self.model, "fp")


@pytest.fixture()
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[TantivyIndex, Path]:
    forbid_network(monkeypatch)
    index = make_index(tmp_path, WORKS)
    targets = tmp_path / "targets"
    targets.mkdir()
    (targets / "targets.jsonl").write_text(
        "".join(
            json.dumps(
                {"entry_id": e, "work_id": w, "class": c, "bin": b, "presence": p}
            )
            + "\n"
            for e, w, c, b, p in TARGETS
        ),
        encoding="utf-8",
    )
    (targets / "pool.jsonl").write_text(
        "".join(
            json.dumps({"class": "journal", "work_id": w.work_id}) + "\n" for w in WORKS
        ),
        encoding="utf-8",
    )
    return index, targets


def _read(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _digest(out: Path) -> dict[str, str]:
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(out.iterdir())
    }


def test_three_paths_and_byte_identical_cache_rerun(
    setup: tuple[TantivyIndex, Path], tmp_path: Path
) -> None:
    # expects: first prompt, second prompt and fallback each fill one slot;
    # the cache-only rerun asks nobody and writes the same bytes
    index, targets = setup
    cache = tmp_path / "cache"
    model = FakeModel()
    client = CachingExtractionClient(cache, model)
    tool.run(tmp_path / "one", targets, index, "given", client)
    assert model.calls == 5
    tool.run(
        tmp_path / "two", targets, index, "given", CachingExtractionClient(cache, None)
    )
    assert _digest(tmp_path / "one") == _digest(tmp_path / "two")

    rows = {r["entry_id"]: r for r in _read(tmp_path / "one" / "fabricated.jsonl")}
    assert list(rows) == ["synth-0000#b0", "synth-0000#b1", "synth-0000#b2"]
    assert [rows[e]["path"] for e in rows] == [
        "first_prompt",
        "second_prompt",
        "fallback",
    ]
    for entry_id, row in rows.items():
        work = row["work"]
        assert isinstance(work, dict)
        fabricated = fabricated_work_from_fields(Fields(work))
        assert fabricated.work_id == f"fabricated:{entry_id}"
        assert row["donor_work"] not in {"W1", "W2", "W3", "W4"}
        closeness = row["closeness"]
        assert isinstance(closeness, float) and closeness < 0.8
    # The seed of the first slot is by Anna Smith, so W12 (A. Smith) is no donor.
    assert rows["synth-0000#b0"]["donor_work"] != "W12"
    attempts = rows["synth-0000#b1"]["attempts"]
    assert isinstance(attempts, list)
    assert attempts[0]["closeness"] == 1.0 and attempts[0]["neighbour"] == "W2"
    fallback = rows["synth-0000#b2"]["work"]
    assert isinstance(fallback, dict) and isinstance(fallback["title"], str)
    value = get_jaccard(
        get_content_words(SEED_B1_FALLBACK), get_content_words(fallback["title"])
    )
    assert 0.5 <= value < 0.8

    counts = json.loads((tmp_path / "one" / "counts.json").read_text("utf-8"))
    assert counts["paths"] == {"first_prompt": 1, "second_prompt": 1, "fallback": 1}
    assert counts["second_requests"] == 2
    manifest = json.loads((tmp_path / "one" / "manifest.json").read_text("utf-8"))
    assert manifest["model"] == FABRICATE_MODEL and manifest["slots"] == 3
    assert set(manifest["inputs"]) == {"targets.jsonl", "pool.jsonl"}


def test_cache_only_miss_and_finished_output_stop_the_run(
    setup: tuple[TantivyIndex, Path], tmp_path: Path
) -> None:
    # expects: an uncached answer without an endpoint is an error, and a
    # directory with a manifest is never overwritten
    index, targets = setup
    with pytest.raises(PermanentItemError):
        tool.run(
            tmp_path / "out",
            targets,
            index,
            "given",
            CachingExtractionClient(tmp_path / "cache", None),
        )
    client = CachingExtractionClient(tmp_path / "cache", FakeModel())
    tool.run(tmp_path / "done", targets, index, "given", client)
    with pytest.raises(CheckError):
        tool.run(tmp_path / "done", targets, index, "given", client)


def test_answers_of_another_model_are_refused(
    setup: tuple[TantivyIndex, Path], tmp_path: Path
) -> None:
    # expects: the service must not substitute another model
    index, targets = setup
    client = CachingExtractionClient(tmp_path / "cache", FakeModel("other/model"))
    with pytest.raises(CheckError):
        tool.run(tmp_path / "out", targets, index, "given", client)


def test_pages_and_identifiers_are_redrawn_while_the_index_has_them(
    tmp_path: Path,
) -> None:
    # expects: a draw that meets a work with the same volume, first page and
    # first-author surname is redrawn; a different author does not count
    seed = 42
    entry = EntryId("synth-0000#b0")
    donor = _work(10, "Donor", "Bob Jones", volume="81", first_page="450")
    first_draw = draw_pages(donor, entry, 0, seed)[0]
    assert first_draw is not None
    blocker = _work(20, "Other", "B. Jones", volume="81", first_page=first_draw)
    stranger = _work(21, "Other", "Zed Ray", volume="81", first_page=first_draw)
    index = make_index(tmp_path / "a", [donor, stranger])
    _, check = tool.draw_checked_pages(index, donor, entry, seed)
    assert (check.draws, check.same_volume_page, check.is_lookup_possible) == (
        1,
        1,
        True,
    )
    other_venue = _work(23, "Other", "B. Jones", volume="81", first_page=first_draw)
    other_venue = replace(other_venue, venue="Nature")
    index = make_index(tmp_path / "d", [donor, other_venue])
    _, check = tool.draw_checked_pages(index, donor, entry, seed)
    assert (check.draws, check.other_venue_same_author) == (1, 1)
    index = make_index(tmp_path / "b", [donor, blocker])
    pages, check = tool.draw_checked_pages(index, donor, entry, seed)
    assert check.draws == 2 and pages[0] != first_draw
    donor_with_doi = _work(13, "Donor", "Bob Jones", doi="10.1103/physrevb.81.450")
    taken = draw_identifiers(donor_with_doi, entry, 0, seed)[0]
    assert taken is not None
    index = make_index(
        tmp_path / "c", [donor_with_doi, _work(22, "Other", "Zed Ray", doi=taken)]
    )
    (doi, _), draws = tool.draw_checked_identifiers(index, donor_with_doi, entry, seed)
    assert draws == 2 and doi != taken
    no_volume = _work(11, "Donor", "Bob Jones", first_page="450")
    _, check = tool.draw_checked_pages(index, no_volume, entry, seed)
    assert not check.is_lookup_possible
