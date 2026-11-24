"""Contract tests of the by-hand tool ``tools/dataset/PerturbStrings.py``.

The tool is loaded by path because nothing may import a tool by name. The
language model is a fake client; no test uses the network.
"""

import json
import re
import threading
from collections.abc import Mapping
from pathlib import Path

import pytest
from citematch.core.contracts import (
    ConfigError,
    EntryId,
    Extraction,
    ExtractionAnswer,
)
from citematch.linking.extract import CachingExtractionClient
from golden import load_script

tool = load_script("tools", "dataset/PerturbStrings")

TITLES = [
    "Quantum error correction with surface codes for large devices",
    "Maximum entropy formalism for the analytic continuation of Green functions",
    "Geometric engineering in toric theory and gauge factors of unified models",
    "Equilibrium states corresponding to targeted hyperuniform pair statistics",
    "Phase of the atomic polarization in high order harmonic generation",
    "Observation of two dimensional plasmons in a sheet of electrons",
    "Learning transferable visual models from natural language supervision",
    "Attention mechanisms for sequence transduction in large language models",
]
YEARS = ["2012", "1995", "2013", "2023", "1996", "1977", "2021", "2017"]
VENUE = "Physical Review Letters"


def _raw(i: int, k: int) -> str:
    # The article number differs per entry, so no two entries share a request.
    return (
        f"A. Archer, B. Brandt and C. Crane, {TITLES[i]}, "
        f"{VENUE} {10 + i}, 03{i}3{k}4 ({YEARS[i]})."
    )


def _extraction(entry_id: str, raw: str) -> Extraction | None:
    i = next((n for n in range(len(TITLES)) if TITLES[n] in raw), None)
    if i is None:
        return None
    return Extraction(
        EntryId(entry_id),
        title=TITLES[i],
        authors=("A. Archer", "B. Brandt", "C. Crane"),
        venue=VENUE,
        year=int(YEARS[i]),
    )


def _write_inputs(root: Path) -> tuple[list[Path], Path, Path]:
    """Write a silver-like input: eight papers with two entries each."""
    chunks: list[Path] = []
    labels: list[dict[str, object]] = []
    strata: list[dict[str, object]] = []
    for year in ("2023", "2024"):
        lines = []
        for i in range(8):
            if (i < 4) != (year == "2023"):
                continue
            bib = {}
            for k in range(2):
                key = f"k{i}{k}"
                bib[key] = {
                    "bib_entry_raw": _raw(i, k),
                    "contained_arXiv_ids": [],
                    "contained_links": [],
                    "ids": {"doi": ""},
                }
                entry_id = f"p{i}#{key}"
                work = {"scheme": "openalex", "value": f"W{i}"}
                labels.append({"entry_id": entry_id, "work_id": work})
                kind = "a" if i % 2 else "b"
                strata.append({"entry_id": entry_id, "class": kind})
            lines.append(json.dumps({"paper_id": f"p{i}", "bib_entries": bib}))
        chunk = root / "in" / year / "test.jsonl"
        chunk.parent.mkdir(parents=True)
        chunk.write_text("\n".join(lines) + "\n", encoding="utf-8")
        chunks.append(chunk)
    labels_path, strata_path = root / "labels.jsonl", root / "strata.jsonl"
    labels_path.write_text("".join(json.dumps(r) + "\n" for r in labels), "utf-8")
    strata_path.write_text("".join(json.dumps(r) + "\n" for r in strata), "utf-8")
    return chunks, labels_path, strata_path


class _FakeClient:
    """Rewrites the reference; adds a number for a marked entry."""

    def __init__(self) -> None:
        self.calls = 0
        # The tool calls the client from worker threads, and an unguarded
        # increment loses updates, which made the call count flaky.
        self._lock = threading.Lock()

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        with self._lock:
            self.calls += 1
        messages = body["messages"]
        assert isinstance(messages, list)
        raw = str(messages[1]["content"])
        text = raw.replace(", ", "; ")
        if "p3" in raw or TITLES[3] in raw:
            text += " 7777"
        return ExtractionAnswer(json.dumps({"reference": text}), "fake", "fp")


def _build(
    root: Path,
    name: str,
    mode: str = "fake",
    cache: Path | None = None,
    client: _FakeClient | None = None,
) -> dict[str, object]:
    chunks, labels, strata = _INPUTS
    out = root / name
    if mode == "none":
        settings = tool.Settings(entries=16, llm_mode=tool.LlmMode.NONE)
        wrapped = None
    else:
        fake = client or _FakeClient()
        inner = None if mode == "cache" else fake
        wrapped = CachingExtractionClient(cache or root / "llm", inner)
        llm = tool.LlmMode.CACHE_ONLY if mode == "cache" else tool.LlmMode.LIVE
        settings = tool.Settings(entries=16, llm_mode=llm, workers=2)
    manifest: dict[str, object] = tool.build_set(
        chunks, labels, strata, out, settings, _extraction, wrapped
    )
    return manifest


_INPUTS: tuple[list[Path], Path, Path]


@pytest.fixture(autouse=True)
def _inputs(tmp_path: Path) -> None:
    global _INPUTS  # noqa: PLW0603 (hands the paths to the tests of this module)
    _INPUTS = _write_inputs(tmp_path / "src")


def _rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x]


def _texts(out: Path, name: str) -> dict[str, str]:
    found: dict[str, str] = {}
    for chunk in sorted((out / name / "in").glob("*/*.jsonl")):
        for paper in _rows(chunk):
            bib = paper["bib_entries"]
            assert isinstance(bib, dict)
            for key, entry in bib.items():
                source = key.rsplit("~", 1)[0]
                found[f"{paper['paper_id']}#{source}"] = entry["bib_entry_raw"]
    return found


def test_output_is_deterministic(tmp_path: Path) -> None:
    # expects: equal inputs and seed give byte-identical files, whatever the run
    first = _build(tmp_path, "one", "fake")
    second = _build(tmp_path, "two", "fake")
    assert first["outputs_sha256"] == second["outputs_sha256"]
    assert first["variants"] == second["variants"]


def test_labels_are_unchanged_and_ids_are_unique(tmp_path: Path) -> None:
    # expects: every perturbed entry keeps the work of its source entry
    _build(tmp_path, "o", "fake")
    out = tmp_path / "o"
    source = {r["entry_id"]: r["work_id"] for r in _rows(_INPUTS[1])}
    seen: set[object] = set()
    for variant in out.iterdir():
        if not (variant / "gold").is_dir():
            continue
        for label in _rows(variant / "gold" / "labels.jsonl"):
            assert label["entry_id"] not in seen
            seen.add(label["entry_id"])
            origin = str(label["entry_id"]).rsplit("~", 1)[0]
            assert source[origin] == label["work_id"]
            rows = {r["entry_id"]: r for r in _rows(variant / "strata.jsonl")}
            assert label["entry_id"] in rows
        texts = _texts(out, variant.name)
        assert len(texts) == len(_rows(variant / "gold" / "labels.jsonl"))


def test_every_family_is_applied_and_changes_the_string(tmp_path: Path) -> None:
    # expects: each family and severity has entries, each differs from base
    manifest = _build(tmp_path, "o", "fake")
    out = tmp_path / "o"
    base = _texts(out, "base")
    variants = manifest["variants"]
    assert isinstance(variants, dict)
    for variant in (*tool.RULE_VARIANTS, *tool.RESTYLE_VARIANTS):
        assert variants[variant.name]["entries"] > 0, variant.name
        new = _texts(out, variant.name)
        for entry_id, text in new.items():
            assert text != base[entry_id], variant.name
    assert variants["base"]["entries"] == manifest["sampled_entries"]


def test_family_effects(tmp_path: Path) -> None:
    # expects: the year moves, the author block shrinks, the title is cut out
    _build(tmp_path, "o", "none")
    out = tmp_path / "o"
    base = _texts(out, "base")
    for entry_id, text in _texts(out, "year-1").items():
        raw = base[entry_id]
        a, b = re.findall(r"\((\d{4})\)", raw)[0], re.findall(r"\((\d{4})\)", text)[0]
        assert abs(int(a) - int(b)) == 1
    for text in _texts(out, "authors-2").values():
        assert text.startswith("A. Archer et al., ")
    for entry_id, text in _texts(out, "title_removed-1").items():
        raw = base[entry_id]
        assert not any(t in text for t in TITLES) and VENUE in text
        assert len(text) < len(raw)
    for text in _texts(out, "venue-1").values():
        assert "Phys. Rev. Lett." in text
    for text in _texts(out, "venue-2").values():
        assert VENUE not in text
    for entry_id, text in _texts(out, "title_truncated-2").items():
        raw = base[entry_id]
        assert len(text) < len(raw) and "Archer" in text


def test_no_llm_leaves_out_the_restyle_family(tmp_path: Path) -> None:
    # expects: without a model the restyle variants are absent
    manifest = _build(tmp_path, "o", "none")
    variants = manifest["variants"]
    assert isinstance(variants, dict)
    assert not [v for v in variants if v.startswith("restyle")]
    llm = manifest["llm"]
    assert isinstance(llm, dict) and llm["requests"] == 0


def test_restyle_uses_the_fake_client_and_skips_new_numbers(tmp_path: Path) -> None:
    # expects: one request per entry and severity; a rewrite with a new number is out
    client = _FakeClient()
    manifest = _build(tmp_path, "o", "fake", client=client)
    llm = manifest["llm"]
    assert isinstance(llm, dict)
    sampled = int(str(manifest["sampled_entries"]))
    assert client.calls == llm["fresh_requests"] == llm["requests"] == 2 * sampled
    variants = manifest["variants"]
    assert isinstance(variants, dict)
    skipped = variants["restyle-1"]["skipped"]
    assert skipped.get("restyle_adds_numbers", 0) > 0
    assert variants["restyle-1"]["entries"] + sum(skipped.values()) == sampled


def test_cache_only_replays_and_counts_a_miss(tmp_path: Path) -> None:
    # expects: a replay from the cache makes no request; an empty cache skips and counts
    cache = tmp_path / "shared"
    live = _build(tmp_path, "live", "fake", cache=cache)
    replay = _build(tmp_path, "replay", "cache", cache=cache)
    replayed = replay["llm"]
    assert isinstance(replayed, dict) and replayed["fresh_requests"] == 0
    assert replay["variants"] == live["variants"]
    assert replay["outputs_sha256"] == live["outputs_sha256"]
    empty = _build(tmp_path, "empty", "cache", cache=tmp_path / "nothing")
    variants = empty["variants"]
    assert isinstance(variants, dict)
    assert variants["restyle-1"]["entries"] == 0
    assert variants["restyle-1"]["skipped"]["llm_unavailable"] > 0


def test_sample_is_stratified_by_class(tmp_path: Path) -> None:
    # expects: both silver classes are in the subsample, each at most its size
    manifest = _build(tmp_path, "o", "none")
    per_class = manifest["sampled_per_class"]
    assert isinstance(per_class, dict)
    assert set(per_class) == {"a", "b"}
    assert sum(per_class.values()) == 16


def test_refuses_an_existing_manifest_and_bad_model_options(tmp_path: Path) -> None:
    # expects: a directory with a manifest is not reused; contradictory flags fail
    _build(tmp_path, "o", "none")
    with pytest.raises(ConfigError):
        _build(tmp_path, "o", "none")
    parser = tool.build_parser()
    base = ["--chunks", "c", "--labels", "l", "--strata", "s", "--out", "o"]
    for extra in (["--no-llm", "--cache-only"], [], ["--cache-only"]):
        args = parser.parse_args([*base, *extra])
        with pytest.raises(ConfigError):
            tool.make_client(args)
    ok = parser.parse_args([*base, "--no-llm"])
    assert tool.make_client(ok) == (tool.LlmMode.NONE, None)


def test_rules_without_extraction_find_quoted_title_and_year() -> None:
    # expects: the fallback locates a quoted title and the last year, nothing else
    raw = "H. Wang, “Equilibrium states of matter,” Soft Matter 19 (2023)."
    spans = tool.locate_spans(raw, None)
    assert spans.title is not None
    assert raw[slice(*spans.title)] == "Equilibrium states of matter"
    assert spans.year is not None and raw[slice(*spans.year)] == "2023"
    assert spans.venue is None and spans.first_surname is None


def test_parse_restyle_answer_scrubs_lone_surrogates() -> None:
    answer = ExtractionAnswer('{"reference": "a \\ud83d b"}', "fake", "fp")
    assert tool.parse_restyle_answer(answer) == "a � b"
