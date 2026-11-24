"""Fabricate the cited works of the absent cases of the synthetic set.

This script is a by-hand tool and not a Snakemake rule. Every absent target
of ``SampleSyntheticTargets.py`` is a slot (its entry id, class and bin); its
target work is the seed T. For each slot the tool builds a work that does
not exist: the authors, the year, the venue and the volume of a donor work U
of the same class (another first author, a keyed choice among the pool works
that are no target), keyed new pages and identifiers in the shape of U's,
and a title that the language model writes from T's title as the title of a
different paper of the same field. The rules are in
``citematch.evaluation.fabricate``.

A title is kept only if its closeness to the whole index (the highest
content-word Jaccard with the exact-title and the BM25 candidates, T
included, see ``citematch.evaluation.closeness``) lands in the slot's bin
and stays below the near-identical edge. The first request uses
``FABRICATE_PROMPT``; a slot whose first title misses gets a second request
with the bin sentence of ``FABRICATE_RETRY_SENTENCES``; a slot whose second
title misses too gets up to ``FABRICATE_FALLBACK_ATTEMPTS`` keyed word
substitutions of T's title. A slot that none of them fills stops the run.

The pages are redrawn until no indexed work has the same venue, volume,
first page and first-author surname (as the bibliographic lookup of the
metadata step finds them, with the donor's year and with no year); works of
another venue with the same volume, page and surname are counted; the drawn DOI and
arXiv id must be unknown to the index.

Every answer of the model is cached in ``--cache`` (the answer cache of the
extraction step, keyed by the request body). With ``--endpoint`` a missing
answer is asked from the service, with the API key read only from the
environment variable ``SCADS_API_KEY``. Without it the cache alone is used
and a missing answer stops the run, so a rerun gives the same bytes.

Outputs below ``--out`` (the tool refuses a directory with a manifest):

- ``fabricated.jsonl``: one row per absent slot, in entry order: the seed
  and donor works, the path that made the title (``first_prompt``,
  ``second_prompt`` or ``fallback``), the closeness and nearest neighbour of
  the kept title, every attempt, the page check and the fabricated work.
- ``counts.json``: slots per path, overall and per class and bin.
- ``manifest.json``: seed, model, prompts, commit, corpus hash and the
  hashes of the inputs and outputs (written last).

Run it from the repository root (the language-model run)::

    SCADS_API_KEY=... CITEMATCH_INDEX_DIR=<index directory> \\
    uv run --frozen python tools/dataset/FabricateAbsent.py \\
        --targets runs/2026-11-08-synthetic/targets \\
        --cache runs/2026-11-08-synthetic/fabricated/llm-cache \\
        --out runs/2026-11-08-synthetic/fabricated \\
        --endpoint <service address>

and without ``--endpoint`` (and without the key) for a cache-only rerun.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from citematch.core.config import ExtractParams
from citematch.core.constants import (
    FABRICATE_DRAW_ATTEMPTS,
    FABRICATE_FALLBACK_ATTEMPTS,
    FABRICATE_MODEL,
    FABRICATE_PROMPT,
    FABRICATE_RETRY_SENTENCES,
    FABRICATE_WORK_PREFIX,
    GENERATE_SEED,
    PROMPT_VERSION,
    TYPE_SAMPLE_INDEX_DIR_ENV,
)
from citematch.core.contracts import (
    CheckError,
    EntryId,
    ExtractionClient,
    OpenAlexId,
    RecordFormatError,
    TantivyIndex,
    Work,
)
from citematch.core.text import (
    normalise_arxiv_id,
    normalise_biblio_token,
    normalise_doi,
    tokenise,
)
from citematch.evaluation.closeness import get_closeness, get_index_candidates
from citematch.evaluation.dataset_io import open_index
from citematch.evaluation.fabricate import (
    TitlePath,
    build_fabricated_work,
    build_title_body,
    draw_identifiers,
    draw_pages,
    get_surname_readings,
    get_vocabulary,
    is_in_bin,
    parse_title_answer,
    pick_donor_work,
    substitute_words,
    work_to_row,
)
from citematch.evaluation.synthetic import Target, get_entry_order
from citematch.linking.extract import CachingExtractionClient, make_http_client
from citematch.storage import index_store
from citematch.storage.fingerprint import get_code_state, get_sha256
from citematch.storage.jsonl import open_atomic_text, read_records

ROOT = Path(__file__).resolve().parents[2]
_OUTPUTS = ("fabricated.jsonl", "counts.json")


@dataclass(frozen=True)
class Slot:
    """One absent slot: its target and the seed work T from the index."""

    target: Target
    seed: Work


@dataclass(frozen=True)
class Attempt:
    """One candidate title of a slot and its closeness to the index.

    ``title`` is ``None`` if the answer was unusable; then ``closeness`` and
    ``neighbour`` are ``None`` and the attempt is not in the bin.
    """

    path: TitlePath
    title: str | None
    closeness: float | None
    neighbour: OpenAlexId | None
    is_in_bin: bool

    def to_row(self) -> dict[str, object]:
        """Return the JSON form of the attempt."""
        return {
            "path": self.path.value,
            "title": self.title,
            "closeness": self.closeness,
            "neighbour": self.neighbour,
            "in_bin": self.is_in_bin,
        }


@dataclass(frozen=True)
class PageCheck:
    """The page draws of a slot and what the index holds at the kept pages.

    ``same_volume_page`` counts the indexed works with the kept volume and
    first page (any venue and author, as the lookup returns them), and
    ``other_venue_same_author`` those of them whose first author shares a
    surname reading with the donor's; all of these have another venue. Both
    counts are 0 if the work has no volume or no first page, because then
    no bibliographic lookup is possible.
    """

    draws: int
    same_volume_page: int
    other_venue_same_author: int
    is_lookup_possible: bool


@dataclass(frozen=True)
class Fabricated:
    """The fabricated work of one slot and how it was made."""

    slot: Slot
    donor: Work
    work: Work
    attempts: tuple[Attempt, ...]
    pages: PageCheck
    identifier_draws: int

    def get_kept(self) -> Attempt:
        """Return the attempt whose title the work carries (the last one)."""
        return self.attempts[-1]

    def to_row(self) -> dict[str, object]:
        """Return the line of ``fabricated.jsonl``."""
        target, kept = self.slot.target, self.get_kept()
        return {
            "entry_id": target.entry_id,
            "class": target.target_class,
            "bin": target.closeness_bin,
            "seed_work": self.slot.seed.work_id,
            "donor_work": self.donor.work_id,
            "path": kept.path.value,
            "closeness": kept.closeness,
            "neighbour": kept.neighbour,
            "attempts": [a.to_row() for a in self.attempts],
            "page_check": {
                "draws": self.pages.draws,
                "lookup_possible": self.pages.is_lookup_possible,
                "same_volume_page": self.pages.same_volume_page,
                "same_venue_volume_page_first_author": 0,
                "other_venue_same_first_author": self.pages.other_venue_same_author,
            },
            "identifier_draws": self.identifier_draws,
            "work": work_to_row(self.work),
        }


def read_targets(path: Path) -> list[Target]:
    """Read the targets in entry order.

    Raises
    ------
    CheckError:
        If a line is invalid or an entry id repeats.
    """
    try:
        targets = read_records(path, Target.from_fields)
    except RecordFormatError as error:
        raise CheckError(str(error)) from error
    if len({t.entry_id for t in targets}) != len(targets):
        raise CheckError(f"{path} repeats an entry id")
    return sorted(targets, key=lambda t: get_entry_order(t.entry_id))


def read_pool(path: Path, excluded: set[OpenAlexId]) -> dict[str, list[OpenAlexId]]:
    """Read the measured pool per class, without the excluded works.

    Raises
    ------
    CheckError:
        If a line has no string class or work id.
    """
    by_class: dict[str, list[OpenAlexId]] = defaultdict(list)
    try:
        rows = read_records(
            path, lambda f: (f.get_str("class"), f.get_str("work_id"))
        )
    except RecordFormatError as error:
        raise CheckError(str(error)) from error
    for name, work_id in rows:
        if OpenAlexId(work_id) not in excluded:
            by_class[name].append(OpenAlexId(work_id))
    return {name: sorted(ids) for name, ids in sorted(by_class.items())}


def get_index_work(index: TantivyIndex, work_id: OpenAlexId) -> Work:
    """Return a work of the index, or raise if the index lacks it.

    Raises
    ------
    CheckError:
        If the index does not contain the work.
    """
    work = index_store.find_by_work_id(index, work_id)
    if work is None:
        raise CheckError(f"work {work_id} is not in the index")
    return work


def measure_title(
    index: TantivyIndex, path: TitlePath, title: str | None, slot: Slot
) -> Attempt:
    """Measure a candidate title against the whole index.

    The fabricated work is in no version set, so every candidate counts, the
    seed T included; a paraphrase of T is therefore near-identical to T.
    """
    if title is None:
        return Attempt(path, None, None, None, False)
    probe = Work(work_id=OpenAlexId(f"{FABRICATE_WORK_PREFIX}probe"), title=title)
    candidates = get_index_candidates(index, probe)
    closeness = get_closeness(probe, candidates.values(), {})
    neighbour = None if closeness.neighbour is None else closeness.neighbour.work_id
    fits = is_in_bin(closeness.value, slot.target.closeness_bin)
    return Attempt(path, title, round(closeness.value, 4), neighbour, fits)


def ask_titles(
    client: ExtractionClient,
    bodies: Sequence[Mapping[str, object]],
    model: str,
    workers: int,
) -> list[str | None]:
    """Ask the model (or the cache) for every body; return the parsed titles.

    The requests run in a thread pool of ``workers`` threads, because they
    wait on the network; the answers come back in the order of the bodies.

    Raises
    ------
    CheckError:
        If an answer comes from another model than the requested one.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(pool.map(client.complete, bodies))
    for answer in answers:
        if answer.model != model:
            raise CheckError(f"an answer comes from {answer.model}, not {model}")
    return [parse_title_answer(answer.text) for answer in answers]


def find_titles(
    index: TantivyIndex,
    slots: Sequence[Slot],
    client: ExtractionClient,
    model: str,
    vocabularies: Mapping[str, Sequence[str]],
    seed: int,
    workers: int,
) -> list[tuple[Attempt, ...]]:
    """Find a title in the slot's bin for every slot; return all attempts.

    The first requests of all slots go out together, then the second
    requests of the slots whose first title missed, then the fallback runs
    slot by slot. The last attempt of each slot is the one in the bin.

    Raises
    ------
    CheckError:
        If a slot is still empty after the fallback.
    """
    attempts: list[list[Attempt]] = [[] for _ in slots]
    for retry in (False, True):
        open_slots = [
            i
            for i, tried in enumerate(attempts)
            if not tried or not tried[-1].is_in_bin
        ]
        bodies = [
            build_title_body(
                model,
                _get_seed_title(slots[i]),
                slots[i].target.closeness_bin if retry else None,
            )
            for i in open_slots
        ]
        path = TitlePath.SECOND_PROMPT if retry else TitlePath.FIRST_PROMPT
        titles = ask_titles(client, bodies, model, workers)
        for i, title in zip(open_slots, titles, strict=True):
            attempts[i].append(measure_title(index, path, title, slots[i]))
    for slot, tried in zip(slots, attempts, strict=True):
        if tried[-1].is_in_bin:
            continue
        target = slot.target
        for attempt in range(FABRICATE_FALLBACK_ATTEMPTS):
            title = substitute_words(
                _get_seed_title(slot),
                target.closeness_bin,
                vocabularies[target.target_class],
                target.entry_id,
                attempt,
                seed,
            )
            tried.append(measure_title(index, TitlePath.FALLBACK, title, slot))
            if tried[-1].is_in_bin:
                break
        else:
            raise CheckError(f"no title in bin {target.closeness_bin} for {target}")
    return [tuple(tried) for tried in attempts]


def _get_seed_title(slot: Slot) -> str:
    """Return the title of the seed work, which every target has."""
    if not slot.seed.title:
        raise CheckError(f"the seed {slot.seed.work_id} has no title")
    return slot.seed.title


def draw_checked_pages(
    index: TantivyIndex, donor: Work, entry_id: EntryId, seed: int
) -> tuple[tuple[str | None, str | None], PageCheck]:
    """Draw pages until no indexed work of the venue has them and the author.

    A draw is redrawn while the index holds a work with the donor's volume,
    the drawn first page, the donor's venue (folded words) and a first
    author who shares a surname reading with the donor's first author. The
    works are those of the bibliographic lookup of the metadata step, with
    the donor's year and with no year. Works of other venues that have the
    volume, the page and the surname are counted, not avoided.

    Raises
    ------
    CheckError:
        If every draw meets such a work.
    """
    cited = get_surname_readings(donor.authors[0]) if donor.authors else frozenset()
    volume = normalise_biblio_token(donor.volume or "")
    venue = _get_venue_key(donor)
    for attempt in range(FABRICATE_DRAW_ATTEMPTS):
        pages = draw_pages(donor, entry_id, attempt, seed)
        first = normalise_biblio_token(pages[0] or "")
        if not volume or not first:
            return pages, PageCheck(attempt + 1, 0, 0, False)
        hits = {
            hit.work_id: hit
            for year in (donor.year, None)
            for hit in index_store.find_by_biblio(index, volume, first, year)
        }
        same_author = [
            hit
            for hit in hits.values()
            if hit.authors and cited & get_surname_readings(hit.authors[0])
        ]
        if not any(_get_venue_key(hit) == venue for hit in same_author):
            check = PageCheck(attempt + 1, len(hits), len(same_author), True)
            return pages, check
    raise CheckError(f"every page draw of {entry_id} meets an indexed work")


def _get_venue_key(work: Work) -> str:
    """Return the folded words of the venue of a work, joined by spaces."""
    return " ".join(tokenise(work.venue or ""))


def draw_checked_identifiers(
    index: TantivyIndex, donor: Work, entry_id: EntryId, seed: int
) -> tuple[tuple[str | None, str | None], int]:
    """Draw a DOI and an arXiv id until the index knows neither of them.

    Returns the identifiers and the number of draws.

    Raises
    ------
    CheckError:
        If every draw meets an indexed identifier.
    """
    for attempt in range(FABRICATE_DRAW_ATTEMPTS):
        doi, arxiv_id = draw_identifiers(donor, entry_id, attempt, seed)
        identifiers = (
            doi and normalise_doi(doi),
            arxiv_id and normalise_arxiv_id(arxiv_id),
        )
        if not any(
            identifier and index_store.find_all_by_identifier(index, identifier)
            for identifier in identifiers
        ):
            return (doi, arxiv_id), attempt + 1
    raise CheckError(f"every identifier draw of {entry_id} meets an indexed work")


def fabricate(
    index: TantivyIndex,
    targets: Sequence[Target],
    pools: Mapping[str, Sequence[Work]],
    client: ExtractionClient,
    model: str,
    seed: int,
    workers: int,
) -> list[Fabricated]:
    """Fabricate the work of every absent target, in entry order.

    Parameters
    ----------
    index:
        The local index, for the seeds, the closeness and the checks.
    targets:
        All targets; only the absent ones are slots.
    pools:
        The donor candidates per class (pool works that are no target).
    client:
        The cached model client.
    model:
        The model name of every request.
    seed:
        The seed of every keyed choice.
    workers:
        The threads that send requests at the same time.

    Raises
    ------
    CheckError:
        If a slot cannot be filled or a check fails.
    """
    slots = [
        Slot(target, get_index_work(index, target.work_id))
        for target in targets
        if not target.is_present
    ]
    vocabularies = {
        name: get_vocabulary(w.title for w in works if w.title)
        for name, works in pools.items()
    }
    all_attempts = find_titles(index, slots, client, model, vocabularies, seed, workers)
    rows = []
    for slot, attempts in zip(slots, all_attempts, strict=True):
        entry_id = slot.target.entry_id
        try:
            donor = pick_donor_work(
                entry_id, slot.seed, pools[slot.target.target_class], seed
            )
        except (KeyError, ValueError) as error:
            raise CheckError(f"no donor work for {entry_id}: {error}") from error
        pages, check = draw_checked_pages(index, donor, entry_id, seed)
        title = attempts[-1].title
        assert title is not None, "a kept attempt has a title"
        identifiers, identifier_draws = draw_checked_identifiers(
            index, donor, entry_id, seed
        )
        work = build_fabricated_work(entry_id, title, donor, pages, identifiers)
        rows.append(Fabricated(slot, donor, work, attempts, check, identifier_draws))
    return rows


def get_counts(rows: Sequence[Fabricated]) -> dict[str, object]:
    """Return the slots per path, overall and per class and bin."""
    overall = Counter(row.get_kept().path.value for row in rows)
    nested: dict[str, dict[str, dict[str, int]]] = {}
    for row in rows:
        target = row.slot.target
        cell = nested.setdefault(target.target_class, {}).setdefault(
            target.closeness_bin, {}
        )
        path = row.get_kept().path.value
        cell[path] = cell.get(path, 0) + 1
    return {
        "slots": len(rows),
        "paths": {path.value: overall.get(path.value, 0) for path in TitlePath},
        "second_requests": sum(
            1
            for row in rows
            if any(a.path is TitlePath.SECOND_PROMPT for a in row.attempts)
        ),
        "page_lookups_possible": sum(1 for r in rows if r.pages.is_lookup_possible),
        "page_redraws": sum(r.pages.draws - 1 for r in rows),
        "pages_shared_with_same_author_other_venue": sum(
            1 for r in rows if r.pages.other_venue_same_author
        ),
        "identifier_redraws": sum(r.identifier_draws - 1 for r in rows),
        "by_class_and_bin": {
            name: dict(sorted(bins.items())) for name, bins in sorted(nested.items())
        },
    }


def build_client(
    cache_dir: Path, model: str, endpoint: str | None, workers: int
) -> CachingExtractionClient:
    """Wrap the real client (only with an endpoint) in the answer cache.

    Raises
    ------
    ConfigError:
        If an endpoint is given but is no https address or the key variable
        is not set.
    """
    inner = None
    if endpoint is not None:
        params = ExtractParams(
            prompt_version=PROMPT_VERSION,
            model=model,
            cache_dir=cache_dir,
            endpoint=endpoint,
            workers=workers,
        )
        inner = make_http_client(params)
    return CachingExtractionClient(cache_dir, inner)


def write_outputs(
    out: Path,
    rows: Sequence[Fabricated],
    inputs: Mapping[str, Path],
    model: str,
    seed: int,
    corpus_hash: str,
) -> None:
    """Write the rows, the counts and, last, the manifest."""
    out.mkdir(parents=True, exist_ok=True)
    with open_atomic_text(out / "fabricated.jsonl") as stream:
        for row in rows:
            stream.write(json.dumps(row.to_row(), ensure_ascii=False) + "\n")
    counts = get_counts(rows)
    with open_atomic_text(out / "counts.json") as stream:
        stream.write(json.dumps(counts, indent=2) + "\n")
    manifest = {
        **get_code_state(ROOT),
        "seed": seed,
        "model": model,
        "prompt": FABRICATE_PROMPT,
        "retry_sentences": FABRICATE_RETRY_SENTENCES,
        "corpus_hash": corpus_hash,
        "inputs": {name: get_sha256(path) for name, path in inputs.items()},
        "outputs": {name: get_sha256(out / name) for name in _OUTPUTS},
        "slots": len(rows),
    }
    with open_atomic_text(out / "manifest.json") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(rows)} fabricated works written to {out}", file=sys.stderr)


def run(
    out: Path,
    targets_dir: Path,
    index: TantivyIndex,
    corpus_hash: str,
    client: ExtractionClient,
    model: str = FABRICATE_MODEL,
    seed: int = GENERATE_SEED,
    workers: int = 8,
) -> None:
    """Fabricate the absent works of ``targets_dir`` into ``out``.

    ``targets_dir`` holds ``targets.jsonl`` and ``pool.jsonl``; the donor
    candidates are the pool works that are no target.

    Raises
    ------
    CheckError:
        If ``out`` already holds a manifest, an input is inconsistent or a
        slot cannot be filled.
    """
    if (out / "manifest.json").exists():
        raise CheckError(f"{out} already holds a manifest")
    targets_path = targets_dir / "targets.jsonl"
    pool_path = targets_dir / "pool.jsonl"
    targets = read_targets(targets_path)
    pool_ids = read_pool(pool_path, {t.work_id for t in targets})
    pools = {
        name: [get_index_work(index, work_id) for work_id in ids]
        for name, ids in pool_ids.items()
    }
    rows = fabricate(index, targets, pools, client, model, seed, workers)
    inputs = {"targets.jsonl": targets_path, "pool.jsonl": pool_path}
    write_outputs(out, rows, inputs, model, seed, corpus_hash)


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser of the tool."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--targets", type=Path, required=True, help="targets directory")
    parser.add_argument(
        "--out", "--out-dir", type=Path, required=True, help="output directory"
    )
    parser.add_argument("--cache", type=Path, required=True, help="answer cache")
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument(
        "--endpoint",
        default=None,
        help="model service address; without it only the cache is used",
    )
    parser.add_argument("--model", default=FABRICATE_MODEL)
    parser.add_argument("--seed", type=int, default=GENERATE_SEED)
    parser.add_argument("--workers", type=int, default=8)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and fabricate the absent works."""
    parser = build_parser()
    args = parser.parse_args(argv)
    index_dir = args.index_dir
    if index_dir is None:
        env_value = os.environ.get(TYPE_SAMPLE_INDEX_DIR_ENV, "").strip()
        if not env_value:
            parser.error(f"give --index-dir or set {TYPE_SAMPLE_INDEX_DIR_ENV}")
        index_dir = Path(env_value)
    index, corpus_hash = open_index(index_dir)
    client = build_client(args.cache, args.model, args.endpoint, args.workers)
    run(
        args.out,
        args.targets,
        index,
        corpus_hash,
        client,
        args.model,
        args.seed,
        args.workers,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
