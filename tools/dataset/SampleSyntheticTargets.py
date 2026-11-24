"""Select the targets of the synthetic set by near-neighbour closeness.

This script is a by-hand tool and not a Snakemake rule. It reads the type
sample (``selected/<class>.jsonl`` of ``FetchTypeSample.py``) and measures,
for every sampled work, how close the nearest other corpus work comes:

1. The near neighbours are the works with the exact title key of the target
   plus the best ``CLOSENESS_BM25_LIMIT`` BM25 hits for its title.
2. The version set holds the target, its identifier twins (shared DOI or
   arXiv id, found in the whole index) and its duplicate records among the
   neighbours (overlapping author set, close years, nearly identical title),
   closed transitively (``evaluation/closeness.py``).
3. The closeness is the highest content-word Jaccard of the target title
   with a neighbour outside the version set; it gives the bin B0 to B3.
   The version set also takes neighbours whose DOI extends a member DOI, and
   it treats an author set that is empty, without a Latin letter or made of
   organisations only as unknown, which does not separate two records with a
   title of at least three content words.

Every class then draws equal numbers per selected bin (the class target split
by ``get_bin_quotas`` over ``SYNTH_TARGET_BINS``, which holds B0 and B1 only:
a near-identical look-alike in B2 or B3 is often the same work) by a keyed hash
with seed 42. A bin with too few works yields all it has and passes the gap on
to the next lower selected bin, so the class total holds
(``get_filled_quotas``). Within every class
and bin, a keyed half is present and the other half absent. Every selected
target gets an entry id.

Output (``--out``): ``pool.jsonl`` (every measured work), ``targets.jsonl`` and
``shares.json`` (bin shares per class in the pool and in
the selection, and per class and selected bin the quota, the works available
and drawn). The index is opened read-only from ``--index-dir`` or
``CITEMATCH_INDEX_DIR``; it is needed only while ``pool.jsonl`` lacks some
sampled works, so a rerun over a complete pool repeats the selection without
it. Nothing touches the network. Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from citematch.core.constants import (
    CORPUS_HASH_FILE,
    HASH_KEY,
    SYNTH_ENTRIES_PER_PAPER,
    SYNTH_PAPER_PREFIX,
    SYNTH_POOL_META_FILE,
    SYNTH_TARGET_BINS,
    SYNTH_TARGET_PURPOSE_BIN,
    SYNTH_TARGET_PURPOSE_ENTRY,
    SYNTH_TARGET_PURPOSE_PRESENCE,
    SYNTH_TARGET_SEED,
    TYPE_SAMPLE_INDEX_DIR_ENV,
    TYPE_SAMPLE_TARGETS,
)
from citematch.core.contracts import (
    CheckError,
    OpenAlexId,
    TantivyIndex,
    Work,
    make_entry_id,
)
from citematch.core.text import get_content_words
from citematch.evaluation.closeness import (
    ClosenessBin,
    choose_keyed,
    get_bin_quotas,
    get_closeness,
    get_filled_quotas,
    get_index_candidates,
    get_version_set,
    split_present_absent,
)
from citematch.evaluation.dataset_io import open_index, write_jsonl
from citematch.storage import index_store
from citematch.storage.fingerprint import get_code_state, get_sha256
from citematch.storage.jsonl import open_atomic_text

ROOT = Path(__file__).parents[2]
MANIFEST_NAME = "manifest.json"


@dataclass(frozen=True)
class PoolRow:
    """The closeness measurement of one sampled work."""

    work_id: OpenAlexId
    sample_class: str
    closeness: float
    closeness_bin: ClosenessBin
    neighbour: OpenAlexId | None
    version_set: tuple[OpenAlexId, ...]
    candidates: int
    has_title_words: bool

    def to_json(self) -> dict[str, object]:
        """Return the row as a JSON object."""
        return {
            "work_id": self.work_id,
            "class": self.sample_class,
            "closeness": round(self.closeness, 4),
            "bin": str(self.closeness_bin),
            "neighbour": self.neighbour,
            "version_set": list(self.version_set),
            "candidates": self.candidates,
            "has_title_words": self.has_title_words,
        }

    @classmethod
    def from_json(cls, data: dict[str, object]) -> PoolRow:
        """Rebuild a row from its JSON object."""
        neighbour = data["neighbour"]
        version_set = data["version_set"]
        if not isinstance(version_set, list):
            raise CheckError(f"pool row has no version set list: {data!r}")
        return cls(
            OpenAlexId(str(data["work_id"])),
            str(data["class"]),
            float(str(data["closeness"])),
            ClosenessBin(str(data["bin"])),
            None if neighbour is None else OpenAlexId(str(neighbour)),
            tuple(OpenAlexId(str(v)) for v in version_set),
            int(str(data["candidates"])),
            data["has_title_words"] is True,
        )


def read_sample(sample_dir: Path) -> list[tuple[str, OpenAlexId]]:
    """Return the class and work id of every sampled work, class by class."""
    rows: list[tuple[str, OpenAlexId]] = []
    for sample_class in TYPE_SAMPLE_TARGETS:
        path = sample_dir / "selected" / f"{sample_class}.jsonl"
        with path.open(encoding="utf-8") as handle:
            rows.extend(
                (sample_class, OpenAlexId(json.loads(line)["work_id"]))
                for line in handle
            )
    return rows


def get_work(index: TantivyIndex, work_id: OpenAlexId) -> Work:
    """Return a work of the index, or raise if the index lacks it.

    Raises
    ------
    CheckError:
        If the index does not contain the work.
    """
    work = index_store.find_by_work_id(index, work_id)
    if work is None:
        raise CheckError(f"work {work_id} of the type sample is not in the index")
    return work


def get_index_version_set(
    index: TantivyIndex, target: Work, candidates: dict[OpenAlexId, Work]
) -> dict[OpenAlexId, Work]:
    """Return the version set of a target, looking identifiers up in the index."""

    def lookup(identifier: str) -> tuple[Work, ...]:
        return index_store.find_all_by_identifier(index, identifier)

    return get_version_set(target, candidates.values(), lookup)


def measure(index: TantivyIndex, sample_class: str, work_id: OpenAlexId) -> PoolRow:
    """Measure the closeness of one sampled work against the index."""
    target = get_work(index, work_id)
    neighbours = get_index_candidates(index, target)
    version_set = get_index_version_set(index, target, neighbours)
    closeness = get_closeness(target, neighbours.values(), version_set)
    return PoolRow(
        work_id,
        sample_class,
        closeness.value,
        closeness.closeness_bin,
        None if closeness.neighbour is None else closeness.neighbour.work_id,
        tuple(version_set),
        len(neighbours),
        bool(get_content_words(target.title)),
    )


# The index of a worker process, opened once by ``open_worker_index``.
_WORKER_INDEX: list[TantivyIndex] = []


def open_worker_index(index_dir: Path) -> None:
    """Open the index once in a worker process."""
    _WORKER_INDEX.append(open_index(index_dir)[0])


def measure_in_worker(item: tuple[str, OpenAlexId]) -> PoolRow:
    """Measure one sampled work with the index of this worker process."""
    return measure(_WORKER_INDEX[0], item[0], item[1])


def read_pool(path: Path) -> dict[OpenAlexId, PoolRow]:
    """Return the rows of a pool file by work id, or none if it does not exist.

    Raises
    ------
    CheckError:
        If a line is no complete JSON row, as after an interrupted write.
    """
    done: dict[OpenAlexId, PoolRow] = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            try:
                row = PoolRow.from_json(json.loads(line))
            except (json.JSONDecodeError, KeyError) as error:
                raise CheckError(
                    f"{path} line {number} is cut off or damaged ({error!r}); "
                    "an interrupted run probably wrote it. Delete that line "
                    "and every line after it, then run again."
                ) from error
            done[row.work_id] = row
    return done


def get_pool_meta(
    index_dir: Path | None, sample: Sequence[tuple[str, OpenAlexId]]
) -> dict[str, str | None]:
    """Return the sample hash and the index hash that a pool is measured with.

    The index hash is ``None`` if no index directory is given.
    """
    text = "".join(f"{sample_class} {work_id}\n" for sample_class, work_id in sample)
    corpus_hash = None
    if index_dir is not None:
        stamp = json.loads((index_dir / CORPUS_HASH_FILE).read_text(encoding="utf-8"))
        corpus_hash = str(stamp[HASH_KEY])
    return {
        "sample_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "index_corpus_hash": corpus_hash,
    }


def check_pool_meta(
    path: Path, meta_path: Path, meta: dict[str, str | None], has_rows: bool
) -> None:
    """Refuse to extend a pool that another sample or index measured.

    A pool with rows but without a sidecar cannot be checked and is refused.

    Raises
    ------
    CheckError:
        If the sidecar differs from ``meta``, or is missing for a used pool.
    """
    if not meta_path.exists():
        if has_rows:
            raise CheckError(
                f"{path} has rows but no {meta_path.name}, so the sample and "
                "index that measured it are unknown; move the pool away and "
                "measure again"
            )
        return
    stored = json.loads(meta_path.read_text(encoding="utf-8"))
    for key, value in meta.items():
        if value is not None and stored.get(key) != value:
            raise CheckError(
                f"{path} was measured with another {key} "
                f"({stored.get(key)} instead of {value}); move the pool away "
                "and measure again"
            )


def write_json_atomic(path: Path, value: object) -> None:
    """Write a value as indented JSON with sorted keys, atomically."""
    with open_atomic_text(path) as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True) + "\n")


def build_pool(
    index_dir: Path | None,
    sample: Sequence[tuple[str, OpenAlexId]],
    path: Path,
    workers: int,
) -> list[PoolRow]:
    """Measure every sampled work, reusing the rows already in ``path``.

    The works are measured in ``workers`` processes, each with its own
    read-only handle of the index. Rows are appended to ``path`` as they
    are measured, so an interrupted run resumes where it stopped; the
    returned rows follow the order of the sample. Works without a content
    word in their title are measured too; they are left out later.

    Raises
    ------
    CheckError:
        If some works still need measuring but no index directory is given,
        if ``path`` ends in a cut-off line, or if the pool was measured with
        another sample or index than the current ones.
    """
    meta_path = path.with_name(SYNTH_POOL_META_FILE)
    meta = get_pool_meta(index_dir, sample)
    done = read_pool(path)
    pending = [item for item in sample if item[1] not in done]
    if not pending:
        return [done[work_id] for _sample_class, work_id in sample]
    if index_dir is None:
        raise CheckError(f"{len(pending)} works need measuring; give the index")
    check_pool_meta(path, meta_path, meta, has_rows=bool(done))
    if not meta_path.exists():
        write_json_atomic(meta_path, meta)
    with (
        path.open("a", encoding="utf-8") as handle,
        ProcessPoolExecutor(
            workers, initializer=open_worker_index, initargs=(index_dir,)
        ) as executor,
    ):
        rows = executor.map(measure_in_worker, pending, chunksize=8)
        for count, row in enumerate(rows, start=1):
            done[row.work_id] = row
            handle.write(json.dumps(row.to_json(), sort_keys=True) + "\n")
            if count % 250 == 0:
                handle.flush()
                print(f"measured {count} of {len(pending)}", file=sys.stderr)
    return [done[work_id] for _sample_class, work_id in sample]


def get_target_bins() -> tuple[ClosenessBin, ...]:
    """Return the closeness bins that the targets are drawn from."""
    return tuple(ClosenessBin(b) for b in SYNTH_TARGET_BINS)


@dataclass(frozen=True)
class Target:
    """One selected target with its presence and entry id."""

    row: PoolRow
    is_present: bool
    entry_id: str


def select_targets(
    pool: Sequence[PoolRow], titled: set[OpenAlexId], seed: int
) -> tuple[list[Target], dict[str, dict[str, dict[str, int]]]]:
    """Draw the targets per class and bin and split them into present and absent.

    Every class target is split equally over the selected bins
    (``SYNTH_TARGET_BINS``); a bin with too few works passes its gap on to the
    next lower selected bin (``get_filled_quotas``). Works of other bins are
    never drawn.

    Returns
    -------
    targets: list[Target]
        The selected targets in the order of their entry ids.
    fill: dict[str, dict[str, dict[str, int]]]
        Per class and selected bin, the equal quota, the works available
        and the works drawn.
    """
    bins = get_target_bins()
    chosen: list[tuple[PoolRow, bool]] = []
    fill: dict[str, dict[str, dict[str, int]]] = {}
    for sample_class, total in TYPE_SAMPLE_TARGETS.items():
        cells = {
            b: [
                row
                for row in pool
                if row.sample_class == sample_class
                and row.closeness_bin == b
                and row.work_id in titled
            ]
            for b in bins
        }
        quotas = get_bin_quotas(total, bins)
        filled = get_filled_quotas(quotas, {b: len(c) for b, c in cells.items()})
        fill[sample_class] = {}
        for closeness_bin, cell in cells.items():
            drawn = choose_keyed(
                cell,
                filled[closeness_bin],
                seed,
                SYNTH_TARGET_PURPOSE_BIN,
                lambda r: r.work_id,
            )
            fill[sample_class][str(closeness_bin)] = {
                "quota": quotas[closeness_bin],
                "available": len(cell),
                "drawn": len(drawn),
            }
            present, absent = split_present_absent(
                drawn, seed, SYNTH_TARGET_PURPOSE_PRESENCE, lambda r: r.work_id
            )
            chosen.extend((row, True) for row in present)
            chosen.extend((row, False) for row in absent)
    ordered = choose_keyed(
        chosen, len(chosen), seed, SYNTH_TARGET_PURPOSE_ENTRY, lambda c: c[0].work_id
    )
    targets = []
    for number, (row, is_present) in enumerate(ordered):
        paper = f"{SYNTH_PAPER_PREFIX}-{number // SYNTH_ENTRIES_PER_PAPER:04d}"
        entry_id = make_entry_id(paper, f"b{number % SYNTH_ENTRIES_PER_PAPER}")
        targets.append(Target(row, is_present, entry_id))
    return targets, fill


def get_shares(rows: Sequence[PoolRow]) -> dict[str, dict[str, dict[str, float]]]:
    """Return the count and share of every bin per class."""
    shares: dict[str, dict[str, dict[str, float]]] = {}
    for sample_class in TYPE_SAMPLE_TARGETS:
        counts = Counter(
            r.closeness_bin for r in rows if r.sample_class == sample_class
        )
        total = sum(counts.values())
        shares[sample_class] = {
            str(b): {
                "count": counts[b],
                "share": round(counts[b] / total, 4) if total else 0.0,
            }
            for b in ClosenessBin
        }
    return shares


def run(
    index_dir: Path | None, sample_dir: Path, out_dir: Path, workers: int
) -> None:
    """Measure the pool, select the targets and write every output file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = SYNTH_TARGET_SEED
    sample = read_sample(sample_dir)
    pool = build_pool(index_dir, sample, out_dir / "pool.jsonl", workers)
    titled = {row.work_id for row in pool if row.has_title_words}
    targets, fill = select_targets(pool, titled, seed)
    write_jsonl(
        out_dir / "targets.jsonl",
        [
            {
                "entry_id": t.entry_id,
                "work_id": t.row.work_id,
                "class": t.row.sample_class,
                "bin": str(t.row.closeness_bin),
                "closeness": round(t.row.closeness, 4),
                "presence": "present" if t.is_present else "absent",
                "neighbour": t.row.neighbour,
            }
            for t in targets
        ],
        sort_keys=True,
    )
    cells = Counter(
        (t.row.sample_class, str(t.row.closeness_bin), t.is_present) for t in targets
    )
    selected = {
        c: {
            str(b): {
                "present": cells[(c, str(b), True)],
                "absent": cells[(c, str(b), False)],
            }
            for b in get_target_bins()
        }
        for c in TYPE_SAMPLE_TARGETS
    }
    summary = {
        "seed": seed,
        "bins": [str(b) for b in get_target_bins()],
        "pool_works": len(pool),
        "pool_without_title_words": len(pool) - len(titled),
        "pool": get_shares([r for r in pool if r.work_id in titled]),
        "selected": get_shares([t.row for t in targets]),
        "selected_presence": selected,
        "quotas": {
            c: {str(b): q for b, q in get_bin_quotas(total, get_target_bins()).items()}
            for c, total in TYPE_SAMPLE_TARGETS.items()
        },
        "fill": fill,
        "targets": len(targets),
        "absent": sum(1 for t in targets if not t.is_present),
    }
    with open_atomic_text(out_dir / "shares.json") as stream:
        stream.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    write_manifest(out_dir, sample_dir, sample)
    print(json.dumps({"selected": selected, "fill": fill}, indent=1))


def write_manifest(
    out_dir: Path, sample_dir: Path, sample: Sequence[tuple[str, OpenAlexId]]
) -> None:
    """Write ``manifest.json`` last: commit, dirty flag and input hashes.

    The inputs are the selected-sample files of every class, which name the
    sampled works.
    """
    inputs = {
        str(sample_dir / "selected" / f"{c}.jsonl"): get_sha256(
            sample_dir / "selected" / f"{c}.jsonl"
        )
        for c in TYPE_SAMPLE_TARGETS
    }
    manifest = {
        **get_code_state(ROOT),
        "seed": SYNTH_TARGET_SEED,
        "inputs": inputs,
        "sample_works": len(sample),
    }
    with open_atomic_text(out_dir / MANIFEST_NAME) as stream:
        stream.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of the command line of this tool."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--type-sample", type=Path, default=None)
    parser.add_argument("--out", "--out-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=1)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run the selection."""
    parser = build_parser()
    args = parser.parse_args(argv)
    index_dir = args.index_dir
    if index_dir is None:
        env_value = os.environ.get(TYPE_SAMPLE_INDEX_DIR_ENV, "").strip()
        index_dir = Path(env_value) if env_value else None
    if args.type_sample is None:
        parser.error("give --type-sample")
    run(index_dir, args.type_sample, args.out, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
