"""Generate the synthetic reference set from the targets and the donor profiles.

Every target of ``SampleSyntheticTargets.py`` (one entry ``synth-NNNN#bK``
per target work) becomes one raw reference string, written with the noise of
one real donor string of the silver development split
(``FitStringProfiles.py``). A present entry cites its target work, with the
OpenAlex metadata from the local index. An absent entry cites the work that
``FabricateAbsent.py`` fabricated for it (``fabricated.jsonl`` of
``--fabricated``), which is in no index, so its expected answer is
``unlinked``. The rules are in ``citematch.evaluation.synthetic``; this tool
only reads and writes. No request goes to the network and no language model
is called. The index is opened read-only, from ``--index-dir`` or
``CITEMATCH_INDEX_DIR``.

Outputs below ``--out`` (the tool refuses a directory with a manifest):

- ``in/<year>/synth.jsonl``: the input of the pipeline, in the layout of
  the silver input. The year of a paper is the latest citing year of the
  donors of its entries.
- ``gold/labels.jsonl``: the gold work of every present entry, in the
  format of ``read_labels``.
- ``gold/expected.jsonl``: every entry with its expected answer, the
  target work id if present and ``unlinked`` if absent, plus the target
  (for an absent entry the seed work of the fabricated title), class, bin
  and presence.
- ``strata.jsonl``: the strata of every entry for ``EvaluateStrata.py``:
  ``class`` is ``<type class>|<bin>|<presence>``, and the axes keep the
  parts and the donor's era, discipline and form.
- ``records.jsonl``: per entry the donor id, the style, the applied
  features and the artefacts found in the masked string; an absent entry
  also names its fabricated work, seed work, donor work and title path.
- ``counts.json``: entries per class, bin and presence.
- ``manifest.json``: seed, commit, input and output hashes (written last).

With ``--twins N`` the tool writes the gap set instead: N silver dev
references (the donors of the profiles; never the test split), drawn per
class in the shares of the targets, each rendered again from its gold work
with the profile of another donor of its class. Entry ids are
``twin-NNNN#bK`` with the bin ``unbinned``; every twin is present, so no
fabricated work is needed. ``sources.jsonl`` maps each twin to its silver entry
(``records.jsonl`` names it as ``source`` too), and ``silver_entries.txt``
lists the silver entries, so that the real strings can be scored on the same
works.

Run it by hand from the repository root::

    CITEMATCH_INDEX_DIR=<index directory> \\
    uv run --frozen python tools/dataset/GenerateSynthetic.py \\
        --targets runs/.../targets --profiles runs/.../profiles \\
        --fabricated runs/.../fabricated --out OUT
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from citematch.core.constants import (
    CORPUS_HASH_FILE,
    GENERATE_CHUNK_NAME,
    GENERATE_SEED,
    GENERATE_TWIN_COUNT,
    GENERATE_UNLINKED,
    HASH_KEY,
    PROFILE_ARTEFACT_PATTERNS,
    SILVER_RESIDUE_PATTERNS,
    SILVER_STRATUM_SEPARATOR,
    TYPE_SAMPLE_INDEX_DIR_ENV,
)
from citematch.core.contracts import (
    CheckError,
    EntryId,
    GoldLabel,
    InvariantError,
    KeyScheme,
    OpenAlexId,
    RecordFormatError,
    TantivyIndex,
    Work,
    WorkKey,
    split_entry_id,
)
from citematch.core.text import normalise_doi
from citematch.evaluation.dataset_io import (
    open_index,
    write_jsonl,
)
from citematch.evaluation.fabricate import fabricated_work_from_fields
from citematch.evaluation.masking import find_mask_spans, mask_like_silver
from citematch.evaluation.synthetic import (
    Donor,
    Rendered,
    Target,
    TwinSource,
    TwinTarget,
    get_arxiv_id,
    get_entry_order,
    get_paper_years,
    get_quotas,
    pick_donor,
    render_entry,
    select_twins,
)
from citematch.storage import index_store
from citematch.storage.fingerprint import get_code_state, get_sha256
from citematch.storage.jsonl import open_atomic_text, read_records, write_labels
from citematch.storage.records import Fields

ROOT = Path(__file__).resolve().parents[2]
_EMPTY_IDS = (
    "open_alex_id",
    "sem_open_alex_id",
    "pubmed_id",
    "pmc_id",
    "doi",
    "arxiv_id",
)
_OUTPUTS = (
    "gold/labels.jsonl",
    "gold/expected.jsonl",
    "strata.jsonl",
    "records.jsonl",
    "counts.json",
)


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


def read_donors(path: Path) -> dict[str, list[Donor]]:
    """Read the donor profiles per class, each class in entry id order."""
    by_class: dict[str, list[Donor]] = defaultdict(list)
    try:
        donors = read_records(path, Donor.from_fields)
    except RecordFormatError as error:
        raise CheckError(str(error)) from error
    for donor in donors:
        by_class[donor.donor_class].append(donor)
    return {
        name: sorted(rows, key=lambda d: d.entry_id) for name, rows in by_class.items()
    }


@dataclass(frozen=True)
class FabricatedSource:
    """The fabricated work of an absent entry and how it was made."""

    work: Work
    seed_work: str
    donor_work: str
    path: str


def _parse_fabricated(fields: Fields) -> tuple[EntryId, FabricatedSource]:
    """Parse one line of ``fabricated.jsonl``."""
    entry_id = EntryId(fields.get_str("entry_id"))
    work = fabricated_work_from_fields(fields.get_object("work"))
    return entry_id, FabricatedSource(
        work,
        fields.get_str("seed_work"),
        fields.get_str("donor_work"),
        fields.get_str("path"),
    )


def read_fabricated(
    path: Path, targets: Sequence[Target]
) -> dict[EntryId, FabricatedSource]:
    """Read the fabricated works and check that they match the absent targets.

    Raises
    ------
    CheckError:
        If a line is invalid, an entry repeats, an absent target has no
        fabricated work, a present one has one, or the seed is not the
        target work.
    """
    try:
        rows = read_records(path, _parse_fabricated)
    except RecordFormatError as error:
        raise CheckError(str(error)) from error
    fabricated: dict[EntryId, FabricatedSource] = {}
    for entry_id, source in rows:
        if entry_id in fabricated:
            raise CheckError(f"{path}: repeated entry id {entry_id}")
        fabricated[entry_id] = source
    absent = {t.entry_id: t for t in targets if not t.is_present}
    if set(fabricated) != set(absent):
        raise CheckError(f"{path} does not hold exactly the absent entries")
    for entry_id, source in fabricated.items():
        if source.seed_work != absent[entry_id].work_id:
            raise CheckError(f"{path}: the seed of {entry_id} is not its target")
    return fabricated


def load_works(
    index: TantivyIndex, targets: Sequence[Target]
) -> dict[OpenAlexId, Work]:
    """Look up every target work in the index.

    Raises
    ------
    CheckError:
        If a target work is not in the index.
    """
    works: dict[OpenAlexId, Work] = {}
    for target in targets:
        work = index_store.find_by_work_id(index, target.work_id)
        if work is None:
            raise CheckError(f"target {target.work_id} is not in the index")
        works[target.work_id] = work
    return works


@dataclass(frozen=True)
class Generated:
    """One generated entry: target, donor, rendering and the masked string."""

    target: Target
    donor: Donor
    rendered: Rendered
    masked: str
    fabricated: FabricatedSource | None = None


def check_masked(text: str, work: Work) -> None:
    """Raise ``InvariantError`` if a masked string still shows an identifier.

    It checks the masking rule, the residue patterns of the silver set and
    the target's own DOI and arXiv id.
    """
    if find_mask_spans(text):
        raise InvariantError(f"identifier left for {work.work_id}: {text!r}")
    for name, pattern in SILVER_RESIDUE_PATTERNS:
        if pattern.search(text):
            raise InvariantError(f"residue {name} left for {work.work_id}")
    lowered = text.lower()
    for identifier in (work.doi and normalise_doi(work.doi), get_arxiv_id(work)):
        if identifier and identifier in lowered:
            raise InvariantError(f"identifier of {work.work_id} left in the string")


def generate(
    targets: Sequence[Target],
    works: Mapping[OpenAlexId, Work],
    donors: Mapping[str, Sequence[Donor]],
    seed: int,
    fabricated: Mapping[EntryId, FabricatedSource] | None = None,
) -> list[Generated]:
    """Pick a donor, render and mask every target, in entry order.

    A present target is rendered from its work in ``works``, an absent one
    from its work in ``fabricated``. A twin target excludes its own silver
    entry from the donors.

    Raises
    ------
    InvariantError:
        If a masked string still shows an identifier.
    """
    rows = []
    for target in targets:
        source = None
        if target.is_present:
            work = works[target.work_id]
        else:
            if fabricated is None or target.entry_id not in fabricated:
                raise InvariantError(f"no fabricated work for {target.entry_id}")
            source = fabricated[target.entry_id]
            work = source.work
        pool = donors.get(target.target_class, ())
        if isinstance(target, TwinTarget):
            # A twin never takes the noise of its own real string.
            pool = [donor for donor in pool if donor.entry_id != target.source]
        donor = pick_donor(target.entry_id, work.year, pool, seed)
        rendered = render_entry(target.entry_id, work, target.target_class, donor, seed)
        masked = mask_like_silver(rendered.raw)
        check_masked(masked, work)
        rows.append(Generated(target, donor, rendered, masked, source))
    return rows


def build_input(
    rows: Sequence[Generated],
) -> dict[int, list[dict[str, object]]]:
    """Group the rendered entries into unarXive-style paper records by year."""
    years = get_paper_years({r.target.entry_id: r.donor.citing_year for r in rows})
    papers: dict[str, dict[str, object]] = {}
    for row in rows:
        paper_id, bib_key = split_entry_id(row.target.entry_id)
        paper = papers.setdefault(paper_id, {"paper_id": paper_id, "bib_entries": {}})
        entries = paper["bib_entries"]
        assert isinstance(entries, dict)
        entries[bib_key] = {
            "bib_entry_raw": row.masked,
            "contained_arXiv_ids": [],
            "contained_links": [],
            "ids": {key: "" for key in _EMPTY_IDS},
        }
    by_year: dict[int, list[dict[str, object]]] = defaultdict(list)
    for paper_id, paper in papers.items():
        by_year[years[paper_id]].append(paper)
    return dict(sorted(by_year.items()))


def get_record_row(row: Generated) -> dict[str, object]:
    """Return the audit record of one entry: target, donor, style and features."""
    target, donor, rendered = row.target, row.donor, row.rendered
    applied = asdict(rendered.applied)
    applied["identifiers"] = list(rendered.applied.identifiers)
    applied["artefacts"] = list(rendered.applied.artefacts)
    row_out: dict[str, object] = {
        "entry_id": target.entry_id,
        "work_id": target.work_id,
        "class": target.target_class,
        "bin": target.closeness_bin,
        "presence": target.get_presence(),
        "donor": donor.entry_id,
        "donor_era": donor.era,
        "donor_discipline": donor.discipline,
        "donor_citing_year": donor.citing_year,
        "style": rendered.style.value,
        "applied": applied,
        "artefacts_found": [
            name
            for name, pattern in PROFILE_ARTEFACT_PATTERNS
            if pattern.search(row.masked)
        ],
    }
    if isinstance(target, TwinTarget):
        row_out["source"] = target.source
    if row.fabricated is not None:
        row_out["fabricated"] = {
            "work_id": row.fabricated.work.work_id,
            "seed_work": row.fabricated.seed_work,
            "donor_work": row.fabricated.donor_work,
            "path": row.fabricated.path,
            "title": row.fabricated.work.title,
        }
    return row_out


def get_stratum_row(target: Target, donor: Donor) -> dict[str, object]:
    """Return the strata line of one entry: a combined class key and its parts."""
    presence = target.get_presence()
    key = SILVER_STRATUM_SEPARATOR.join(
        (target.target_class, target.closeness_bin, presence)
    )
    return {
        "entry_id": target.entry_id,
        "class": key,
        "axes": {
            "type_class": target.target_class,
            "bin": target.closeness_bin,
            "presence": presence,
            "era": donor.era,
            "discipline": donor.discipline,
        },
    }


def get_counts(targets: Sequence[Target]) -> dict[str, dict[str, dict[str, int]]]:
    """Return the entries per class, bin and presence."""
    counts: Counter[tuple[str, str, str]] = Counter(
        (t.target_class, t.closeness_bin, t.get_presence()) for t in targets
    )
    nested: dict[str, dict[str, dict[str, int]]] = {}
    for (name, closeness_bin, presence), count in sorted(counts.items()):
        nested.setdefault(name, {}).setdefault(closeness_bin, {})[presence] = count
    return nested


def write_outputs(out: Path, rows: Sequence[Generated]) -> list[str]:
    """Write every output except the manifest; return the relative output paths."""
    written = []
    for year, papers in build_input(rows).items():
        name = f"in/{year}/{GENERATE_CHUNK_NAME}"
        write_jsonl(out / name, papers)
        written.append(name)
    labels = [
        GoldLabel(t.entry_id, WorkKey(KeyScheme.OPENALEX, t.work_id))
        for t in (r.target for r in rows)
        if t.is_present
    ]
    (out / "gold").mkdir(parents=True, exist_ok=True)
    write_labels(out / "gold" / "labels.jsonl", labels)
    write_jsonl(
        out / "gold" / "expected.jsonl",
        [
            {
                "entry_id": t.entry_id,
                "expected": t.work_id if t.is_present else GENERATE_UNLINKED,
                "target": t.work_id,
                "class": t.target_class,
                "bin": t.closeness_bin,
                "presence": t.get_presence(),
            }
            for t in (r.target for r in rows)
        ],
    )
    write_jsonl(
        out / "strata.jsonl", [get_stratum_row(r.target, r.donor) for r in rows]
    )
    write_jsonl(out / "records.jsonl", [get_record_row(row) for row in rows])
    with open_atomic_text(out / "counts.json") as stream:
        counts = get_counts([r.target for r in rows])
        stream.write(json.dumps(counts, indent=2) + "\n")
    return written + list(_OUTPUTS)


def run(
    out: Path,
    targets_dir: Path,
    profiles_dir: Path,
    works_source: Mapping[OpenAlexId, Work] | Path,
    seed: int,
    fabricated_dir: Path,
) -> None:
    """Generate the set into ``out``.

    Parameters
    ----------
    out:
        The output directory; it must not hold a manifest.
    targets_dir:
        The directory with ``targets.jsonl``.
    profiles_dir:
        The directory with ``profiles.jsonl``.
    works_source:
        The index directory, or (for tests) the target works themselves.
    seed:
        The seed of every keyed choice.
    fabricated_dir:
        The directory with ``fabricated.jsonl`` of ``FabricateAbsent.py``.

    Raises
    ------
    CheckError:
        If ``out`` already holds a manifest, or an input is inconsistent.
    """
    if (out / "manifest.json").exists():
        raise CheckError(f"{out} already holds a manifest")
    targets_path = targets_dir / "targets.jsonl"
    fabricated_path = fabricated_dir / "fabricated.jsonl"
    profiles_path = profiles_dir / "profiles.jsonl"
    targets = read_targets(targets_path)
    fabricated = read_fabricated(fabricated_path, targets)
    donors = read_donors(profiles_path)
    present = [t for t in targets if t.is_present]
    works, corpus_hash = get_works(works_source, present)
    rows = generate(targets, works, donors, seed, fabricated)
    out.mkdir(parents=True, exist_ok=True)
    outputs = write_outputs(out, rows)
    inputs = {
        "targets.jsonl": targets_path,
        "fabricated.jsonl": fabricated_path,
        "profiles.jsonl": profiles_path,
    }
    write_manifest(out, seed, corpus_hash, inputs, outputs, len(rows))


def get_works(
    works_source: Mapping[OpenAlexId, Work] | Path, targets: Sequence[Target]
) -> tuple[dict[OpenAlexId, Work], str]:
    """Return the target works and the corpus hash of the index they come from.

    Tests give the works themselves; their corpus hash is ``given``.
    """
    if isinstance(works_source, Path):
        works = load_works(open_index(works_source)[0], targets)
        stamp = (works_source / CORPUS_HASH_FILE).read_text(encoding="utf-8")
        return works, str(json.loads(stamp)[HASH_KEY])
    return dict(works_source), "given"


def write_manifest(
    out: Path,
    seed: int,
    corpus_hash: str,
    inputs: Mapping[str, Path],
    outputs: Sequence[str],
    entries: int,
) -> None:
    """Write ``manifest.json`` last: seed, commit, corpus hash and file hashes."""
    manifest = {
        **get_code_state(ROOT),
        "seed": seed,
        "corpus_hash": corpus_hash,
        "inputs": {name: get_sha256(path) for name, path in inputs.items()},
        "outputs": {name: get_sha256(out / name) for name in outputs},
        "entries": entries,
    }
    with open_atomic_text(out / "manifest.json") as stream:
        stream.write(json.dumps(manifest, indent=2) + "\n")
    print(f"{entries} entries written to {out}", file=sys.stderr)


def read_twin_candidates(path: Path) -> list[TwinSource]:
    """Read the silver dev references of the donor profiles as twin candidates."""
    try:
        return read_records(path, _parse_twin_candidate)
    except RecordFormatError as error:
        raise CheckError(str(error)) from error


def _parse_twin_candidate(fields: Fields) -> TwinSource:
    """Parse one line of ``profiles.jsonl`` as a twin candidate."""
    return TwinSource(
        fields.get_str("entry_id"),
        OpenAlexId(fields.get_str("work_id")),
        fields.get_str("class"),
    )


def run_twins(
    out: Path,
    targets_dir: Path,
    profiles_dir: Path,
    works_source: Mapping[OpenAlexId, Work] | Path,
    seed: int,
    count: int = GENERATE_TWIN_COUNT,
) -> None:
    """Generate the gap set: synthetic twins of silver dev references.

    ``count`` silver dev references (the donors of ``profiles.jsonl``) are
    drawn, per class in the shares of the synthetic targets, and the gold
    work of each is rendered with the profile of another donor of its
    class. Besides the files of ``run``, ``sources.jsonl`` maps each twin to its silver
    entry and ``silver_entries.txt`` lists the silver entries, so that the
    real strings can be scored on the same works.

    Raises
    ------
    CheckError:
        If ``out`` already holds a manifest, or a class has too few
        candidates.
    """
    if (out / "manifest.json").exists():
        raise CheckError(f"{out} already holds a manifest")
    targets_path = targets_dir / "targets.jsonl"
    profiles_path = profiles_dir / "profiles.jsonl"
    shares = Counter(t.target_class for t in read_targets(targets_path))
    try:
        twins = select_twins(
            read_twin_candidates(profiles_path),
            get_quotas(shares, count),
            seed,
        )
    except ValueError as error:
        raise CheckError(str(error)) from error
    donors = read_donors(profiles_path)
    works, corpus_hash = get_works(works_source, twins)
    rows = generate(twins, works, donors, seed)
    out.mkdir(parents=True, exist_ok=True)
    outputs = write_outputs(out, rows)
    write_jsonl(
        out / "sources.jsonl",
        [
            {
                "entry_id": t.entry_id,
                "source": t.source,
                "work_id": t.work_id,
                "class": t.target_class,
            }
            for t in twins
        ],
    )
    with open_atomic_text(out / "silver_entries.txt") as stream:
        stream.write("".join(f"{t.source}\n" for t in twins))
    inputs = {"targets.jsonl": targets_path, "profiles.jsonl": profiles_path}
    outputs = [*outputs, "sources.jsonl", "silver_entries.txt"]
    write_manifest(out, seed, corpus_hash, inputs, outputs, len(rows))


def build_parser() -> argparse.ArgumentParser:
    """Return the command line parser of the tool."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--targets", type=Path, required=True, help="targets directory")
    parser.add_argument(
        "--profiles", type=Path, required=True, help="profiles directory"
    )
    parser.add_argument(
        "--out", "--out-dir", type=Path, required=True, help="output directory"
    )
    parser.add_argument(
        "--fabricated",
        type=Path,
        default=None,
        help="directory with fabricated.jsonl (required without --twins)",
    )
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=GENERATE_SEED)
    parser.add_argument(
        "--twins",
        type=int,
        default=None,
        metavar="N",
        help="write the gap set of N silver dev twins instead of the targets",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and generate the set."""
    parser = build_parser()
    args = parser.parse_args(argv)
    index_dir = args.index_dir
    if index_dir is None:
        env_value = os.environ.get(TYPE_SAMPLE_INDEX_DIR_ENV, "").strip()
        if not env_value:
            parser.error(f"give --index-dir or set {TYPE_SAMPLE_INDEX_DIR_ENV}")
        index_dir = Path(env_value)
    if args.twins is not None:
        run_twins(
            args.out, args.targets, args.profiles, index_dir, args.seed, args.twins
        )
    else:
        if args.fabricated is None:
            parser.error("give --fabricated (the absent works) or --twins")
        run(
            args.out,
            args.targets,
            args.profiles,
            index_dir,
            args.seed,
            args.fabricated,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
