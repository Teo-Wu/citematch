"""Export a stratified paper sample of unarXive, framed by the release manifest.

This script is run by hand on the HPC, where the full unarXive dataset lives
and the project environment does not. It uses the Python 3 standard library
only (Python 3.9 or newer) and is a single file next to its exclusion list
``export_excluded_ids.txt``. The author runs it once and runs no probe, so
the script checks its inputs itself and records every check in the manifest.

Frame. The sampling frame is the release manifest ``papers.tsv`` (tab
separated, with a header). The year of a paper comes from its ``month``
column (``YYMM``). A paper is eligible if its month gives a year and its id is
not excluded. The papers of dev207, test89 and the silver set are excluded.

Samples. ``M`` is stratified by year: each year with eligible papers gets
``max(floor, size * N_h / N)`` papers, the years above the floor rescaled so
that the total is ``size``, rounded by largest remainder. Its weight is
``w_h = N_h / n_h``. ``pool`` takes a fixed number of papers per year from a
range of years and is a separate role, never merged into ``M``. Within a role
and a year the papers with the smallest keyed BLAKE2b hash of seed, role and
paper id are chosen, from the frame alone, before any record is read. If a
year has fewer eligible papers than its quota, all are taken and the shortfall
is recorded; nothing is reallocated.

Presence. The frame is first intersected with the papers whose records can
actually be read: the ids found in the staging files, plus, if the identity
test passed, the frame papers whose corpus file exists. Allocation, selection
and the design weight ``w_h = P_h / n_h`` all use the present counts ``P_h``,
so a truncated staging year does not silently drop selected papers. The
manifest stores the frame and the present count of every stratum and of every
month. A month of the frame without any readable record is a coverage gap;
the export then stops with exit code 3 unless ``--accept-gaps`` is given.
The frame is limited to the id-years 2000 to 2024 (``--frame-first-year``,
``--frame-last-year``); months outside are never gaps. A failed coverage check
still writes the manifest, with status ``failed``.

Records. The records of the chosen papers are read from the flat staging tree
(pre-matching, ``arXiv_src_<YYMM>_<NNN>.jsonl``). Papers absent there are read
from the release corpus, which is resolved by month as
``<corpus root>/<YYYY>/<YYMM>.jsonl`` (the ``source_file`` column is only a
fallback, as it can be stale), but only if an identity test passes: for the
overlap months 2000-01, 2015-01 and 2022-01,
papers present in both must have the same entry keys and byte-identical
``bib_entry_raw`` and ``contained_*`` values. If the test fails, the papers
are left out and the gap is recorded. Every record says where it came from;
the matcher output (``ids``) is never copied. The output is byte for byte the
same for any number of workers and any order of the input files.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import heapq
import json
import multiprocessing
import os
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

SCRIPT_VERSION = "6"
STATUS_OK = "ok"
STATUS_FAILED = "failed"
ROLE_M = "M"
ROLE_POOL = "pool"
ROLES = (ROLE_M, ROLE_POOL)
EXIT_GAPS = 3
RESOLVE_MONTH = "month"
RESOLVE_SOURCE_FILE = "source_file"
RESOLVE_UNRESOLVED = "unresolved"
PURPOSE_IDENTITY = "identity"
SOURCE_STAGING = "staging"
SOURCE_CORPUS = "corpus"
DEFAULT_SEED = 42
DEFAULT_M_SIZE = 1500
DEFAULT_FLOOR = 20
DEFAULT_POOL_PER_YEAR = 250
# The sampling frame is the id-years 2000 to 2024; 1998 and the 1990s are
# excluded strata, and gaps outside the frame are not errors.
DEFAULT_FRAME_FIRST_YEAR = 2000
DEFAULT_FRAME_LAST_YEAR = 2024
DEFAULT_POOL_FIRST_YEAR = 2015
DEFAULT_POOL_LAST_YEAR = 2024
OUTPUT_NAME = "unarxive_sample.jsonl.gz"
MANIFEST_SUFFIX = ".manifest.json"
DEFAULT_EXCLUDE_FILE = Path(__file__).with_name("export_excluded_ids.txt")
HASH_BYTES = 8
FILE_PATTERN = re.compile(r"arXiv_src_\d{4}_\d{3}\.jsonl(\.gz)?")
FRAME_COLUMNS = ("paper_id", "month", "parse", "source_file")
# The overlap months of the identity test, as YYMM integers.
IDENTITY_MONTHS = (1, 1501, 2201)
IDENTITY_PER_MONTH = 50
MISMATCH_EXAMPLES = 5
KEPT_METADATA = (
    "id",
    "title",
    "authors",
    "categories",
    "doi",
    "journal-ref",
    "update_date",
    "discipline",
)
# Keys that mark the published corpus or other layouts, not the staging files.
FOREIGN_KEYS = ("body_text", "_provenance")
REQUIRED_KEYS = ("paper_id", "metadata", "bib_entries")
CHECK_FILES = 3
CHECK_RECORDS = 3
MAX_SKIPPED_SHARE = 0.05
DOI_PATTERN = re.compile(r"10\.\d{4,9}/\S+")
ARXIV_PATTERN = re.compile(
    r"arxiv\s*[:/]?\s*(abs/|pdf/)?(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Za-z]+)?/\d{7})",
    re.IGNORECASE,
)
# The old two-digit year scheme switched from 19xx to 20xx at this value.
OLD_SCHEME_FIRST_YEAR = 91
LOC_METADATA = "metadata"
LOC_TOP = "top_level"
LOC_MISSING = "missing"

Record = dict[str, object]
# A record found in an input: the stripped paper, the projection of its
# entries that the identity test compares, and its entries with ``ids``.
Found = tuple[Record, Record, int]
FrameRow = tuple[str, int, int, str, str]  # paper_id, month, year, parse, source
YearRange = tuple[int, int]  # first and last year of the frame, both included
DEFAULT_FRAME_YEARS: YearRange = (DEFAULT_FRAME_FIRST_YEAR, DEFAULT_FRAME_LAST_YEAR)
IsPresent = Callable[[FrameRow], bool]


class LayoutError(Exception):
    """An input or its first records do not match what the script expects."""


def get_key(seed: int, purpose: str, paper_id: str) -> int:
    """Return the keyed hash of a paper for one purpose as an integer."""
    hasher = hashlib.blake2b(
        f"{purpose}\0{paper_id}".encode(),
        digest_size=HASH_BYTES,
        key=str(seed).encode(),
    )
    return int.from_bytes(hasher.digest(), "big")


def get_two_digit_year(two: int) -> int:
    """Return the full year of a two-digit arXiv year."""
    return 1900 + two if two >= OLD_SCHEME_FIRST_YEAR else 2000 + two


def get_year(paper_id: str) -> int | None:
    """Return the submission year encoded in an arXiv id, or None."""
    new = re.fullmatch(r"(\d{2})(\d{2})\.\d{4,5}(v\d+)?", paper_id)
    old = re.fullmatch(r"[a-z\-]+(\.[A-Za-z]+)?/(\d{2})(\d{2})\d{3}(v\d+)?", paper_id)
    if new:
        return get_two_digit_year(int(new.group(1)))
    if old:
        return get_two_digit_year(int(old.group(2)))
    return None


def get_month_year(month: str) -> tuple[int, int] | None:
    """Return the month as an integer and its year, or None if it is invalid.

    The manifest stores the month as the integer ``YYMM``, so January 2000 is
    ``1``. The year follows the same rule as the arXiv ids.
    """
    text = month.strip()
    if not text.isdigit():
        return None
    value = int(text)
    if value > 9999 or not 1 <= value % 100 <= 12:
        return None
    return value, get_two_digit_year(value // 100)


def get_prefix_year(name: str) -> int | None:
    """Return the year of a staging file name ``arXiv_src_<YY><MM>_<NNN>``."""
    match = re.match(r"arXiv_src_(\d{2})\d{2}_", name)
    return get_two_digit_year(int(match.group(1))) if match else None


def allocate(eligible: dict[int, int], total: int, floor: int) -> dict[int, int]:
    """Return the stratum sizes of ``M`` per year.

    Each year with eligible papers gets ``max(floor, total * N_h / N)``. The
    years at the floor are fixed and the others are rescaled to the rest of
    the total, until no rescaled quota falls below the floor. The quotas are
    made integers by largest remainder, ties broken by year. The floor is not
    capped by ``N_h``; a year with fewer papers shows a shortfall instead.

    Raises
    ------
    ValueError:
        Is raised if the floors alone exceed the total.
    """
    strata = {year: n for year, n in eligible.items() if n > 0}
    if floor * len(strata) > total:
        raise ValueError(
            f"floor {floor} times {len(strata)} years exceeds the size {total}"
        )
    fixed: set[int] = set()
    while True:
        rest = sorted(year for year in strata if year not in fixed)
        budget = total - floor * len(fixed)
        mass = sum(strata[year] for year in rest)
        quotas = {year: Fraction(budget * strata[year], mass) for year in rest}
        low = {year for year, quota in quotas.items() if quota < floor}
        if not low:
            break
        fixed |= low
    sizes = {year: floor for year in fixed}
    base = {year: int(quota) for year, quota in quotas.items()}
    left = budget - sum(base.values())
    order = sorted(rest, key=lambda year: (base[year] - quotas[year], year))
    for year in order[:left]:
        base[year] += 1
    sizes.update(base)
    return dict(sorted(sizes.items()))


class Frame:
    """The counts of the release manifest per year (the first frame pass)."""

    def __init__(self) -> None:
        self.header: list[str] = []
        self.rows = 0
        self.malformed = 0
        self.no_year = 0
        self.out_of_range = 0
        self.duplicates = 0
        self.excluded = 0
        self.read: Counter[int] = Counter()
        self.excluded_per_year: Counter[int] = Counter()
        self.eligible: Counter[int] = Counter()
        # Eligible papers per year whose record can be read (see count_present).
        self.present: Counter[int] = Counter()
        self.read_per_month: Counter[int] = Counter()
        self.present_per_month: Counter[int] = Counter()
        self.parse: dict[int, Counter[str]] = {}
        self.size = 0
        self.sha256 = ""


def iter_frame(
    path: Path, update: Callable[[bytes], None] | None = None
) -> Iterator[list[str]]:
    """Yield the header and then the fields of every row of ``papers.tsv``."""
    with path.open("rb") as handle:
        for raw in handle:
            if update is not None:
                update(raw)
            line = raw.decode("utf-8").rstrip("\r\n")
            if line:
                yield line.split("\t")


def get_columns(header: list[str]) -> dict[str, int]:
    """Return the index of every required column, or raise ``LayoutError``."""
    missing = [name for name in FRAME_COLUMNS if name not in header]
    if missing:
        raise LayoutError(f"papers.tsv lacks the columns {missing}; header {header}")
    return {name: header.index(name) for name in FRAME_COLUMNS}


def iter_frame_rows(
    path: Path,
    frame: Frame,
    update: Callable[[bytes], None] | None = None,
    years: YearRange = DEFAULT_FRAME_YEARS,
) -> Iterator[FrameRow | None]:
    """Yield every distinct row with a year, or None for a row without one.

    Rows whose year lies outside ``years`` are not part of the frame; they
    are counted in ``frame.out_of_range`` and skipped.

    Malformed rows and repeated paper ids are counted in ``frame`` (only in
    the pass with ``update``, so the counts are not doubled) and skipped.
    """
    rows = iter_frame(path, update)
    header = next(rows, None)
    if header is None:
        raise LayoutError("papers.tsv is empty")
    columns = get_columns(header)
    first = update is not None
    if first:
        frame.header = header
    seen: set[str] = set()
    for fields in rows:
        if first:
            frame.rows += 1
        if len(fields) != len(header):
            frame.malformed += first
            continue
        paper_id = fields[columns["paper_id"]]
        if paper_id in seen:
            frame.duplicates += first
            continue
        seen.add(paper_id)
        parsed = get_month_year(fields[columns["month"]])
        if parsed is None:
            frame.no_year += first
            yield None
            continue
        month, year = parsed
        if not years[0] <= year <= years[1]:
            frame.out_of_range += first
            continue
        source = fields[columns["source_file"]]
        yield paper_id, month, year, fields[columns["parse"]], source


def count_frame(
    path: Path, excluded: frozenset[str], years: YearRange = DEFAULT_FRAME_YEARS
) -> Frame:
    """Count the frame per year: rows read, excluded, eligible, parse values."""
    frame = Frame()
    hasher = hashlib.sha256()
    for row in iter_frame_rows(path, frame, hasher.update, years):
        if row is None:
            continue
        paper_id, _, year, parse, _ = row
        frame.read[year] += 1
        frame.parse.setdefault(year, Counter())[parse] += 1
        if paper_id in excluded:
            frame.excluded += 1
            frame.excluded_per_year[year] += 1
        else:
            frame.eligible[year] += 1
    frame.size = path.stat().st_size
    frame.sha256 = hasher.hexdigest()
    if frame.rows and frame.malformed / frame.rows > MAX_SKIPPED_SHARE:
        raise LayoutError(f"{frame.malformed} of {frame.rows} rows are malformed")
    return frame


def make_presence(staging_ids: set[str], base: Path | None) -> IsPresent:
    """Return the test whether the record of a frame row can be read.

    A row is present if its id is in a staging file or, when ``base`` is
    given, if its corpus file exists. The existence check is cached.
    """
    cache: dict[tuple[int, str], bool] = {}

    def is_present(row: FrameRow) -> bool:
        if row[0] in staging_ids:
            return True
        if base is None:
            return False
        key = (row[1], row[4])
        if key not in cache:
            cache[key] = resolve_corpus_file(base, row) is not None
        return cache[key]

    return is_present


def count_present(
    path: Path,
    excluded: frozenset[str],
    frame: Frame,
    is_present: IsPresent,
    years: YearRange = DEFAULT_FRAME_YEARS,
) -> None:
    """Count the present papers per month and, if eligible, per year."""
    for row in iter_frame_rows(path, Frame(), None, years):
        if row is None:
            continue
        paper_id, month, year, _, _ = row
        frame.read_per_month[month] += 1
        if is_present(row):
            frame.present_per_month[month] += 1
            if paper_id not in excluded:
                frame.present[year] += 1


def get_gap_months(frame: Frame) -> list[int]:
    """Return the months of the frame without any readable record."""
    return sorted(m for m in frame.read_per_month if not frame.present_per_month[m])


class Selection:
    """The papers chosen from the frame per role and year, and for the test."""

    def __init__(self) -> None:
        self.chosen: dict[str, dict[int, list[FrameRow]]] = {r: {} for r in ROLES}
        self.identity: dict[int, list[FrameRow]] = {m: [] for m in IDENTITY_MONTHS}

    def get_rows(self) -> dict[str, FrameRow]:
        """Return every chosen row (both roles and the test) by paper id."""
        rows: dict[str, FrameRow] = {}
        for per_year in self.chosen.values():
            for chosen in per_year.values():
                rows.update((row[0], row) for row in chosen)
        for chosen in self.identity.values():
            rows.update((row[0], row) for row in chosen)
        return rows


def keep_smallest(
    heap: list[tuple[int, str, FrameRow]], size: int, key: int, row: FrameRow
) -> None:
    """Keep ``row`` in a max-heap of at most ``size`` smallest keys."""
    item = (-key, row[0], row)
    if len(heap) < size:
        heapq.heappush(heap, item)
    elif -key > heap[0][0]:
        heapq.heapreplace(heap, item)


def select_from_frame(
    path: Path,
    excluded: frozenset[str],
    seed: int,
    targets: dict[str, dict[int, int]],
    is_present: IsPresent,
    years: YearRange = DEFAULT_FRAME_YEARS,
) -> Selection:
    """Choose the smallest keys per role and year in a second frame pass.

    Only present papers can be chosen for a role. The identity-test papers
    come from the frame alone.
    """
    heaps: dict[tuple[str, int], list[tuple[int, str, FrameRow]]] = {}
    tests: dict[int, list[tuple[int, str, FrameRow]]] = {}
    for row in iter_frame_rows(path, Frame(), None, years):
        if row is None:
            continue
        paper_id, month, year, _, _ = row
        if month in IDENTITY_MONTHS:
            key = get_key(seed, PURPOSE_IDENTITY, paper_id)
            keep_smallest(tests.setdefault(month, []), IDENTITY_PER_MONTH, key, row)
        if paper_id in excluded or not is_present(row):
            continue
        for role in ROLES:
            size = targets[role].get(year, 0)
            if size:
                heap = heaps.setdefault((role, year), [])
                keep_smallest(heap, size, get_key(seed, role, paper_id), row)
    selection = Selection()
    for (role, year), heap in sorted(heaps.items()):
        ordered = sorted(heap, key=lambda item: (-item[0], item[1]))
        selection.chosen[role][year] = [item[2] for item in ordered]
    for month, heap in tests.items():
        ordered = sorted(heap, key=lambda item: (-item[0], item[1]))
        selection.identity[month] = [item[2] for item in ordered]
    return selection


def find_files(root: Path) -> tuple[list[Path], dict[str, list[str]]]:
    """Return the staging files directly in ``root`` and what was skipped.

    The second value maps a skip reason to the names concerned. Only the top
    level of ``root`` is looked at, so year folders and other layouts below
    it are never entered.
    """
    accepted: list[Path] = []
    skipped: dict[str, list[str]] = {}
    for path in sorted(root.iterdir()):
        if path.is_dir():
            skipped.setdefault("sub-directory (not entered)", []).append(path.name)
        elif not FILE_PATTERN.fullmatch(path.name):
            skipped.setdefault("name does not match arXiv_src_*", []).append(path.name)
        elif path.stat().st_size == 0:
            skipped.setdefault("zero-byte file", []).append(path.name)
        else:
            accepted.append(path)
    return accepted, skipped


def read_lines(path: Path) -> Iterator[str]:
    """Stream the lines of a plain or gzipped JSONL file."""
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            yield from handle
    else:
        with path.open(encoding="utf-8") as handle:
            yield from handle


def check_schema(files: Sequence[Path]) -> None:
    """Raise ``LayoutError`` if the first records are not staging records."""
    for path in files[:CHECK_FILES]:
        seen = 0
        for line in read_lines(path):
            if not line.strip():
                continue
            seen += 1
            if seen > CHECK_RECORDS:
                break
            try:
                paper = json.loads(line)
            except json.JSONDecodeError as error:
                raise LayoutError(f"{path.name}: line is not JSON ({error})") from None
            problem = get_schema_problem(paper)
            if problem:
                raise LayoutError(f"{path.name}: {problem}")
        if seen == 0:
            raise LayoutError(f"{path.name}: no record in the file")


def get_schema_problem(paper: object) -> str | None:
    """Return why a record is not a staging record, or None if it is one."""
    if not isinstance(paper, dict):
        return "record is not a JSON object"
    for name in FOREIGN_KEYS:
        if name in paper:
            return f"key {name!r} marks the published corpus, not staging files"
    for name in REQUIRED_KEYS:
        if name not in paper:
            return f"required key {name!r} is missing (keys: {sorted(paper)})"
    if not isinstance(paper["metadata"], dict):
        return "'metadata' is not an object"
    if not isinstance(paper["bib_entries"], (dict, list)):
        return "'bib_entries' is neither an object nor a list"
    paper_id = paper["paper_id"]
    if not isinstance(paper_id, str) or get_year(paper_id) is None:
        return f"'paper_id' is not an arXiv id: {paper_id!r}"
    for entry in get_entries(paper):
        if not isinstance(entry[1].get("bib_entry_raw"), str):
            return "a bibliography entry has no 'bib_entry_raw' string"
    return None


def get_entries(paper: Record) -> list[tuple[str, Record]]:
    """Return the bibliography entries as (key, entry) pairs."""
    raw = paper.get("bib_entries")
    pairs: list[tuple[str, Record]] = []
    if isinstance(raw, dict):
        for key, entry in raw.items():
            if isinstance(entry, dict):
                pairs.append((str(key), entry))
    elif isinstance(raw, list):
        for index, entry in enumerate(raw):
            if isinstance(entry, dict):
                pairs.append((str(index), entry))
    return pairs


def get_text(value: object) -> str:
    """Return a string field, or the empty string for anything else."""
    return value if isinstance(value, str) else ""


def get_discipline(paper: Record) -> tuple[str, str]:
    """Return the discipline and where it was found (metadata, top level)."""
    meta = paper.get("metadata")
    metadata: Record = meta if isinstance(meta, dict) else {}
    if value := get_text(metadata.get("discipline")):
        return value, LOC_METADATA
    if value := get_text(paper.get("discipline")):
        return value, LOC_TOP
    return "", LOC_MISSING


def get_flags(entry: Record) -> tuple[bool, bool]:
    """Return whether the reference string holds an arXiv id and a DOI.

    Only ``bib_entry_raw`` is looked at, never the ``ids`` field.
    """
    raw = get_text(entry.get("bib_entry_raw"))
    return bool(ARXIV_PATTERN.search(raw)), bool(DOI_PATTERN.search(raw))


def has_ids(entry: Record) -> bool:
    """Return whether the ``ids`` field of an entry holds any non-empty value."""
    ids = entry.get("ids")
    if isinstance(ids, dict):
        return any(bool(value) for value in ids.values())
    return bool(ids)


def get_projection(paper: Record) -> Record:
    """Return what the identity test compares: per entry the raw string and
    every ``contained_*`` field."""
    return {
        key: {
            name: value
            for name, value in entry.items()
            if name == "bib_entry_raw" or name.startswith("contained_")
        }
        for key, entry in get_entries(paper)
    }


def strip_paper(paper: Record) -> Record:
    """Keep only what the dataset builder needs from one paper.

    The ``ids`` field and every other matcher field are never copied.
    """
    meta = paper.get("metadata")
    metadata: Record = meta if isinstance(meta, dict) else {}
    discipline, _ = get_discipline(paper)
    entries: dict[str, Record] = {}
    for key, entry in get_entries(paper):
        entries[key] = {
            "bib_entry_raw": get_text(entry.get("bib_entry_raw")),
            "contained_arXiv_ids": entry.get("contained_arXiv_ids") or [],
            "contained_links": entry.get("contained_links") or [],
        }
    return {
        "paper_id": paper.get("paper_id"),
        "categories": get_text(metadata.get("categories")),
        "discipline": discipline,
        "metadata": {
            **{name: metadata.get(name) for name in KEPT_METADATA},
            "discipline": discipline or None,
        },
        "bib_entries": entries,
    }


def get_found(paper: Record) -> Found:
    """Return the stripped paper, its projection and its entries with ids."""
    nonempty = sum(has_ids(entry) for _, entry in get_entries(paper))
    return strip_paper(paper), get_projection(paper), nonempty


class Scan:
    """The result of scanning one input file: counts and the wanted records."""

    def __init__(self) -> None:
        self.papers: Counter[int] = Counter()
        self.entries: Counter[int] = Counter()
        self.either: Counter[int] = Counter()
        self.keys: Counter[str] = Counter()
        self.discipline: Counter[str] = Counter()
        self.lines = 0
        self.skipped = 0
        self.ids_nonempty = 0
        self.duplicates = 0
        self.found: dict[str, Found] = {}
        self.ids: set[str] = set()


def scan_staging(path: Path, wanted: frozenset[str]) -> Scan:
    """Stream one staging file, count it and keep the wanted records."""
    scan = Scan()
    for line in read_lines(path):
        if not line.strip():
            continue
        scan.lines += 1
        try:
            paper = json.loads(line)
        except json.JSONDecodeError:
            scan.skipped += 1
            continue
        if get_schema_problem(paper) is not None:
            scan.skipped += 1
            continue
        paper_id = str(paper["paper_id"])
        year = get_year(paper_id)
        assert year is not None
        scan.keys.update(paper.keys())
        scan.discipline[get_discipline(paper)[1]] += 1
        scan.papers[year] += 1
        scan.ids.add(paper_id)
        for _, entry in get_entries(paper):
            has_arxiv, has_doi = get_flags(entry)
            scan.entries[year] += 1
            scan.ids_nonempty += has_ids(entry)
            scan.either[year] += has_arxiv or has_doi
        if paper_id in wanted:
            if paper_id in scan.found:
                scan.duplicates += 1
            else:
                scan.found[paper_id] = get_found(paper)
    return scan


def scan_corpus(path: Path, wanted: frozenset[str]) -> Scan:
    """Stream one release corpus file and keep the wanted records.

    Only lines that contain a wanted id as text are parsed, which skips most
    of a large file cheaply. An old-style id may be written with an escaped
    slash, so both spellings are looked for.
    """
    scan = Scan()
    needles = sorted(wanted | {paper_id.replace("/", "\\/") for paper_id in wanted})
    for line in read_lines(path):
        if not line.strip():
            continue
        scan.lines += 1
        if not any(needle in line for needle in needles):
            continue
        try:
            paper = json.loads(line)
        except json.JSONDecodeError:
            scan.skipped += 1
            continue
        paper_id = paper.get("paper_id") if isinstance(paper, dict) else None
        if not isinstance(paper_id, str) or paper_id not in wanted:
            continue
        scan.keys.update(paper.keys())
        if paper_id in scan.found:
            scan.duplicates += 1
        else:
            scan.found[paper_id] = get_found(paper)
    return scan


class Totals:
    """All per-file results of one input merged, first record per id kept."""

    def __init__(self) -> None:
        self.papers: Counter[int] = Counter()
        self.entries: Counter[int] = Counter()
        self.either: Counter[int] = Counter()
        self.keys: Counter[str] = Counter()
        self.discipline: Counter[str] = Counter()
        self.lines = 0
        self.skipped = 0
        self.ids_nonempty = 0
        self.duplicates = 0
        self.found: dict[str, Found] = {}
        self.ids: set[str] = set()

    def add(self, scan: Scan) -> None:
        """Merge one file; a record already found in an earlier file wins."""
        self.papers.update(scan.papers)
        self.entries.update(scan.entries)
        self.either.update(scan.either)
        self.keys.update(scan.keys)
        self.discipline.update(scan.discipline)
        self.lines += scan.lines
        self.skipped += scan.skipped
        self.ids_nonempty += scan.ids_nonempty
        self.duplicates += scan.duplicates
        self.ids |= scan.ids
        for paper_id, found in scan.found.items():
            if paper_id in self.found:
                self.duplicates += 1
            else:
                self.found[paper_id] = found


def run_scans(
    scanner: Callable[[Path, frozenset[str]], Scan],
    jobs: Sequence[tuple[Path, frozenset[str]]],
    workers: int,
) -> Totals:
    """Run a scanner over the files in parallel and merge in file order."""
    totals = Totals()
    if not jobs:
        return totals
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        results = pool.map(
            scanner,
            [path for path, _ in jobs],
            [wanted for _, wanted in jobs],
        )
        for done, scan in enumerate(results, 1):
            totals.add(scan)
            if done % 100 == 0:
                print(f"scanned {done}/{len(jobs)}", file=sys.stderr)
    return totals


def resolve_corpus_root(root: Path) -> Path:
    """Return the corpus root after checking that it is a directory."""
    if not root.is_dir():
        raise LayoutError(f"corpus root {root} is not a directory")
    return root


def resolve_corpus_file(base: Path, row: FrameRow) -> Path | None:
    """Return the corpus file of a row, or None if no layout has it.

    The release layout ``<YYYY>/<YYMM>.jsonl`` is built from the month of the
    row. The ``source_file`` column is a build-relative path that can be
    stale, so it is only the fallback.
    """
    _, month, year, _, source = row
    path = base / f"{year:04d}" / f"{month:04d}.jsonl"
    if path.is_file():
        return path
    if source and (path := base / source).is_file():
        return path
    return None


def count_resolution(rows: Sequence[FrameRow], base: Path) -> Counter[str]:
    """Count the rows resolved by month, by source_file, or not at all."""
    counts: Counter[str] = Counter()
    cache: dict[tuple[int, str], Path | None] = {}
    for row in rows:
        key = (row[1], row[4])
        if key not in cache:
            cache[key] = resolve_corpus_file(base, row)
        path = cache[key]
        if path is None:
            counts[RESOLVE_UNRESOLVED] += 1
        elif path == base / f"{row[2]:04d}" / f"{row[1]:04d}.jsonl":
            counts[RESOLVE_MONTH] += 1
        else:
            counts[RESOLVE_SOURCE_FILE] += 1
    return counts


def group_by_file(
    rows: Sequence[FrameRow], base: Path
) -> list[tuple[Path, frozenset[str]]]:
    """Group the rows by their resolved corpus file, in a fixed order."""
    groups: dict[Path, set[str]] = {}
    for row in rows:
        path = resolve_corpus_file(base, row)
        if path is not None:
            groups.setdefault(path, set()).add(row[0])
    return [(path, frozenset(ids)) for path, ids in sorted(groups.items())]


def get_diff(staging: Record, corpus: Record) -> Record:
    """Return which entry keys and fields differ between two projections."""
    fields: Counter[str] = Counter()
    for key in sorted(set(staging) & set(corpus)):
        left, right = staging[key], corpus[key]
        assert isinstance(left, dict) and isinstance(right, dict)
        for name in sorted(set(left) | set(right)):
            fields[name] += left.get(name) != right.get(name)
    return {
        "keys_only_in_staging": sorted(set(staging) - set(corpus)),
        "keys_only_in_corpus": sorted(set(corpus) - set(staging)),
        "entries_differing_per_field": {n: c for n, c in sorted(fields.items()) if c},
    }


def run_identity_test(
    selection: Selection, staging: dict[str, Found], corpus: dict[str, Found]
) -> tuple[bool, dict[str, object]]:
    """Compare the papers of the overlap months found in both inputs.

    The test passes if every month has at least one paper in both inputs and
    every such paper has the same entry keys with byte-identical raw strings
    and ``contained_*`` values.
    """
    passed = True
    months: dict[str, object] = {}
    for month in IDENTITY_MONTHS:
        rows = selection.identity[month]
        both = [row[0] for row in rows if row[0] in staging and row[0] in corpus]
        bad = [pid for pid in both if staging[pid][1] != corpus[pid][1]]
        diffs = {pid: get_diff(staging[pid][1], corpus[pid][1]) for pid in bad}
        field_totals: Counter[str] = Counter()
        for diff in diffs.values():
            per_field = diff["entries_differing_per_field"]
            assert isinstance(per_field, dict)
            field_totals.update(per_field)
        months[f"{month:04d}"] = {
            "candidates": len(rows),
            "in_staging": sum(row[0] in staging for row in rows),
            "in_corpus": sum(row[0] in corpus for row in rows),
            "compared": len(both),
            "identical": len(both) - len(bad),
            "mismatch_examples": bad[:MISMATCH_EXAMPLES],
            "mismatch_diffs": {pid: diffs[pid] for pid in bad[:MISMATCH_EXAMPLES]},
            "papers_with_key_differences": sum(
                bool(d["keys_only_in_staging"] or d["keys_only_in_corpus"])
                for d in diffs.values()
            ),
            "entries_differing_per_field": dict(sorted(field_totals.items())),
        }
        passed = passed and bool(both) and not bad
    return passed, months


def load_id_file(path: Path) -> set[str]:
    """Read paper ids, one per line; blank lines and ``#`` comments are ignored."""
    ids: set[str] = set()
    for line in read_lines(path):
        text = line.strip()
        if text and not text.startswith("#"):
            ids.add(text)
    return ids


def load_excluded(label_files: Sequence[Path], id_files: Sequence[Path]) -> set[str]:
    """Read the paper ids to exclude from label files and plain id files."""
    ids: set[str] = set()
    for path in label_files:
        for line in read_lines(path):
            if line.strip():
                entry_id = get_text(json.loads(line).get("entry_id"))
                if entry_id:
                    ids.add(entry_id.split("#", 1)[0])
    for path in id_files:
        ids |= load_id_file(path)
    return ids


def write_output(out_path: Path, records: Sequence[Record]) -> tuple[str, str]:
    """Write the gzip file (fixed header, so the hash is stable).

    Returns the sha256 of the compressed file and of the uncompressed payload.
    """
    plain = hashlib.sha256()
    with (
        out_path.open("wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as gz,
    ):
        for record in records:
            line = json.dumps(record, ensure_ascii=False, sort_keys=True)
            data = line.encode("utf-8") + b"\n"
            plain.update(data)
            gz.write(data)
    packed = hashlib.sha256()
    with out_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            packed.update(block)
    return packed.hexdigest(), plain.hexdigest()


def format_size(num: int) -> str:
    """Format a byte count for people."""
    value = float(num)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if value < 1024 or unit == "GiB":
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{num} B"


def build_parser() -> argparse.ArgumentParser:
    """Build the command line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "input_root",
        type=Path,
        help="directory that directly contains the arXiv_src_*.jsonl files",
    )
    parser.add_argument(
        "--papers-tsv",
        type=Path,
        required=True,
        help="the release manifest papers.tsv (the sampling frame)",
    )
    parser.add_argument(
        "--corpus-root",
        type=Path,
        help="release corpus root with <YYYY>/<YYMM>.jsonl files (source_file "
        "is a fallback); without it only the staging files are read",
    )
    parser.add_argument(
        "--frame-first-year",
        type=int,
        default=DEFAULT_FRAME_FIRST_YEAR,
        help="first id-year of the sampling frame (default: 2000)",
    )
    parser.add_argument(
        "--frame-last-year",
        type=int,
        default=DEFAULT_FRAME_LAST_YEAR,
        help="last id-year of the sampling frame (default: 2024)",
    )
    parser.add_argument("--out-dir", type=Path, default=Path())
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--m-size", type=int, default=DEFAULT_M_SIZE)
    parser.add_argument("--floor", type=int, default=DEFAULT_FLOOR)
    parser.add_argument("--pool-per-year", type=int, default=DEFAULT_POOL_PER_YEAR)
    parser.add_argument("--pool-first-year", type=int, default=DEFAULT_POOL_FIRST_YEAR)
    parser.add_argument("--pool-last-year", type=int, default=DEFAULT_POOL_LAST_YEAR)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--exclude-file",
        type=Path,
        default=DEFAULT_EXCLUDE_FILE,
        help="paper ids never sampled (default: export_excluded_ids.txt)",
    )
    parser.add_argument(
        "--exclude-labels",
        type=Path,
        action="append",
        default=[],
        help="further labels.jsonl whose citing papers are excluded (repeatable)",
    )
    parser.add_argument(
        "--exclude-ids",
        type=Path,
        action="append",
        default=[],
        help="further text file with one paper id per line (repeatable)",
    )
    parser.add_argument(
        "--accept-gaps",
        action="store_true",
        help="do not stop when months of the frame have no readable record",
    )
    parser.add_argument("--remote", help="user@host of the HPC login node")
    return parser


def fail(message: str, code: int) -> int:
    """Print an error for people and return the exit code."""
    print(f"ERROR: {message}", file=sys.stderr)
    return code


class ExportFailureError(Exception):
    """A run that must stop with an error message and an exit code."""

    def __init__(self, message: str, code: int) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass(frozen=True)
class Settings:
    """The validated command line options of one run."""

    input_root: Path
    papers_tsv: Path
    corpus_root: Path | None
    years: YearRange
    out_dir: Path
    seed: int
    m_size: int
    floor: int
    pool_per_year: int
    pool_first_year: int
    pool_last_year: int
    workers: int
    exclude_file: Path
    exclude_labels: tuple[Path, ...]
    exclude_ids: tuple[Path, ...]
    accept_gaps: bool
    remote: str | None


def parse_settings(argv: Sequence[str] | None) -> Settings:
    """Parse the command line into settings; the worker count is at least one."""
    args = build_parser().parse_args(argv)
    return Settings(
        input_root=args.input_root,
        papers_tsv=args.papers_tsv,
        corpus_root=args.corpus_root,
        years=(args.frame_first_year, args.frame_last_year),
        out_dir=args.out_dir,
        seed=args.seed,
        m_size=args.m_size,
        floor=args.floor,
        pool_per_year=args.pool_per_year,
        pool_first_year=args.pool_first_year,
        pool_last_year=args.pool_last_year,
        workers=max(1, args.workers),
        exclude_file=args.exclude_file,
        exclude_labels=tuple(args.exclude_labels),
        exclude_ids=tuple(args.exclude_ids),
        accept_gaps=args.accept_gaps,
        remote=args.remote,
    )


def check_settings(settings: Settings) -> None:
    """Raise ExportFailureError if the options or their paths are unusable."""
    if settings.years[0] > settings.years[1]:
        raise ExportFailureError("--frame-first-year is after --frame-last-year", 1)
    if not settings.input_root.is_dir():
        raise ExportFailureError(f"{settings.input_root} is not a directory", 1)
    if not settings.papers_tsv.is_file():
        raise ExportFailureError(f"frame {settings.papers_tsv} not found", 1)
    if not settings.exclude_file.is_file():
        raise ExportFailureError(f"exclusion list {settings.exclude_file} not found", 1)


def get_strata(
    frame: Frame,
    targets: dict[str, dict[int, int]],
    selection: Selection,
    written: dict[str, Counter[int]],
) -> list[dict[str, object]]:
    """Return one manifest row per role and year with counts and weights."""
    strata: list[dict[str, object]] = []
    for role in ROLES:
        for year, target in sorted(targets[role].items()):
            eligible = frame.eligible[year]
            present = frame.present[year]
            selected = len(selection.chosen[role].get(year, []))
            done = written[role][year]
            strata.append(
                {
                    "role": role,
                    "year": year,
                    "read": frame.read[year],
                    "excluded": frame.excluded_per_year[year],
                    "eligible": eligible,
                    "present": present,
                    "target": target,
                    "selected": selected,
                    "written": done,
                    "weight": present / done if done else None,
                    "shortfall_frame": target - selected,
                    "shortfall_records": selected - done,
                }
            )
    return strata


def get_manifest_head(settings: Settings, status: str) -> Record:
    """Return the manifest keys that do not depend on how far the run got."""
    return {
        "script_version": SCRIPT_VERSION,
        "status": status,
        "seed": settings.seed,
        "sizes": {
            "m_size": settings.m_size,
            "floor": settings.floor,
            "pool_per_year": settings.pool_per_year,
            "pool_years": [settings.pool_first_year, settings.pool_last_year],
        },
    }


def get_frame_manifest(
    settings: Settings, frame: Frame, excluded: frozenset[str]
) -> Record:
    """Return the manifest section that describes the sampling frame."""
    return {
        "file": settings.papers_tsv.name,
        "bytes": frame.size,
        "sha256": frame.sha256,
        "header": frame.header,
        "years": list(settings.years),
        "rows": frame.rows,
        "malformed_rows": frame.malformed,
        "rows_without_year": frame.no_year,
        "rows_outside_years": frame.out_of_range,
        "duplicate_ids": frame.duplicates,
        "excluded_ids_listed": len(excluded),
        "excluded_ids_in_frame": frame.excluded,
        "eligible": sum(frame.eligible.values()),
        "present_eligible": sum(frame.present.values()),
        "parse_per_year": {
            str(year): dict(sorted(counts.items()))
            for year, counts in sorted(frame.parse.items())
        },
    }


def get_coverage_manifest(frame: Frame, gaps: list[int], accepted: bool) -> Record:
    """Return the manifest section that describes the coverage per month."""
    return {
        "months_in_frame": len(frame.read_per_month),
        "months_without_records": gaps,
        "gaps_accepted": bool(gaps) and accepted,
        "per_month": {
            f"{month:04d}": {
                "frame": frame.read_per_month[month],
                "present": frame.present_per_month[month],
            }
            for month in sorted(frame.read_per_month)
        },
    }


def write_failed_manifest(
    settings: Settings,
    frame: Frame,
    excluded: frozenset[str],
    gaps: list[int],
    identity: Record,
    resolution: Counter[str],
) -> None:
    """Write the manifest of a run that stopped at the coverage check.

    It holds the frame, the gap list, the identity test diagnostics and the
    corpus resolution counted over all frame papers that staging lacks. The
    resolution is a diagnostic only; no record was written.
    """
    manifest = {
        **get_manifest_head(settings, STATUS_FAILED),
        "failure": "coverage gaps",
        "frame": get_frame_manifest(settings, frame, excluded),
        "coverage": get_coverage_manifest(frame, gaps, False),
        "identity_test": identity,
        "corpus": {
            "used": False,
            "resolution_of_frame_papers_not_in_staging": {
                name: resolution[name]
                for name in (RESOLVE_MONTH, RESOLVE_SOURCE_FILE, RESOLVE_UNRESOLVED)
            },
        },
        "papers_written": 0,
    }
    settings.out_dir.mkdir(parents=True, exist_ok=True)
    path = settings.out_dir / (OUTPUT_NAME + MANIFEST_SUFFIX)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote the failure manifest {path}", file=sys.stderr)


@dataclass(frozen=True)
class IdentityOutcome:
    """The result of the staging scan and the identity test of the corpus."""

    staging_ids: Totals
    report: Record
    use_corpus: bool


@dataclass(frozen=True)
class RecordSources:
    """What the staging scan and the corpus scan returned for the chosen papers."""

    staging: Totals
    corpus: Totals
    corpus_files: list[tuple[Path, frozenset[str]]]
    resolution: Counter[str]


@dataclass(frozen=True)
class Output:
    """The records to write and the counts that the manifest reports about them."""

    records: list[Record]
    written: dict[str, Counter[int]]
    per_source: dict[str, Counter[str]]
    year_mismatch: int


def find_input_files(settings: Settings) -> tuple[list[Path], dict[str, list[str]]]:
    """Return the staging files and the skipped names, after the schema check.

    Raises
    ------
    ExportFailureError:
        Is raised if no staging file is found or the files do not have the
        flat staging layout.
    """
    files, skipped = find_files(settings.input_root)
    for reason, names in skipped.items():
        print(f"skipped {len(names)} ({reason}): {names[:3]} ...", file=sys.stderr)
    if not files:
        hint = ""
        if (settings.input_root / "dataset").is_dir():
            hint = f" Did you mean {settings.input_root / 'dataset'}?"
        raise ExportFailureError(
            f"no non-empty arXiv_src_*.jsonl[.gz] file directly in "
            f"{settings.input_root}.{hint}",
            1,
        )
    try:
        check_schema(files)
    except LayoutError as error:
        raise ExportFailureError(
            f"the input does not look like the flat staging files: {error}", 2
        ) from error
    return files, skipped


def load_frame(settings: Settings) -> tuple[frozenset[str], Frame, Path | None]:
    """Count the frame and return the excluded ids, the frame and the corpus base.

    The frame is counted and checked before any record is read.

    Raises
    ------
    ExportFailureError:
        Is raised if the frame or the corpus root is not usable.
    """
    extra = load_excluded(settings.exclude_labels, settings.exclude_ids)
    excluded = frozenset(load_id_file(settings.exclude_file) | extra)
    try:
        frame = count_frame(settings.papers_tsv, excluded, settings.years)
    except LayoutError as error:
        raise ExportFailureError(f"the frame is not usable: {error}", 2) from error
    if not frame.excluded:
        raise ExportFailureError(
            "no excluded paper id occurs in the frame; wrong frame?", 2
        )
    base: Path | None = None
    if settings.corpus_root is not None:
        try:
            base = resolve_corpus_root(settings.corpus_root)
        except LayoutError as error:
            raise ExportFailureError(str(error), 2) from error
    return excluded, frame, base


def run_identity_phase(
    settings: Settings, excluded: frozenset[str], files: list[Path], base: Path | None
) -> IdentityOutcome:
    """Scan the staging files for the test papers and run the identity test.

    The test papers come from the frame alone, so this runs first and decides
    whether the corpus counts as a source of records. Without a corpus root
    the test is not run.

    Raises
    ------
    ExportFailureError:
        Is raised if too many staging records do not match the schema.
    """
    no_targets: dict[str, dict[int, int]] = {role: {} for role in ROLES}
    tests = [
        row
        for chosen in select_from_frame(
            settings.papers_tsv,
            excluded,
            settings.seed,
            no_targets,
            lambda row: True,
            settings.years,
        ).identity.values()
        for row in chosen
    ]
    test_ids = frozenset(row[0] for row in tests)
    staging_ids = run_scans(
        scan_staging, [(f, test_ids) for f in files], settings.workers
    )
    if staging_ids.lines and staging_ids.skipped / staging_ids.lines > (
        MAX_SKIPPED_SHARE
    ):
        raise ExportFailureError(
            f"{staging_ids.skipped} of {staging_ids.lines} staging records did not "
            "match the schema",
            2,
        )
    if base is None:
        report: Record = {"run": False, "passed": False, "months": {}}
        return IdentityOutcome(staging_ids, report, False)
    test_scan = run_scans(scan_corpus, group_by_file(tests, base), settings.workers)
    identity_selection = Selection()
    for row in tests:
        identity_selection.identity[row[1]].append(row)
    passed, months = run_identity_test(
        identity_selection, staging_ids.found, test_scan.found
    )
    print(f"identity test passed: {passed}", file=sys.stderr)
    report = {"run": True, "passed": passed, "months": months}
    return IdentityOutcome(staging_ids, report, passed)


def check_coverage(
    settings: Settings,
    frame: Frame,
    excluded: frozenset[str],
    identity: IdentityOutcome,
    base: Path | None,
) -> tuple[IsPresent, list[int]]:
    """Intersect the frame with the readable records and check the coverage.

    Returns
    -------
    is_present: IsPresent
        Tells whether the record of a frame row is readable.
    gaps: list[int]
        The months of the frame without any readable record.

    Raises
    ------
    ExportFailureError:
        Is raised, after the failure manifest is written, if there are gaps
        and they are not accepted.
    """
    staging_ids = identity.staging_ids
    is_present = make_presence(staging_ids.ids, base if identity.use_corpus else None)
    count_present(settings.papers_tsv, excluded, frame, is_present, settings.years)
    gaps = get_gap_months(frame)
    if not gaps:
        return is_present, gaps
    shown = ", ".join(f"{m:04d}" for m in gaps)
    print(
        f"COVERAGE GAP: {len(gaps)} months of the frame have no readable "
        f"record (YYMM): {shown}",
        file=sys.stderr,
    )
    if settings.accept_gaps:
        return is_present, gaps
    missing_rows = [
        row
        for row in iter_frame_rows(settings.papers_tsv, Frame(), None, settings.years)
        if row is not None and row[0] not in staging_ids.ids
    ]
    failed_resolution = (
        count_resolution(missing_rows, base) if base is not None else Counter()
    )
    write_failed_manifest(
        settings, frame, excluded, gaps, identity.report, failed_resolution
    )
    raise ExportFailureError(
        "coverage gaps; fix the inputs (identity test passed: "
        f"{identity.use_corpus}) or pass --accept-gaps to export without them",
        EXIT_GAPS,
    )


def select_papers(
    settings: Settings,
    frame: Frame,
    excluded: frozenset[str],
    is_present: IsPresent,
) -> tuple[dict[str, dict[int, int]], Selection]:
    """Allocate the targets per role and year and select the papers.

    Raises
    ------
    ExportFailureError:
        Is raised if the sizes cannot be allocated.
    """
    try:
        m_targets = allocate(dict(frame.present), settings.m_size, settings.floor)
    except ValueError as error:
        raise ExportFailureError(str(error), 1) from error
    pool_years = range(settings.pool_first_year, settings.pool_last_year + 1)
    targets = {
        ROLE_M: m_targets,
        ROLE_POOL: {year: settings.pool_per_year for year in pool_years},
    }
    selection = select_from_frame(
        settings.papers_tsv,
        excluded,
        settings.seed,
        targets,
        is_present,
        settings.years,
    )
    return targets, selection


def get_chosen_rows(
    selection: Selection,
) -> tuple[dict[str, list[str]], dict[str, FrameRow]]:
    """Return the roles of each chosen paper and its frame row, both by id."""
    roles_of: dict[str, list[str]] = {}
    rows: dict[str, FrameRow] = {}
    for role in ROLES:
        for chosen in selection.chosen[role].values():
            for row in chosen:
                roles_of.setdefault(row[0], []).append(role)
                rows[row[0]] = row
    return roles_of, rows


def read_records(
    settings: Settings,
    files: list[Path],
    rows: dict[str, FrameRow],
    base: Path | None,
    use_corpus: bool,
) -> RecordSources:
    """Read the chosen papers from staging first, then from the corpus.

    The corpus is read only for what staging lacks, and only if the identity
    test passed. The resolution count is a diagnostic only.
    """
    wanted = frozenset(rows)
    staging = run_scans(scan_staging, [(f, wanted) for f in files], settings.workers)
    corpus = Totals()
    corpus_files: list[tuple[Path, frozenset[str]]] = []
    resolution: Counter[str] = Counter()
    if base is not None:
        missing = [row for pid, row in rows.items() if pid not in staging.found]
        resolution = count_resolution(missing, base)
        if use_corpus:
            corpus_files = group_by_file(missing, base)
            corpus = run_scans(scan_corpus, corpus_files, settings.workers)
    return RecordSources(staging, corpus, corpus_files, resolution)


def build_output(
    frame: Frame,
    roles_of: dict[str, list[str]],
    rows: dict[str, FrameRow],
    sources: RecordSources,
) -> Output:
    """Build one record per paper with its roles, source and weights."""
    written: dict[str, Counter[int]] = {role: Counter() for role in ROLES}
    per_source: dict[str, Counter[str]] = {
        SOURCE_STAGING: Counter(),
        SOURCE_CORPUS: Counter(),
    }
    year_mismatch = 0
    records: list[Record] = []
    for paper_id in sorted(roles_of):
        _, month, year, parse, _ = rows[paper_id]
        if paper_id in sources.staging.found:
            found, source = sources.staging.found[paper_id], SOURCE_STAGING
        elif paper_id in sources.corpus.found:
            found, source = sources.corpus.found[paper_id], SOURCE_CORPUS
        else:
            continue
        year_mismatch += get_year(paper_id) not in (None, year)
        per_source[source]["papers"] += 1
        per_source[source]["entries"] += len(found[1])
        per_source[source]["ids_stripped_entries"] += found[2]
        for role in roles_of[paper_id]:
            written[role][year] += 1
        records.append(
            {
                **found[0],
                "year": year,
                "month": month,
                "parse": parse,
                "source": source,
                "roles": roles_of[paper_id],
            }
        )
    weights = {
        role: {year: frame.present[year] / n for year, n in written[role].items() if n}
        for role in ROLES
    }
    for record in records:
        roles, of_year = record["roles"], record["year"]
        assert isinstance(roles, list) and isinstance(of_year, int)
        record["weights"] = {role: weights[role][of_year] for role in roles}
    return Output(records, written, per_source, year_mismatch)


def warn_about_shortfalls(strata: list[dict[str, object]], staging: Totals) -> None:
    """Warn about strata that are short and about matcher output in staging."""
    for stratum in strata:
        if stratum["shortfall_frame"] or stratum["shortfall_records"]:
            print(f"WARNING: shortfall {stratum}", file=sys.stderr)
    if staging.ids_nonempty:
        print(
            f"WARNING: {staging.ids_nonempty} staging entries carry a non-empty "
            "'ids' field (matcher output). It was not copied.",
            file=sys.stderr,
        )


def get_staging_manifest(
    files: list[Path],
    skipped: dict[str, list[str]],
    staging: Totals,
    frame: Frame,
) -> Record:
    """Return the manifest section that describes the staging files."""
    absent = [year for year in sorted(frame.read) if not staging.papers[year]]
    return {
        "files": [{"name": f.name, "bytes": f.stat().st_size} for f in files],
        "skipped_files": {reason: len(names) for reason, names in skipped.items()},
        "lines": staging.lines,
        "skipped_lines": staging.skipped,
        "duplicate_wanted_records": staging.duplicates,
        "papers_per_year": {str(y): n for y, n in sorted(staging.papers.items())},
        "entries_per_year": {str(y): n for y, n in sorted(staging.entries.items())},
        "id_in_string_per_year": {str(y): n for y, n in sorted(staging.either.items())},
        "ids_nonempty_entries": staging.ids_nonempty,
        "schema_keys_seen": dict(sorted(staging.keys.items())),
        "discipline_location": dict(sorted(staging.discipline.items())),
        "frame_years_absent": absent,
        "file_year_prefixes": sorted(
            {y for f in files if (y := get_prefix_year(f.name))}
        ),
    }


def get_corpus_manifest(sources: RecordSources, base: Path | None) -> Record:
    """Return the manifest section that describes the use of the corpus."""
    return {
        "used": bool(sources.corpus_files),
        "resolution": {
            name: sources.resolution[name]
            for name in (RESOLVE_MONTH, RESOLVE_SOURCE_FILE, RESOLVE_UNRESOLVED)
        },
        "files": [
            {"name": str(path.relative_to(base)), "bytes": path.stat().st_size}
            for path, _ in sources.corpus_files
            if base is not None and path.is_file()
        ],
        "duplicate_wanted_records": sources.corpus.duplicates,
        "schema_keys_seen": dict(sorted(sources.corpus.keys.items())),
    }


def print_summary(
    settings: Settings,
    frame: Frame,
    m_targets: dict[int, int],
    output: Output,
    out_path: Path,
    sha_packed: str,
) -> None:
    """Print the table per year and how to copy the result to another machine."""
    written = output.written
    size = out_path.stat().st_size
    print("year  present  M_target  M_written  pool_written")
    for year in sorted(frame.read):
        print(
            f"{year}  {frame.present[year]:7d}  {m_targets.get(year, 0):8d}"
            f"  {written[ROLE_M][year]:9d}  {written[ROLE_POOL][year]:12d}"
        )
    target = f"{settings.remote}:" if settings.remote else "USER@HOST:"
    remote_dir = out_path.resolve().parent
    print(f"\nWrote {out_path} ({format_size(size)}, sha256 {sha_packed})")
    print("Run this on your own machine to copy the result:")
    print(
        f"  rsync -avP {target}{remote_dir}/{OUTPUT_NAME} "
        f"{target}{remote_dir}/{OUTPUT_NAME + MANIFEST_SUFFIX} ./"
    )
    print(f"Expected size: {format_size(size)} ({size} bytes)")


def run_export(settings: Settings) -> None:
    """Run all steps of the export in order.

    Raises
    ------
    ExportFailureError:
        Is raised by the step that finds the run cannot go on.
    """
    files, skipped = find_input_files(settings)
    excluded, frame, base = load_frame(settings)
    identity = run_identity_phase(settings, excluded, files, base)
    is_present, gaps = check_coverage(settings, frame, excluded, identity, base)
    targets, selection = select_papers(settings, frame, excluded, is_present)
    roles_of, rows = get_chosen_rows(selection)
    print(
        f"frame: {frame.rows} rows, {sum(frame.eligible.values())} eligible, "
        f"{sum(frame.present.values())} present, {frame.excluded} excluded; "
        f"{len(rows)} papers wanted",
        file=sys.stderr,
    )
    sources = read_records(settings, files, rows, base, identity.use_corpus)
    output = build_output(frame, roles_of, rows, sources)
    strata = get_strata(frame, targets, selection, output.written)
    warn_about_shortfalls(strata, sources.staging)

    settings.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = settings.out_dir / OUTPUT_NAME
    sha_packed, sha_plain = write_output(out_path, output.records)
    manifest = {
        **get_manifest_head(settings, STATUS_OK),
        "frame": get_frame_manifest(settings, frame, excluded),
        "coverage": get_coverage_manifest(frame, gaps, settings.accept_gaps),
        "strata": strata,
        "staging": get_staging_manifest(files, skipped, sources.staging, frame),
        "identity_test": identity.report,
        "corpus": get_corpus_manifest(sources, base),
        "per_source": {
            source: dict(sorted(counts.items()))
            for source, counts in output.per_source.items()
        },
        "year_mismatch_id_vs_month": output.year_mismatch,
        "papers_written": len(output.records),
        "output_file": OUTPUT_NAME,
        "output_bytes": out_path.stat().st_size,
        "output_sha256": sha_packed,
        "payload_sha256": sha_plain,
    }
    manifest_path = settings.out_dir / (OUTPUT_NAME + MANIFEST_SUFFIX)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print_summary(settings, frame, targets[ROLE_M], output, out_path, sha_packed)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the export and return the exit code."""
    try:
        settings = parse_settings(argv)
        check_settings(settings)
        run_export(settings)
    except ExportFailureError as failure:
        return fail(failure.message, failure.code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
