"""Build the judged stratum of real references that three blind judges label, by hand.

This tool answers the question: how well does the pipeline do on the kinds of
reference that the identifier-masked set cannot cover (the old title-less
style, books, theses, reports, web pages and natural negatives)? It is not
part of the pipeline. The author labels nothing: the labels come from three
independent judges (language models or other readers) that search OpenAlex.

Phase 1, ``select``: read sampled unarXive chunks, keep the entries that a
rule flag marks (see ``citematch.core.constants.HAND_FLAG_QUOTAS``) and that
carry no arXiv id and no DOI (also not in the structured fields, and not in a
``--resolved`` file, so that no entry of the silver set is on the sheet), and
leave out the papers of the development split of ``SamplePapers.py`` (the sample
seed is ``--sample-seed``, default ``--seed``; ``--keep-dev-papers`` turns it
off) and take a quota per flag by keyed hash (the lowest keys of the purpose
``hand-<flag>``, at most ``HAND_MAX_PER_PAPER`` per
paper). With ``--era-quotas`` the quota of every flag is split equally across
the year bins of ``HAND_ERA_BINS`` (by the year of the citing paper; a short
bin yields all it has, and nothing is moved to another bin; a paper outside
every bin is not selected). The output directory gets ``sheet.jsonl`` (item
id and raw string only, in an order that is a keyed hash and hides the
flags), ``JUDGE_README.md``
(the instructions for a judge), ``key.jsonl`` (item id, entry, flag and rule
labels; never given to a judge) and ``manifest.json``.

Phase 2, ``merge``: read the answer files of the three judges (JSONL, one
``{"item_id": ..., "verdict": ...}`` per item; the verdict is an OpenAlex id
``W...``, ``ABSENT`` or ``UNSURE``). An item is kept only if all three judges
gave the same verdict: a work id gives a positive, ``ABSENT`` a negative of the
class N2. Disagreements, including a single ``UNSURE``, and unanimous
``UNSURE`` are excluded; the disagreements are written out with the verdicts.
The output directory gets the kept entries in the layout of dev207
(``in/<year>/hand.jsonl``, ``gold/labels.jsonl``), ``strata.jsonl`` in the
format that ``tools/evaluation/EvaluateStrata.py`` reads (a positive has the
rule target as its class, a negative the class N2), ``disagreements.jsonl`` and
``agreement.json`` with the judge-agreement statistics.

Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from citematch.core.constants import (
    ARXIV_DOI_ID_PREFIX,
    ARXIV_HINT,
    DOI_HINT,
    HAND_ERA_BINS,
    HAND_FLAG_BOOK_CHAPTER,
    HAND_FLAG_NEGATIVE_CUE,
    HAND_FLAG_OLD_STYLE,
    HAND_FLAG_QUOTAS,
    HAND_FLAG_REPORT,
    HAND_FLAG_THESIS,
    HAND_FLAG_WEB,
    HAND_JUDGE_COUNT,
    HAND_MAX_PER_PAPER,
    HAND_PURPOSE_PREFIX,
    HAND_PURPOSE_SHEET,
    HAND_VERDICT_ABSENT,
    HAND_VERDICT_UNSURE,
    STRATA_NEGATIVE_CLASS,
)
from citematch.core.contracts import (
    ConfigError,
    CorpusHash,
    EntryId,
    GoldLabel,
    KeyScheme,
    OpenAlexId,
    RecordFormatError,
    TantivyIndex,
    WorkKey,
)
from citematch.core.keyed_hash import get_key
from citematch.core.text import normalise_arxiv_id, normalise_doi
from citematch.evaluation.citation_type_rules import (
    EntryForm,
    IdentifierKind,
    TargetType,
    classify_entry,
)
from citematch.evaluation.sampling import Split, get_chunk_year, get_split
from citematch.storage import index_store
from citematch.storage.jsonl import open_atomic_text, read_resolved, write_labels

SHEET_NAME = "sheet.jsonl"
KEY_NAME = "key.jsonl"
README_NAME = "JUDGE_README.md"
MANIFEST_NAME = "manifest.json"

_ELIGIBLE_FORMS = frozenset(
    {EntryForm.TITLED, EntryForm.TITLELESS_JOURNAL, EntryForm.AUTHOR_OR_VENUE_ONLY}
)
_WORK_ID = re.compile(r"(?:https?://openalex\.org/)?(W\d+)", re.IGNORECASE)
_RARE_TARGET_FLAGS = {
    TargetType.UNPUBLISHED: HAND_FLAG_NEGATIVE_CUE,
    TargetType.THESIS: HAND_FLAG_THESIS,
    TargetType.REPORT: HAND_FLAG_REPORT,
    TargetType.BOOK_CHAPTER: HAND_FLAG_BOOK_CHAPTER,
    TargetType.SOFTWARE_DATA_WEB: HAND_FLAG_WEB,
}

_JUDGE_README = """# Instructions for a judge

You get `sheet.jsonl`: one JSON object per line with an `item_id` and the raw
text `raw` of one bibliography entry of an arXiv paper. For every item decide
which work in OpenAlex the entry cites.

## How to look

Use only the public OpenAlex API and your own reading. Do not read any other
file of this repository and do not look at the output of any program that
matches references.

- Search by title words: `https://api.openalex.org/works?search=<words>&per-page=10`
- Search the title field: `https://api.openalex.org/works?filter=title.search:<words>`
- Narrow by year or author: add `,publication_year:<year>` to the filter, or
  open the author with `https://api.openalex.org/authors?search=<name>`.
- Open one work: `https://api.openalex.org/works/W<number>`

## What to answer

One JSON object per item, one per line, in a file of your own:

    {"item_id": "H001", "verdict": "W2741809807"}

The verdict is exactly one of:

- the OpenAlex id `W...` of the work that the entry cites. If the entry cites
  a work that exists both as a preprint and as a journal article, give the
  version that the entry's venue and year name; if it names none, give the
  journal article.
- `ABSENT`: the work is not in OpenAlex. Answer it only after at least three
  different searches (the title, the first author with the year, the venue
  words) found no matching work. A thesis, report, book or web page can be
  in OpenAlex, so look for them as carefully as for an article.
- `UNSURE`: two or more works fit equally well, or the string is too
  damaged to tell.

Answer every item. Do not guess an id you have not opened: a wrong id and a
correct one are treated alike, and a disagreement removes the item.
"""


@dataclass(frozen=True)
class HandEntry:
    """One reference string that may go on the sheet.

    Attributes
    ----------
    entry_id:
        The identifier of the entry (``paper_id#bib_key``).
    paper_id, bib_key:
        The two parts of the entry id.
    year:
        The year directory of the chunk that holds the paper.
    raw:
        The raw reference string.
    contained_arxiv_ids, contained_links:
        The fields of the unarXive entry of the same names, passed through.
    form, target:
        The rule labels of the string.
    flag:
        The flag the entry counts for (the first applicable one), or ``None``
        if no flag applies.
    roles, parse, source:
        The sample roles, the parse and the file set of the citing paper,
        where the paper record holds them.
    """

    entry_id: EntryId
    paper_id: str
    bib_key: str
    year: str
    raw: str
    contained_arxiv_ids: tuple[str, ...]
    contained_links: tuple[str, ...]
    form: EntryForm
    target: TargetType
    flag: str | None
    roles: tuple[str, ...] = ()
    parse: str | None = None
    source: str | None = None


def get_era_bin(
    year: str, bins: Sequence[tuple[str, int, int]] = HAND_ERA_BINS
) -> str | None:
    """Return the name of the year bin of a citing paper, or ``None``."""
    for name, first, last in bins:
        if first <= int(year) <= last:
            return name
    return None


def split_quota(quota: int, parts: int) -> list[int]:
    """Split a quota into ``parts`` near-equal parts; the first get the rest.

    Raises
    ------
    ConfigError:
        If ``parts`` is below 1.
    """
    if parts < 1:
        raise ConfigError("a quota needs at least one part")
    base, rest = divmod(quota, parts)
    return [base + (1 if n < rest else 0) for n in range(parts)]


def get_cell_quotas(
    quotas: Sequence[tuple[str, int]],
    bins: Sequence[tuple[str, int, int]] | None,
) -> list[tuple[str, str | None, int]]:
    """Return the quota of every flag, or of every flag and year bin."""
    if bins is None:
        return [(flag, None, quota) for flag, quota in quotas]
    return [
        (flag, name, part)
        for flag, quota in quotas
        for (name, _, _), part in zip(bins, split_quota(quota, len(bins)), strict=True)
    ]


def get_flag(form: EntryForm, target: TargetType) -> str | None:
    """Return the first flag, in the order of the quotas, that applies.

    The rare target types and the unpublished cue come first, because they are
    the scarce ones; the old title-less style is the last flag.
    """
    rare = _RARE_TARGET_FLAGS.get(target)
    if rare is not None:
        return rare
    if form is EntryForm.TITLELESS_JOURNAL:
        return HAND_FLAG_OLD_STYLE
    return None


def _string_list(value: object, field: str) -> tuple[str, ...]:
    """Return the strings of a list field; the dictionary items give their text."""
    if not isinstance(value, list):
        return ()
    out: list[str] = []
    for item in value:
        text = item.get(field) if isinstance(item, dict) else item
        if isinstance(text, str):
            out.append(text)
    return tuple(out)


def carries_id(entry: HandEntry) -> bool:
    """Return whether the structured fields of the entry hold a DOI or arXiv id."""
    return any(DOI_HINT.search(url) for url in entry.contained_links) or any(
        ARXIV_HINT.search(item) for item in entry.contained_arxiv_ids
    )


def read_resolved_ids(paths: Sequence[Path]) -> frozenset[str]:
    """Return the ids of all entries that the ``resolve_ids`` files name.

    These entries carry a resolvable identifier, so the silver set covers them.
    """
    return frozenset(r.entry_id for path in paths for r in read_resolved(path))


def read_entries(
    chunks: Sequence[Path], resolved_ids: frozenset[str] = frozenset()
) -> list[HandEntry]:
    """Read every eligible entry of the chunks.

    An entry is eligible if it carries no arXiv id and no DOI, in the raw
    string or the structured fields, and is not in ``resolved_ids`` (the
    masked set covers those), and its form is a single reference of one of the forms
    ``titled``, ``titleless_journal`` or ``author_or_venue_only``.

    Raises
    ------
    RecordFormatError:
        If a line has no ``paper_id`` or its ``bib_entries`` is not a
        dictionary.
    """
    entries: list[HandEntry] = []
    for chunk in chunks:
        year = get_chunk_year(chunk)
        with chunk.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                paper = json.loads(line)
                paper_id = paper.get("paper_id") if isinstance(paper, dict) else None
                bib = paper.get("bib_entries") if isinstance(paper, dict) else None
                if not isinstance(paper_id, str) or not paper_id:
                    raise RecordFormatError(chunk, line_no, "missing paper_id")
                if bib is not None and not isinstance(bib, dict):
                    raise RecordFormatError(chunk, line_no, "bad bib_entries")
                roles = _string_list(paper.get("roles"), "")
                parse, source = paper.get("parse"), paper.get("source")
                for key, entry in (bib or {}).items():
                    if not isinstance(entry, dict):
                        continue
                    raw = entry.get("bib_entry_raw")
                    if not isinstance(raw, str) or not raw.strip():
                        continue
                    label = classify_entry(raw)
                    if (
                        label.identifier is not IdentifierKind.NONE
                        or label.form not in _ELIGIBLE_FORMS
                    ):
                        continue
                    candidate = HandEntry(
                        EntryId(f"{paper_id}#{key}"),
                        paper_id,
                        key,
                        year,
                        raw,
                        _string_list(entry.get("contained_arXiv_ids"), "id"),
                        _string_list(entry.get("contained_links"), "url"),
                        label.form,
                        label.target,
                        get_flag(label.form, label.target),
                        roles,
                        parse if isinstance(parse, str) else None,
                        source if isinstance(source, str) else None,
                    )
                    if candidate.entry_id in resolved_ids or carries_id(candidate):
                        continue
                    entries.append(candidate)
    return entries


def drop_dev_papers(
    entries: Iterable[HandEntry], sample_seed: int
) -> list[HandEntry]:
    """Return the entries of the papers that are not in the development split.

    The split is the one of ``SamplePapers.py`` (the keyed hash of the sample
    seed and the paper id). The development papers are the ones the pipeline
    is tuned on, so a judged item from them would not measure anything.
    """
    return [e for e in entries if get_split(sample_seed, e.paper_id) is not Split.DEV]


def select_entries(
    entries: Iterable[HandEntry],
    seed: int,
    quotas: Sequence[tuple[str, int]] = HAND_FLAG_QUOTAS,
    max_per_paper: int = HAND_MAX_PER_PAPER,
    bins: Sequence[tuple[str, int, int]] | None = None,
) -> list[HandEntry]:
    """Take the quota of every flag, by the lowest keyed hash.

    The candidates of a flag are ordered by the key of the purpose
    ``hand-<flag>`` and the entry id, and taken in that order, skipping an
    entry whose paper already has ``max_per_paper`` entries on the sheet. The
    result depends on the set of entries only, not on their order. A flag
    with fewer candidates than its quota yields all it has. With ``bins`` the
    quota of a flag is split across the year bins (see ``get_cell_quotas``),
    each bin draws from its own candidates, and an entry outside every bin is
    never taken.
    """
    by_cell: dict[tuple[str, str | None], list[HandEntry]] = defaultdict(list)
    for entry in entries:
        if entry.flag is not None:
            cell = get_era_bin(entry.year, bins) if bins is not None else None
            if bins is None or cell is not None:
                by_cell[(entry.flag, cell)].append(entry)
    per_paper: Counter[str] = Counter()
    chosen: list[HandEntry] = []
    for flag, cell, quota in get_cell_quotas(quotas, bins):
        purpose = HAND_PURPOSE_PREFIX + flag
        taken = 0
        for entry in sorted(
            by_cell.get((flag, cell), ()),
            key=lambda e: get_key(seed, purpose, e.entry_id),
        ):
            if taken >= quota:
                break
            if per_paper[entry.paper_id] < max_per_paper:
                per_paper[entry.paper_id] += 1
                chosen.append(entry)
                taken += 1
    return chosen


def order_sheet(
    selected: Iterable[HandEntry], seed: int
) -> list[tuple[str, HandEntry]]:
    """Give the items their sheet ids, in an order that hides the flags."""
    ordered = sorted(
        selected, key=lambda e: get_key(seed, HAND_PURPOSE_SHEET, e.entry_id)
    )
    return [(f"H{n:03d}", e) for n, e in enumerate(ordered, start=1)]


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    with open_atomic_text(path) as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def write_sheet(
    out_dir: Path,
    items: Sequence[tuple[str, HandEntry]],
    seed: int,
    quotas: Sequence[tuple[str, int]],
    bins: Sequence[tuple[str, int, int]] | None = None,
) -> None:
    """Write the blind sheet, the judge instructions, the key and the manifest.

    With ``bins`` the manifest also gives the quota, count and shortfall of
    every flag and year bin. The key always names the year bin of
    ``HAND_ERA_BINS`` (or ``None``) and the roles, parse and source.

    Raises
    ------
    ConfigError:
        If the directory already holds a sheet.
    """
    if (out_dir / SHEET_NAME).exists():
        raise ConfigError(f"{out_dir} already holds a sheet")
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / KEY_NAME, (
        {
            "item_id": item, "entry_id": e.entry_id, "paper_id": e.paper_id,
            "bib_key": e.bib_key, "year": e.year, "raw": e.raw,
            "contained_arXiv_ids": list(e.contained_arxiv_ids),
            "contained_links": list(e.contained_links),
            "flag": e.flag, "form": e.form.value, "target": e.target.value,
            "era_bin": get_era_bin(e.year), "roles": list(e.roles),
            "parse": e.parse, "source": e.source,
        }
        for item, e in items
    ))  # fmt: skip
    with open_atomic_text(out_dir / README_NAME) as stream:
        stream.write(_JUDGE_README)
    counts = Counter(e.flag for _, e in items)
    manifest = {
        "seed": seed,
        "items": len(items),
        "quotas": dict(quotas),
        "counts": {flag: counts.get(flag, 0) for flag, _ in quotas},
        "shortfalls": {
            flag: quota - counts.get(flag, 0)
            for flag, quota in quotas
            if counts.get(flag, 0) < quota
        },
    }
    if bins is not None:
        cells = Counter((e.flag, get_era_bin(e.year, bins)) for _, e in items)
        cell_quotas = get_cell_quotas(quotas, bins)
        manifest["era_bins"] = {
            "bins": {name: [first, last] for name, first, last in bins},
            "quotas": {f"{f}|{b}": q for f, b, q in cell_quotas},
            "counts": {f"{f}|{b}": cells.get((f, b), 0) for f, b, _ in cell_quotas},
            "shortfalls": {
                f"{f}|{b}": q - cells.get((f, b), 0)
                for f, b, q in cell_quotas
                if cells.get((f, b), 0) < q
            },
        }
    with open_atomic_text(out_dir / MANIFEST_NAME) as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    # The sheet is written last, so its presence marks a finished selection.
    _write_jsonl(
        out_dir / SHEET_NAME, ({"item_id": item, "raw": e.raw} for item, e in items)
    )


# ------------------------------------------------------------------- phase 2


def parse_verdict(text: str) -> str | None:
    """Return the normal form of a verdict, or ``None`` if it is not valid.

    The normal form is ``W<digits>``, ``ABSENT`` or ``UNSURE``; an OpenAlex
    URL is reduced to its work id.
    """
    word = text.strip()
    if word.upper() in (HAND_VERDICT_ABSENT, HAND_VERDICT_UNSURE):
        return word.upper()
    match = _WORK_ID.fullmatch(word)
    return match.group(1).upper() if match else None


def read_judge_file(path: Path, item_ids: frozenset[str]) -> dict[str, str]:
    """Read the verdicts of one judge.

    Raises
    ------
    RecordFormatError:
        If a line is not valid, an item is unknown or repeated, or an item of
        the sheet has no verdict.
    """
    verdicts: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            item, verdict = str(raw["item_id"]), parse_verdict(str(raw["verdict"]))
        except (ValueError, KeyError, TypeError) as error:
            raise RecordFormatError(path, number, "bad verdict line") from error
        if verdict is None or item not in item_ids or item in verdicts:
            raise RecordFormatError(path, number, f"invalid answer for {item!r}")
        verdicts[item] = verdict
    missing = sorted(item_ids - verdicts.keys())
    if missing:
        raise RecordFormatError(path, 0, f"no verdict for {missing[:3]} and more")
    return verdicts


def read_key(path: Path) -> dict[str, dict[str, object]]:
    """Read the key file into a dictionary by item id."""
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    return {str(r["item_id"]): r for r in rows}


def fleiss_kappa(ratings: Sequence[Sequence[str]]) -> float | None:
    """Return Fleiss' kappa for items with equally many raters, or ``None``.

    The categories are the distinct verdict strings. ``None`` means that the
    chance agreement is 1, so the kappa is undefined.
    """
    n_items, n_raters = len(ratings), len(ratings[0])
    totals: Counter[str] = Counter()
    observed = 0.0
    for row in ratings:
        counts = Counter(row)
        totals.update(counts)
        observed += (sum(c * c for c in counts.values()) - n_raters) / (
            n_raters * (n_raters - 1)
        )
    observed /= n_items
    chance = sum((c / (n_items * n_raters)) ** 2 for c in totals.values())
    if chance >= 1.0:
        return None
    return (observed - chance) / (1.0 - chance)


def _category(verdict: str) -> str:
    """Reduce a verdict to ``WORK``, ``ABSENT`` or ``UNSURE``."""
    if verdict in (HAND_VERDICT_ABSENT, HAND_VERDICT_UNSURE):
        return verdict
    return "WORK"


def get_version_classes(index: TantivyIndex, work_ids: Iterable[str]) -> dict[str, str]:
    """Map each work id to one representative of its version class.

    Two works are versions of each other if the index holds records that carry
    the same DOI or arXiv id (the preprint and the journal record; a DOI of
    the form ``10.48550/arxiv.X`` also counts as the arXiv id ``X``), as
    ``BuildSilverSet.py --index`` computes them. The classes are the connected
    components of that relation over the given ids and their twins; the
    representative is the smallest id in numeric order. An id that the index
    does not hold is its own class.
    """
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for work_id in sorted(set(work_ids)):
        find(work_id)
        work = index_store.find_by_work_id(index, OpenAlexId(work_id))
        if work is None:
            continue
        values: set[str] = set()
        for raw_id in (work.doi, work.arxiv_id):
            if raw_id:
                is_doi = raw_id.startswith("10.")
                value = normalise_doi(raw_id) if is_doi else normalise_arxiv_id(raw_id)
                values.add(value)
                if value.startswith(ARXIV_DOI_ID_PREFIX):
                    values.add(normalise_arxiv_id(value[len(ARXIV_DOI_ID_PREFIX) :]))
        for value in sorted(values):
            for twin in index_store.find_all_by_identifier(index, value):
                parent[find(twin.work_id)] = find(work_id)
    groups: dict[str, list[str]] = defaultdict(list)
    for item in list(parent):
        groups[find(item)].append(item)
    return {
        member: min(members, key=lambda w: int(w[1:]))
        for members in groups.values()
        for member in members
    }


def merge_verdicts(
    key: Mapping[str, Mapping[str, object]],
    judges: Mapping[str, Mapping[str, str]],
    version_class: Mapping[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, str]], dict[str, object]]:
    """Apply the unanimity rule and compute the agreement statistics.

    With ``version_class`` (work id to representative), two work ids of the
    same version class count as equal; the kept verdict is then the one of the
    first judge by name. Without it only equal ids agree.

    Returns
    -------
    tuple:
        The kept verdict per item (a work id or ``ABSENT``), the disagreeing
        items with each judge's verdict, and the statistics.
    """
    names = sorted(judges)
    classes = version_class or {}
    originals = judges
    judges = {
        name: {i: classes.get(v, v) for i, v in verdicts.items()}
        for name, verdicts in judges.items()
    }
    kept: dict[str, str] = {}
    disagreed: dict[str, dict[str, str]] = {}
    unsure: list[str] = []
    for item in sorted(key):
        votes = {name: judges[name][item] for name in names}
        distinct = set(votes.values())
        if len(distinct) > 1:
            disagreed[item] = votes
        elif distinct == {HAND_VERDICT_UNSURE}:
            unsure.append(item)
        else:
            kept[item] = originals[names[0]][item]
    items = sorted(key)
    pairwise = {
        f"{a}|{b}": sum(judges[a][i] == judges[b][i] for i in items) / len(items)
        for a, b in combinations(names, 2)
    }
    by_flag: dict[str, dict[str, int]] = {}
    for item in items:
        row = by_flag.setdefault(
            str(key[item]["flag"]), {
                "items": 0,
                "kept": 0,
                "disagreed": 0,
                **{f"agree_{a}|{b}": 0 for a, b in combinations(names, 2)},
            }
        )
        row["items"] += 1
        row["kept"] += item in kept
        row["disagreed"] += item in disagreed
        for a, b in combinations(names, 2):
            row[f"agree_{a}|{b}"] += judges[a][item] == judges[b][item]
    stats: dict[str, object] = {
        "judges": names,
        "items": len(items),
        "unanimous": len(kept) + len(unsure),
        "unanimous_share": (len(kept) + len(unsure)) / len(items),
        "kept_positive": sum(v != HAND_VERDICT_ABSENT for v in kept.values()),
        "kept_negative": sum(v == HAND_VERDICT_ABSENT for v in kept.values()),
        "unanimous_unsure": len(unsure),
        "disagreements": len(disagreed),
        "pairwise_agreement": pairwise,
        "version_aware": version_class is not None,
        "fleiss_kappa": fleiss_kappa([[judges[n][i] for n in names] for i in items]),
        "fleiss_kappa_categories": fleiss_kappa(
            [[_category(judges[n][i]) for n in names] for i in items]
        ),
        "by_flag": by_flag,
    }
    return kept, disagreed, stats


def write_merged(
    out_dir: Path,
    key: Mapping[str, Mapping[str, object]],
    kept: Mapping[str, str],
    disagreed: Mapping[str, Mapping[str, str]],
    stats: Mapping[str, object],
) -> None:
    """Write the benchmark layout, the strata file and the reports."""
    papers: dict[tuple[str, str], dict[str, object]] = {}
    labels: list[GoldLabel] = []
    strata: list[dict[str, object]] = []
    for item in sorted(kept, key=lambda i: str(key[i]["entry_id"])):
        row, verdict = key[item], kept[item]
        entry_id = EntryId(str(row["entry_id"]))
        bib = papers.setdefault((str(row["year"]), str(row["paper_id"])), {})
        bib[str(row["bib_key"])] = {
            "bib_entry_raw": row["raw"],
            # The key holds the texts only; the chunk format of unarXive (and
            # of the prep step) wants a list of objects.
            "contained_arXiv_ids": [
                {"id": t} for t in _string_list(row["contained_arXiv_ids"], "id")
            ],
            "contained_links": [
                {"url": t} for t in _string_list(row["contained_links"], "url")
            ],
            "ids": dict.fromkeys(
                ("open_alex_id", "sem_open_alex_id", "pubmed_id", "pmc_id", "doi",
                 "arxiv_id"), ""
            ),
        }  # fmt: skip
        if verdict == HAND_VERDICT_ABSENT:
            stratum = STRATA_NEGATIVE_CLASS
        else:
            stratum = str(row["target"])
            labels.append(GoldLabel(entry_id, WorkKey(KeyScheme.OPENALEX, verdict)))
        strata.append(
            {
                "entry_id": entry_id,
                "class": stratum,
                "axes": {"form": row["form"], "flag": row["flag"]},
            }
        )
    for year in sorted({y for y, _ in papers}):
        (out_dir / "in" / year).mkdir(parents=True, exist_ok=True)
        _write_jsonl(
            out_dir / "in" / year / "hand.jsonl",
            (
                {"paper_id": p, "bib_entries": bib}
                for (y, p), bib in sorted(papers.items())
                if y == year
            ),
        )
    (out_dir / "gold").mkdir(parents=True, exist_ok=True)
    write_labels(out_dir / "gold" / "labels.jsonl", labels)
    _write_jsonl(out_dir / "strata.jsonl", strata)
    _write_jsonl(
        out_dir / "disagreements.jsonl",
        (
            {"item_id": i, "entry_id": key[i]["entry_id"], "raw": key[i]["raw"],
             "verdicts": disagreed[i]}
            for i in sorted(disagreed)
        ),
    )  # fmt: skip
    with open_atomic_text(out_dir / "agreement.json") as stream:
        json.dump(stats, stream, indent=2)
        stream.write("\n")


def find_chunks(inputs: Sequence[Path]) -> list[Path]:
    """Expand directories to the ``*.jsonl`` chunks below them, sorted."""
    chunks: list[Path] = []
    for path in inputs:
        chunks.extend(sorted(path.rglob("*.jsonl")) if path.is_dir() else [path])
    return chunks


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser of the tool."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    select = sub.add_parser("select", help="phase 1: write the blind sheet")
    select.add_argument("inputs", nargs="+", type=Path, help="chunks or directories")
    select.add_argument("--out", "--out-dir", type=Path, required=True)
    select.add_argument("--seed", type=int, required=True)
    select.add_argument(
        "--resolved",
        nargs="*",
        type=Path,
        default=[],
        help="resolved.jsonl files; their entries are left off the sheet",
    )
    select.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="seed of SamplePapers.py (default: --seed); papers of its dev split "
        "are left off the sheet",
    )
    select.add_argument(
        "--keep-dev-papers",
        action="store_true",
        help="do not drop the papers of the development split",
    )
    select.add_argument(
        "--era-quotas",
        action="store_true",
        help="split each flag quota equally across the year bins of HAND_ERA_BINS",
    )
    merge = sub.add_parser("merge", help="phase 2: merge the judge files")
    merge.add_argument("judges", nargs=HAND_JUDGE_COUNT, type=Path)
    merge.add_argument("--key", type=Path, required=True, help="key.jsonl of phase 1")
    merge.add_argument("--out", "--out-dir", type=Path, required=True)
    merge.add_argument(
        "--index", type=Path, default=None,
        help="search index; with it, work ids of one version class agree",
    )  # fmt: skip
    merge.add_argument(
        "--corpus-hash", default=None, help="corpus hash of --index (required with it)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run phase 1 or phase 2."""
    args = build_parser().parse_args(argv)
    if args.command == "select":
        resolved_ids = read_resolved_ids(args.resolved)
        entries = read_entries(find_chunks(args.inputs), resolved_ids)
        if not args.keep_dev_papers:
            sample_seed = args.seed if args.sample_seed is None else args.sample_seed
            entries = drop_dev_papers(entries, sample_seed)
        bins = HAND_ERA_BINS if args.era_quotas else None
        selected = select_entries(
            entries, args.seed, HAND_FLAG_QUOTAS, HAND_MAX_PER_PAPER, bins
        )
        write_sheet(
            args.out,
            order_sheet(selected, args.seed),
            args.seed,
            HAND_FLAG_QUOTAS,
            bins,
        )
        return 0
    key = read_key(args.key)
    judges = {
        path.stem: read_judge_file(path, frozenset(key)) for path in args.judges
    }
    if len(judges) != HAND_JUDGE_COUNT:
        raise ConfigError("the judge files need three different names")
    version_class = None
    if args.index is not None:
        if args.corpus_hash is None:
            raise ConfigError("--index needs --corpus-hash")
        index = index_store.load_index(args.index, CorpusHash(args.corpus_hash))
        version_class = get_version_classes(
            index, (v for j in judges.values() for v in j.values() if v[0] == "W")
        )
    kept, disagreed, stats = merge_verdicts(key, judges, version_class)
    write_merged(args.out, key, kept, disagreed, stats)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
