"""Describe the reference strings of sampled unarXive papers, by hand.

This tool answers the question: what do the bibliography entries of arXiv
papers look like? It labels every entry with the rule axes of
``citematch.evaluation.citation_type_rules`` (form, identifier kind, a rule-based
guess of the type of the cited work) and reads the discipline of the citing
paper from its metadata. It then reports the weighted share of each class
with a paper-cluster bootstrap interval. It is not part of the pipeline.

Input: unarXive chunk files (one paper per line, with ``bib_entries`` and
``metadata.discipline``), for example the output of ``SamplePapers.py``.
With ``--refs-per-paper K`` only K entries of each paper are looked at, chosen
by a seeded hash; each looked-at entry then weighs ``n_refs / K``, so that the
shares describe all references of the corpus and not the average paper.

Optionally a language model labels the target type of a subsample, with a
fixed number of entries per rule-predicted class (``--llm-per-stratum``). The
answers go through the caching extraction client. Without ``--endpoint`` the
tool runs in cache-only mode, and a missing answer stops it with an error;
the key is read from the environment variable of the extraction step and
nowhere else. If ``--hand-table`` is given, the shares of the rule-based
target guess are also corrected with that table (see ``calibrate_shares``).

Every entry also carries the year and the era of its citing paper (the year
directory of the chunk; the era is early up to ``SILVER_ERA_LAST_EARLY_YEAR``
and recent after it) and, if the paper record holds them, its ``roles``,
``parse`` and ``source``. The report gives the era axis and every axis inside
each era. With ``--design-role R`` only the papers of role R enter the
report and the entry list, and the weight of an entry is its Horvitz-Thompson
weight times the design weight of its paper for role R (the ``weights``
field of an HPC export); the years of ``--exclude-years`` are left out.

Output: one JSON report, a JSONL file with the labels of all entries, and, if
a subsample was drawn, a blinded CSV sheet for the hand check plus a JSON key
that maps the sheet items back to the entries.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from citematch.core.config import ExtractParams
from citematch.core.constants import (
    PROMPT_VERSION,
    SILVER_ERA_EARLY,
    SILVER_ERA_LAST_EARLY_YEAR,
    SILVER_ERA_RECENT,
    SINGLE_STRATUM,
    UNKNOWN_DISCIPLINE,
)
from citematch.core.contracts import (
    ConfigError,
    EntryId,
    ExtractionClient,
    RecordFormatError,
)
from citematch.evaluation.citation_sampling import (
    SampledEntry,
    build_handcheck_rows,
    get_entry_weight,
    select_refs_per_paper,
    select_stratified_subsample,
)
from citematch.evaluation.citation_shares import (
    HandCheckTable,
    ShareRecord,
    ShareTable,
    estimate_calibrated_shares,
    estimate_shares,
)
from citematch.evaluation.citation_type_rules import (
    EntryForm,
    IdentifierKind,
    RuleLabel,
    TargetType,
    classify_entry,
    label_with_llm,
)
from citematch.evaluation.sampling import get_chunk_year
from citematch.linking.extract import CachingExtractionClient, make_http_client
from citematch.storage.jsonl import open_atomic_text

DEFAULT_BOOTSTRAP = 1000
DEFAULT_SEED = 1
DEFAULT_WORKERS = 8
ERAS = (SILVER_ERA_EARLY, SILVER_ERA_RECENT)


@dataclasses.dataclass(frozen=True)
class PaperInfo:
    """What the tool knows about a citing paper beyond its entries.

    Attributes
    ----------
    year:
        The ``year`` field of the paper, else the year of its chunk (see
        ``get_chunk_year``), or ``None`` if neither is known.
    roles:
        The sample roles of the paper (``M``, ``pool``), empty if none.
    weights:
        The design weight of the paper per role, empty if none.
    parse:
        The parse the paper text comes from, or ``None``.
    source:
        The file set the paper was read from, or ``None``.
    """

    year: int | None
    roles: tuple[str, ...]
    weights: Mapping[str, float]
    parse: str | None
    source: str | None

    @property
    def era(self) -> str | None:
        """Return the era of the paper, early up to the boundary year."""
        if self.year is None:
            return None
        if self.year <= SILVER_ERA_LAST_EARLY_YEAR:
            return SILVER_ERA_EARLY
        return SILVER_ERA_RECENT


def read_paper_info(chunks: Sequence[Path]) -> dict[str, PaperInfo]:
    """Return the year, roles, design weights, parse and source of every paper.

    Raises
    ------
    RecordFormatError:
        If ``roles`` is not a list of strings or ``weights`` not a mapping of
        role to number.
    """
    info: dict[str, PaperInfo] = {}
    for chunk in chunks:
        try:
            chunk_year: int | None = int(get_chunk_year(chunk))
        except ConfigError:
            chunk_year = None
        with chunk.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                paper = json.loads(line)
                roles = paper.get("roles") or []
                weights = paper.get("weights") or {}
                if not isinstance(roles, list) or not all(
                    isinstance(r, str) for r in roles
                ):
                    raise RecordFormatError(chunk, line_no, "roles is not a list")
                if not isinstance(weights, dict) or not all(
                    isinstance(w, int | float) for w in weights.values()
                ):
                    raise RecordFormatError(chunk, line_no, "weights is not a map")
                parse, source = paper.get("parse"), paper.get("source")
                year = paper.get("year")
                info[str(paper.get("paper_id"))] = PaperInfo(
                    year if isinstance(year, int) else chunk_year,
                    tuple(roles),
                    {str(k): float(v) for k, v in weights.items()},
                    parse if isinstance(parse, str) else None,
                    source if isinstance(source, str) else None,
                )
    return info


def apply_design_weights(
    entries: Sequence[SampledEntry],
    info: Mapping[str, PaperInfo],
    role: str,
    excluded_years: frozenset[int],
) -> list[SampledEntry]:
    """Keep the entries of the papers of one role and weight them by design.

    The new weight is the Horvitz-Thompson weight of the entry times the
    design weight of its paper for ``role``. Papers outside the role and
    papers of an excluded year are dropped.

    Raises
    ------
    ConfigError:
        If a paper of the role has no design weight for it.
    """
    kept: list[SampledEntry] = []
    for e in entries:
        paper = info[e.paper_id]
        if role not in paper.roles or paper.year in excluded_years:
            continue
        if role not in paper.weights:
            raise ConfigError(f"paper {e.paper_id} has no design weight for {role}")
        kept.append(dataclasses.replace(e, weight=e.weight * paper.weights[role]))
    return kept


def read_papers(
    chunks: Sequence[Path], refs_per_paper: int | None, seed: int
) -> list[SampledEntry]:
    """Read the entries of all papers of ``chunks`` with their weights.

    Blank entries are skipped (``count_blank_entries`` counts them). A paper
    without any usable entry gives none.

    Raises
    ------
    RecordFormatError:
        If a line is not a JSON object with a ``paper_id`` and a dictionary
        ``bib_entries`` (or none).
    """
    entries: list[SampledEntry] = []
    for chunk in chunks:
        with chunk.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, start=1):
                if line.strip():
                    entries.extend(
                        _read_paper(chunk, line_no, line, refs_per_paper, seed)
                    )
    return entries


def count_blank_entries(chunks: Sequence[Path]) -> int:
    """Count the bibliography entries that ``read_papers`` skips as blank.

    These are entries without a non-blank ``bib_entry_raw`` string. They
    explain why the tool sees fewer entries than a plain count of
    ``bib_entries`` does.
    """
    blank = 0
    for chunk in chunks:
        with chunk.open(encoding="utf-8") as stream:
            for line in stream:
                paper = json.loads(line) if line.strip() else None
                bib = paper.get("bib_entries") if isinstance(paper, dict) else None
                for entry in (bib or {}).values():
                    raw = (
                        entry.get("bib_entry_raw") if isinstance(entry, dict) else None
                    )
                    blank += not (isinstance(raw, str) and raw.strip())
    return blank


def _read_paper(
    chunk: Path, line_no: int, line: str, refs_per_paper: int | None, seed: int
) -> list[SampledEntry]:
    """Turn one chunk line into the entries of one paper."""
    paper = json.loads(line)
    paper_id = paper.get("paper_id") if isinstance(paper, dict) else None
    if not isinstance(paper_id, str) or not paper_id:
        raise RecordFormatError(chunk, line_no, "missing or invalid paper_id")
    bib = paper.get("bib_entries") or {}
    if not isinstance(bib, dict):
        raise RecordFormatError(chunk, line_no, "bib_entries is not a dictionary")
    metadata = paper.get("metadata")
    discipline = metadata.get("discipline") if isinstance(metadata, dict) else None
    texts: dict[EntryId, str] = {}
    for key, entry in bib.items():
        raw = entry.get("bib_entry_raw") if isinstance(entry, dict) else None
        if isinstance(raw, str) and raw.strip():
            texts[EntryId(f"{paper_id}#{key}")] = raw
    if not texts:
        return []
    chosen = list(texts)
    if refs_per_paper is not None:
        chosen = select_refs_per_paper(chosen, refs_per_paper, seed)
    weight = get_entry_weight(len(bib), len(chosen))
    return [
        SampledEntry(
            e,
            paper_id,
            texts[e],
            discipline if isinstance(discipline, str) else None,
            weight,
        )
        for e in chosen
    ]


def _table_dict(table: ShareTable) -> dict[str, dict[str, float]]:
    return {
        name: {"share": e.share, "low": e.low, "high": e.high}
        for name, e in table.estimates.items()
    }


def _axis(
    entries: Sequence[SampledEntry],
    value_of: Callable[[SampledEntry], str],
    classes: Sequence[str],
    n_boot: int,
    seed: int,
) -> dict[str, object]:
    """Estimate the shares of one axis over all entries."""
    records = [
        ShareRecord(e.paper_id, SINGLE_STRATUM, e.weight, value_of(e)) for e in entries
    ]
    table = estimate_shares(records, classes, n_boot, seed)
    return {
        "shares": _table_dict(table),
        "valid_replicates": table.valid_replicates,
    }


def _form_by_discipline(
    entries: Sequence[SampledEntry], labels: Mapping[EntryId, RuleLabel]
) -> dict[str, dict[str, float]]:
    """Return the weighted form shares inside each discipline."""
    weights: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for e in entries:
        weights[e.discipline or UNKNOWN_DISCIPLINE][labels[e.entry_id].form] += e.weight
    return {
        d: {f: w / sum(per.values()) for f, w in sorted(per.items())}
        for d, per in sorted(weights.items())
    }


def _era_report(
    entries: Sequence[SampledEntry],
    labels: Mapping[EntryId, RuleLabel],
    info: Mapping[str, PaperInfo],
    n_boot: int,
    seed: int,
) -> dict[str, object]:
    """Return the era axis and the main axes inside each era."""
    by_era: dict[str, object] = {}
    for era in ERAS:
        part = [e for e in entries if info[e.paper_id].era == era]
        if not part:
            continue
        by_era[era] = {
            "n_papers": len({e.paper_id for e in part}),
            "n_entries": len(part),
            "weight": sum(e.weight for e in part),
            "form": _axis(
                part,
                lambda e: labels[e.entry_id].form,
                [f.value for f in EntryForm],
                n_boot,
                seed,
            ),
            "identifier": _axis(
                part,
                lambda e: labels[e.entry_id].identifier,
                [i.value for i in IdentifierKind],
                n_boot,
                seed,
            ),
            "rule_target": _axis(
                part,
                lambda e: labels[e.entry_id].target,
                [t.value for t in TargetType],
                n_boot,
                seed,
            ),
        }
    return {
        "era": _axis(
            entries, lambda e: str(info[e.paper_id].era), ERAS, n_boot, seed
        ),
        "by_era": by_era,
    }


def draw_subsample(
    entries: Sequence[SampledEntry],
    labels: Mapping[EntryId, RuleLabel],
    per_stratum: int,
    seed: int,
) -> list[EntryId]:
    """Draw the stratified subsample; the strata are the rule-based guesses."""
    strata = {e.entry_id: labels[e.entry_id].target.value for e in entries}
    return select_stratified_subsample(strata, per_stratum, seed)


def label_subsample(
    entries: Sequence[SampledEntry],
    labels: Mapping[EntryId, RuleLabel],
    per_stratum: int,
    seed: int,
    client: ExtractionClient,
    model: str,
    workers: int,
) -> tuple[dict[EntryId, TargetType], list[EntryId]]:
    """Draw the stratified subsample and let the model label it.

    The strata are the rule-based target guesses. Returns the model labels
    and the drawn entry ids.
    """
    chosen = draw_subsample(entries, labels, per_stratum, seed)
    raw = {e.entry_id: e.raw for e in entries}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        answers = list(
            pool.map(lambda i: label_with_llm(client, model, raw[i]), chosen)
        )
    return dict(zip(chosen, answers, strict=True)), chosen


def build_report(
    entries: Sequence[SampledEntry],
    labels: Mapping[EntryId, RuleLabel],
    llm_labels: Mapping[EntryId, TargetType],
    hand_table: HandCheckTable | None,
    n_boot: int,
    seed: int,
    info: Mapping[str, PaperInfo] | None = None,
) -> dict[str, object]:
    """Compute the report: shares of every axis, optional model and calibrated.

    With ``info`` the report also holds the era axis and, in ``by_era``, the
    form, identifier and rule target shares inside each era.
    """
    disciplines = sorted({e.discipline or UNKNOWN_DISCIPLINE for e in entries})
    targets = [t.value for t in TargetType]
    report: dict[str, object] = {
        "n_papers": len({e.paper_id for e in entries}),
        "n_entries": len(entries),
        "form": _axis(
            entries,
            lambda e: labels[e.entry_id].form,
            [f.value for f in EntryForm],
            n_boot,
            seed,
        ),
        "identifier": _axis(
            entries,
            lambda e: labels[e.entry_id].identifier,
            [i.value for i in IdentifierKind],
            n_boot,
            seed,
        ),
        "discipline": _axis(
            entries,
            lambda e: e.discipline or UNKNOWN_DISCIPLINE,
            disciplines,
            n_boot,
            seed,
        ),
        "rule_target": _axis(
            entries, lambda e: labels[e.entry_id].target, targets, n_boot, seed
        ),
        "form_by_discipline": _form_by_discipline(entries, labels),
    }
    if info is not None and all(info[e.paper_id].year for e in entries):
        report.update(_era_report(entries, labels, info, n_boot, seed))
    if llm_labels:
        records = [
            ShareRecord(
                e.paper_id,
                labels[e.entry_id].target.value,
                e.weight,
                llm_labels[e.entry_id].value if e.entry_id in llm_labels else None,
            )
            for e in entries
        ]
        table = estimate_shares(records, targets, n_boot, seed)
        report["llm_target"] = {
            "shares": _table_dict(table),
            "valid_replicates": table.valid_replicates,
            "n_labelled": len(llm_labels),
        }
    if hand_table is not None:
        records = [
            ShareRecord(
                e.paper_id, SINGLE_STRATUM, e.weight, labels[e.entry_id].target.value
            )
            for e in entries
        ]
        calibrated = estimate_calibrated_shares(
            records, hand_table, targets, n_boot, seed
        )
        report["calibrated_target"] = {
            "shares": _table_dict(calibrated),
            "valid_replicates": calibrated.valid_replicates,
        }
    return report


def write_outputs(
    out_dir: Path,
    entries: Sequence[SampledEntry],
    labels: Mapping[EntryId, RuleLabel],
    llm_labels: Mapping[EntryId, TargetType],
    drawn: Sequence[EntryId],
    report: Mapping[str, object],
    seed: int,
    info: Mapping[str, PaperInfo] | None = None,
) -> None:
    """Write the report, the entry labels, and the sheet with its key.

    With ``info`` every entry row also holds the year, era, roles, parse and
    source of its paper.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    with open_atomic_text(out_dir / "report.json") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    with open_atomic_text(out_dir / "entries.jsonl") as stream:
        for e in entries:
            rule = labels[e.entry_id]
            llm = llm_labels.get(e.entry_id)
            row: dict[str, object] = {
                "entry_id": e.entry_id,
                "paper_id": e.paper_id,
                "discipline": e.discipline,
                "weight": e.weight,
                "form": rule.form.value,
                "identifier": rule.identifier.value,
                "rule_target": rule.target.value,
                "llm_target": llm.value if llm else None,
            }
            if info is not None:
                paper = info[e.paper_id]
                row.update(
                    year=paper.year,
                    era=paper.era,
                    roles=list(paper.roles),
                    parse=paper.parse,
                    source=paper.source,
                )
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if not drawn:
        return
    by_id = {e.entry_id: e for e in entries}
    rows = build_handcheck_rows([by_id[i] for i in drawn], seed)
    with open_atomic_text(out_dir / "handcheck_sheet.csv") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item", "raw", "true_type"])
        for sheet_row in rows:
            writer.writerow([sheet_row.item, sheet_row.raw, ""])
    with open_atomic_text(out_dir / "handcheck_key.json") as stream:
        key = {
            str(r.item): {
                "entry_id": r.entry_id,
                "rule_target": labels[r.entry_id].target.value,
                "llm_target": (
                    llm_labels[r.entry_id].value if r.entry_id in llm_labels else None
                ),
            }
            for r in rows
        }
        json.dump(key, stream, ensure_ascii=False, indent=1)
        stream.write("\n")


def read_hand_table(path: Path) -> dict[str, dict[str, int]]:
    """Read the hand-check table: ``{predicted: {true: count}}`` as JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ConfigError(f"{path} is not a JSON object")
    return {str(k): {str(c): int(n) for c, n in row.items()} for k, row in data.items()}


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser of the tool."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--chunks", type=Path, nargs="+", required=True, help="unarXive chunk files"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--refs-per-paper", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP)
    parser.add_argument("--llm-per-stratum", type=int, default=0)
    parser.add_argument("--model", default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--endpoint", default=None, help="omit for cache-only mode")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        "--sheet-only",
        action="store_true",
        help="draw the --llm-per-stratum subsample and write the blinded sheet "
        "without asking the model, so that judges can label it independently",
    )
    parser.add_argument("--hand-table", type=Path, default=None)
    parser.add_argument(
        "--design-role",
        default=None,
        help="weight by the design weight of this role and keep only its papers",
    )
    parser.add_argument(
        "--exclude-years",
        type=int,
        nargs="+",
        default=[],
        help="years left out of the report with --design-role",
    )
    return parser


def make_client(args: argparse.Namespace) -> ExtractionClient:
    """Build the caching client; cache-only without an endpoint."""
    if args.model is None or args.cache_dir is None:
        raise ConfigError("--model and --cache-dir are required with --llm-per-stratum")
    params = ExtractParams(
        PROMPT_VERSION, args.model, args.cache_dir, args.endpoint, args.workers
    )
    inner = make_http_client(params) if args.endpoint else None
    return CachingExtractionClient(args.cache_dir, inner)


def main(argv: Sequence[str]) -> int:
    """Classify the entries, label the subsample and write the outputs."""
    args = build_parser().parse_args(argv)
    entries = read_papers(args.chunks, args.refs_per_paper, args.seed)
    info = read_paper_info(args.chunks)
    if args.design_role is not None:
        entries = apply_design_weights(
            entries, info, args.design_role, frozenset(args.exclude_years)
        )
    elif args.exclude_years:
        raise ConfigError("--exclude-years needs --design-role")
    labels = {e.entry_id: classify_entry(e.raw) for e in entries}
    llm_labels: dict[EntryId, TargetType] = {}
    drawn: list[EntryId] = []
    if args.sheet_only:
        if args.llm_per_stratum <= 0:
            raise ConfigError("--sheet-only needs --llm-per-stratum above zero")
        drawn = draw_subsample(entries, labels, args.llm_per_stratum, args.seed)
    elif args.llm_per_stratum > 0:
        llm_labels, drawn = label_subsample(
            entries,
            labels,
            args.llm_per_stratum,
            args.seed,
            make_client(args),
            args.model,
            args.workers,
        )
    hand_table = read_hand_table(args.hand_table) if args.hand_table else None
    report = build_report(
        entries, labels, llm_labels, hand_table, args.bootstrap, args.seed, info
    )
    report["n_blank_entries_skipped"] = count_blank_entries(args.chunks)
    if args.design_role is not None:
        report["design_role"] = args.design_role
        report["excluded_years"] = sorted(args.exclude_years)
    write_outputs(
        args.out_dir, entries, labels, llm_labels, drawn, report, args.seed, info
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
