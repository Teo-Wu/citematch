"""Count the correct links under both judging modes for the thesis figures.

This is a by-hand tool. The figures of the thesis show the version-aware
judgement only; the strict judgement goes into the text. This tool writes the
exact per-entry counts of both modes, in total and per citation type, for
every variant that a record's figures draw, to ``evaluation/judging-modes.json``
and ``evaluation/judging-modes.txt`` of the record.

``steps`` and ``extractors`` score the labelled entries of the silver test part
again, like ``PlotSilver.py type-outcomes``: the entries and decisions of each
run, the gold labels, the version classes and the buckets of the record, no
alias map. A reference is correct if its decision is linked and the judge says
so; strict means the identity of the gold work, version-aware also accepts its
versions. ``synthetic`` reads the counts of ``evaluation/synthetic-score.json``
of the synthetic run, which holds both modes.

``roles`` splits the same per-entry scoring by the role of the entry in the
silver sample (``M`` or ``pool``) and writes ``tables/m-only.{txt,json}``; its
``all`` group is asserted to reproduce the committed totals.

The tool holds its own logic and imports no other tool.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from citematch.core.contracts import DecisionStatus, InvariantError
from citematch.evaluation.scoring import (
    build_judge,
    read_scoring_buckets,
    score,
)
from citematch.storage.jsonl import (
    read_bib_entries,
    read_decisions,
    read_labels,
    read_version_classes,
)

# The chain directory of a pipeline directory of the extractor records.
CHAIN = "chain_exact_title+title_bm25+biblio"
# The variants of the step ablation, as in the record's figure, top to bottom.
STEP_VARIANTS = ("exact_title", "title_bm25", "biblio")
# The extractors of the synthetic score file.
SYNTH_ARMS = ("gemma", "llama", "grobid")
OUT_JSON = Path("evaluation/judging-modes.json")
OUT_TXT = Path("evaluation/judging-modes.txt")
ROLE_GROUPS = ("M", "pool-only", "all")
# First year of the late era inside the role split.
LATE_ERA_START = 2015


@dataclass(frozen=True)
class ModeCounts:
    """The references of a set and the correct ones under both modes."""

    n: int = 0
    version_aware: int = 0
    strict: int = 0

    def __add__(self, other: ModeCounts) -> ModeCounts:
        """Return the sum of the counts."""
        return ModeCounts(
            self.n + other.n,
            self.version_aware + other.version_aware,
            self.strict + other.strict,
        )

    def as_json(self) -> dict[str, int | float]:
        """Return the counts with the shares in percent."""
        return {
            "n": self.n,
            "version_aware": self.version_aware,
            "strict": self.strict,
            "version_aware_pct": round(100 * self.version_aware / self.n, 2),
            "strict_pct": round(100 * self.strict / self.n, 2),
        }


@dataclass(frozen=True)
class ScoringFiles:
    """The files that score a run: gold, version classes, types and buckets."""

    labels: Path
    classes: Path
    entry_classes: Path
    buckets: Path
    version_groups: Path


def read_entry_classes(path: Path) -> dict[str, str]:
    """Return the citation type of every entry of a ``strata.jsonl``."""
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {str(row["entry_id"]): str(row["class"]) for row in rows}


@dataclass(frozen=True)
class EntryOutcome:
    """The result of one reference: citation type, status and both judgements."""

    class_name: str
    status: DecisionStatus
    is_version_correct: bool
    is_strict_correct: bool


def entry_outcomes(
    pipeline: Path, chain: Path | None, files: ScoringFiles, split: str = "test"
) -> dict[str, EntryOutcome]:
    """Score every labelled reference of a run and return the outcome per entry.

    Parameters
    ----------
    pipeline:
        The pipeline directory whose ``prep/*/<split>/entries.jsonl`` are the
        references.
    chain:
        The directory whose ``*/<split>/decisions.jsonl`` are the decisions;
        ``None`` for the chain directory below ``pipeline``.
    files:
        The scoring files.
    split:
        The split directory of the chunks.

    Raises
    ------
    InvariantError:
        If the decisions do not cover exactly the entries, or an entry has no
        citation type.
    """
    gold = read_labels(files.labels)
    scoring = read_scoring_buckets(files.buckets, files.version_groups)
    judge = build_judge(gold, read_version_classes(files.classes), scoring, None)
    labelled = {label.entry_id for label in gold}
    root = chain if chain is not None else pipeline / CHAIN
    entries = [
        entry
        for path in sorted(pipeline.glob(f"prep/*/{split}/entries.jsonl"))
        for entry in read_bib_entries(path)
        if entry.entry_id in labelled
    ]
    decisions = [
        decision
        for path in sorted(root.glob(f"*/{split}/decisions.jsonl"))
        for decision in read_decisions(path)
        if decision.entry_id in labelled
    ]
    if {d.entry_id for d in decisions} != {e.entry_id for e in entries}:
        raise InvariantError("the decisions do not cover exactly the entries")
    class_of = read_entry_classes(files.entry_classes)
    status_of = {d.entry_id: d.status for d in decisions}
    outcomes: dict[str, EntryOutcome] = {}
    for row in score(entries, decisions, judge):
        name = class_of.get(str(row.entry_id))
        if name is None:
            raise InvariantError(f"entry {row.entry_id} has no citation type")
        status = status_of[row.entry_id]
        ok = status is DecisionStatus.OK
        outcomes[str(row.entry_id)] = EntryOutcome(
            name, status, ok and row.is_version_correct, ok and row.is_strict_correct
        )
    return outcomes


def count_modes(
    pipeline: Path, chain: Path | None, files: ScoringFiles, split: str = "test"
) -> dict[str, ModeCounts]:
    """Count the correct links per citation type under both modes.

    The arguments and errors are those of :func:`entry_outcomes`.
    """
    counts: dict[str, ModeCounts] = {}
    for outcome in entry_outcomes(pipeline, chain, files, split).values():
        step = ModeCounts(
            1, int(outcome.is_version_correct), int(outcome.is_strict_correct)
        )
        counts[outcome.class_name] = counts.get(outcome.class_name, ModeCounts()) + step
    return counts


def total(counts: dict[str, ModeCounts]) -> ModeCounts:
    """Return the counts over all citation types."""
    result = ModeCounts()
    for item in counts.values():
        result = result + item
    return result


def variant_block(counts: dict[str, ModeCounts]) -> dict[str, object]:
    """Return the JSON block of one variant: the total and the types."""
    return {
        "all": total(counts).as_json(),
        "types": {name: counts[name].as_json() for name in sorted(counts)},
    }


def steps_report(
    record: Path, production: Path, files: ScoringFiles
) -> dict[str, object]:
    """Return the blocks of the step ablation: each step alone and the chain."""
    variants = {
        variant: variant_block(
            count_modes(production, record / "pipeline" / variant, files)
        )
        for variant in STEP_VARIANTS
    }
    variants["production"] = variant_block(count_modes(production, None, files))
    return {"set": "silver test part, kept positives", "variants": variants}


def extractors_report(
    bars: Sequence[tuple[str, Path]], files: ScoringFiles
) -> dict[str, object]:
    """Return the blocks of the extractors, each in the production chain."""
    return {
        "set": "silver test part, kept positives",
        "variants": {
            label: variant_block(count_modes(path, None, files)) for label, path in bars
        },
    }


def synthetic_report(record: Path) -> dict[str, object]:
    """Return the blocks of the synthetic run from its score file.

    Only the present references have a correct count; the links on the absent
    references are all wrong in both modes.
    """
    score_file = json.loads(
        (record / "evaluation/synthetic-score.json").read_text(encoding="utf-8")
    )
    variants = {}
    for key in SYNTH_ARMS:
        present = score_file["arms"][key]["present"]
        types: dict[str, ModeCounts] = {}
        for cell, item in present["type_bin"].items():
            name = cell.split("|")[0]
            types[name] = types.get(name, ModeCounts()) + ModeCounts(
                item["n"], item["correct"], item["correct_strict"]
            )
        overall = present["overall"]["all"]
        whole = ModeCounts(overall["n"], overall["correct"], overall["correct_strict"])
        if whole != total(types):
            raise InvariantError(f"{key}: types do not add up to the overall row")
        variants[key] = {
            "all": whole.as_json(),
            "types": {name: types[name].as_json() for name in sorted(types)},
        }
    return {"set": "synthetic set, present references", "variants": variants}


def format_text(report: dict[str, object]) -> str:
    """Return the report as a table: one line per variant and type."""
    lines = [
        f"Correct links, version-aware and strict: {report['set']}",
        "",
        f"{'variant':28} {'type':20} {'n':>7} {'version-aware':>15} {'strict':>15}",
    ]
    variants = report["variants"]
    assert isinstance(variants, dict)
    for variant, block in variants.items():
        rows = [("all", block["all"]), *block["types"].items()]
        for name, item in rows:
            lines.append(
                f"{variant:28} {name:20} {item['n']:>7,} "
                f"{item['version_aware']:>7,} {item['version_aware_pct']:>6.2f} % "
                f"{item['strict']:>7,} {item['strict_pct']:>6.2f} %"
            )
    return "\n".join(lines) + "\n"


def write_report(record: Path, report: dict[str, object]) -> None:
    """Write ``judging-modes.json`` and ``judging-modes.txt`` into the record."""
    (record / OUT_JSON).write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (record / OUT_TXT).write_text(format_text(report), encoding="utf-8")


@dataclass(frozen=True)
class Tally:
    """The references of a set by outcome, under both judging modes.

    ``wrong`` and ``strict_wrong`` count linked references that the judge
    rejects; ``unlinked`` and ``error`` do not depend on the mode.
    """

    n: int = 0
    correct: int = 0
    wrong: int = 0
    strict_correct: int = 0
    strict_wrong: int = 0
    unlinked: int = 0
    error: int = 0

    def add(self, outcome: EntryOutcome) -> Tally:
        """Return the tally with one more reference."""
        linked = outcome.status is DecisionStatus.OK
        return Tally(
            self.n + 1,
            self.correct + int(outcome.is_version_correct),
            self.wrong + int(linked and not outcome.is_version_correct),
            self.strict_correct + int(outcome.is_strict_correct),
            self.strict_wrong + int(linked and not outcome.is_strict_correct),
            self.unlinked + int(outcome.status is DecisionStatus.NO_MATCH),
            self.error + int(outcome.status is DecisionStatus.ERROR),
        )

    def as_json(self) -> dict[str, int | float]:
        """Return the counts with the shares of ``n`` in percent."""
        shares = {
            f"{name}_pct": round(100 * getattr(self, name) / self.n, 2)
            if self.n
            else 0.0
            for name in ("correct", "wrong", "strict_correct", "unlinked", "error")
        }
        return {**{k: getattr(self, k) for k in self.__dataclass_fields__}, **shares}


def read_roles(path: Path) -> dict[str, tuple[frozenset[str], int]]:
    """Return the roles and the year of every entry of a ``silver_meta.jsonl``."""
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {
        str(row["entry_id"]): (frozenset(row["roles"]), int(row["year"]))
        for row in rows
    }


def groups_of(roles: frozenset[str]) -> tuple[str, ...]:
    """Return the groups of ``ROLE_GROUPS`` that an entry with ``roles`` is in.

    ``M`` holds every entry with the role ``M``, ``pool-only`` the entries
    with the role ``pool`` and not ``M``, ``all`` every entry.
    """
    found = ["all"]
    if "M" in roles:
        found.append("M")
    elif "pool" in roles:
        found.append("pool-only")
    return tuple(found)


def tally_groups(
    outcomes: dict[str, EntryOutcome],
    meta: dict[str, tuple[frozenset[str], int]],
) -> dict[str, dict[str, Tally]]:
    """Tally the outcomes per group, and per citation type and era inside it.

    Returns a mapping ``group -> {"all": tally, "type:<name>": ..., "era:<e>": ...}``.

    Raises
    ------
    InvariantError:
        If an entry has no row in the role file.
    """
    result: dict[str, dict[str, Tally]] = {g: {} for g in ROLE_GROUPS}
    for entry_id, outcome in outcomes.items():
        if entry_id not in meta:
            raise InvariantError(f"entry {entry_id} has no role")
        roles, year = meta[entry_id]
        era = "2015-2024" if year >= LATE_ERA_START else "2000-2014"
        for group in groups_of(roles):
            cells = result[group]
            for key in ("all", f"type:{outcome.class_name}", f"era:{era}"):
                cells[key] = cells.get(key, Tally()).add(outcome)
    return result


def check_all_group(
    label: str, tallies: dict[str, Tally], expected: dict[str, object]
) -> None:
    """Assert that the ``all`` group equals a committed ``judging-modes`` block.

    Raises
    ------
    InvariantError:
        If the total or a citation type differs from the committed counts.
    """
    committed = {
        "all": expected["all"],
        **{
            f"type:{k}": v
            for k, v in expected["types"].items()  # type: ignore[attr-defined]
        },
    }
    for key, item in committed.items():
        got = tallies[key]
        want = (item["n"], item["version_aware"], item["strict"])
        have = (got.n, got.correct, got.strict_correct)
        if want != have:
            raise InvariantError(f"{label} {key}: committed {want}, counted {have}")


def year_shares(weights: Path) -> dict[str, float]:
    """Return the share of the frame papers of the role ``M`` from 2015 on.

    The frame is the column ``frame_eligible`` of ``weights.tsv`` for the years
    2000 to 2024.
    """
    late = early = 0
    with weights.open(encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        for line in handle:
            row = dict(zip(header, line.rstrip("\n").split("\t"), strict=True))
            if row["role"] != "M" or not 2000 <= int(row["year"]) <= 2024:
                continue
            if int(row["year"]) >= LATE_ERA_START:
                late += int(row["frame_eligible"])
            else:
                early += int(row["frame_eligible"])
    return {"frame_from_2015_pct": round(100 * late / (late + early), 1)}


def entry_year_share(
    meta: dict[str, tuple[frozenset[str], int]], entry_ids: set[str], group: str
) -> float:
    """Return the share of the entries of a group from 2015 on, in percent."""
    years = [
        year
        for entry_id, (roles, year) in meta.items()
        if entry_id in entry_ids and group in groups_of(roles)
    ]
    return round(100 * sum(y >= LATE_ERA_START for y in years) / len(years), 1)


def roles_report(
    runs: dict[str, dict[str, tuple[Path, Path | None, ScoringFiles]]],
    meta: dict[str, tuple[frozenset[str], int]],
    expected: dict[str, dict[str, object]],
) -> dict[str, object]:
    """Return the role split of every run and assert the ``all`` group.

    Parameters
    ----------
    runs:
        ``part -> label -> (pipeline, chain, files)`` for ``extractors`` and
        ``steps``; the chain of Gemma (``production``) is scored once.
    meta:
        The roles and year of every entry.
    expected:
        ``part -> committed judging-modes variants`` to reproduce.
    """
    scored: dict[tuple[Path, Path | None], dict[str, EntryOutcome]] = {}
    report: dict[str, object] = {}
    for part, variants in runs.items():
        block: dict[str, object] = {}
        for label, (pipeline, chain, files) in variants.items():
            if (pipeline, chain) not in scored:
                scored[(pipeline, chain)] = entry_outcomes(pipeline, chain, files)
            groups = tally_groups(scored[(pipeline, chain)], meta)
            committed = expected[part].get(label)
            if committed is None:
                raise InvariantError(f"no committed counts for {part} {label}")
            check_all_group(label, groups["all"], committed)  # type: ignore[arg-type]
            block[label] = {
                g: {k: t.as_json() for k, t in sorted(cells.items())}
                for g, cells in groups.items()
            }
        report[part] = block
    return report


def format_roles(report: dict[str, object], notes: dict[str, object]) -> str:
    """Return the role split as plain-text tables."""
    lines = ["Silver test part by sample role (M, pool-only, all); both modes.", ""]
    lines += [f"{key}: {value}" for key, value in notes.items()] + [""]
    head = (
        f"{'group':10} {'n':>7} {'correct':>8} {'%':>6} {'wrong':>7} {'%':>6} "
        f"{'unlinked':>8} {'%':>6} {'error':>5} {'strict':>7} {'%':>6}"
    )

    def row(group: str, tally: dict[str, float]) -> str:
        return (
            f"{group:10} {tally['n']:>7,} {tally['correct']:>8,} "
            f"{tally['correct_pct']:>6.2f} {tally['wrong']:>7,} "
            f"{tally['wrong_pct']:>6.2f} {tally['unlinked']:>8,} "
            f"{tally['unlinked_pct']:>6.2f} {tally['error']:>5,} "
            f"{tally['strict_correct']:>7,} {tally['strict_correct_pct']:>6.2f}"
        )

    for part, variants in report.items():
        assert isinstance(variants, dict)
        for label, groups in variants.items():
            lines += ["", f"{part}: {label}", head]
            lines += [row(g, groups[g]["all"]) for g in ROLE_GROUPS]
    gemma = report["extractors"]["gemma"]  # type: ignore[index]
    for prefix, title in (("type:", "citation type"), ("era:", "era")):
        for group in ROLE_GROUPS:
            if prefix == "era:" and group != "M":
                continue
            lines += ["", f"gemma full chain by {title}, group {group}", head]
            lines += [
                row(key[len(prefix) :], tally)
                for key, tally in gemma[group].items()
                if key.startswith(prefix)
            ]
    return "\n".join(lines) + "\n"


def parse_bars(values: Sequence[str]) -> list[tuple[str, Path]]:
    """Split each ``LABEL=DIR`` of ``--bar`` into the label and the directory.

    Raises
    ------
    ValueError:
        If a value has no ``=`` or an empty label.
    """
    bars = []
    for value in values:
        label, separator, directory = value.partition("=")
        if not separator or not label:
            raise ValueError(f"--bar expects LABEL=DIR, got {value!r}")
        bars.append((label, Path(directory)))
    return bars


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="JudgingModes", description=__doc__)
    commands = parser.add_subparsers(dest="kind", required=True)
    roles = commands.add_parser("roles")
    roles.add_argument("--out", type=Path, required=True)
    roles.add_argument("--meta", type=Path, required=True)
    roles.add_argument("--weights", type=Path, required=True)
    roles.add_argument("--labels", type=Path, required=True)
    roles.add_argument("--classes", type=Path, required=True)
    roles.add_argument("--entry-classes", type=Path, required=True)
    roles.add_argument("--steps-record", type=Path, required=True)
    roles.add_argument("--extractors-record", type=Path, required=True)
    roles.add_argument("--production", type=Path, required=True)
    roles.add_argument("--bar", action="append", required=True)
    for name in ("steps", "extractors", "synthetic"):
        command = commands.add_parser(name)
        command.add_argument("--record", type=Path, required=True)
        if name != "synthetic":
            command.add_argument("--labels", type=Path, required=True)
            command.add_argument("--classes", type=Path, required=True)
            command.add_argument("--entry-classes", type=Path, required=True)
        if name == "steps":
            command.add_argument("--production", type=Path, required=True)
        if name == "extractors":
            command.add_argument("--bar", action="append", required=True)
    return parser


def write_roles(args: argparse.Namespace) -> None:
    """Write ``tables/m-only.{json,txt}`` of the ``roles`` command."""

    def files_of(record: Path) -> ScoringFiles:
        return ScoringFiles(
            args.labels,
            args.classes,
            args.entry_classes,
            record / "evaluation/buckets.jsonl",
            record / "evaluation/version-groups.jsonl",
        )

    def committed(record: Path) -> dict[str, object]:
        path = record / OUT_JSON
        return dict(json.loads(path.read_text(encoding="utf-8"))["variants"])

    steps_files = files_of(args.steps_record)
    extractor_files = files_of(args.extractors_record)
    bars = parse_bars(args.bar)
    steps = {
        v: (args.production, args.steps_record / "pipeline" / v, steps_files)
        for v in STEP_VARIANTS
    }
    steps["production"] = (args.production, None, steps_files)
    extractors = {label: (path, None, extractor_files) for label, path in bars}
    meta = read_roles(args.meta)
    report = roles_report(
        {"extractors": extractors, "steps": steps},
        meta,
        {
            "extractors": committed(args.extractors_record),
            "steps": committed(args.steps_record),
        },
    )
    entry_ids = set(entry_outcomes(args.production, None, steps_files))
    notes: dict[str, object] = {
        "unarxive_frame_from_2015": year_shares(args.weights),
        "silver_test_entries_from_2015_pct": entry_year_share(meta, entry_ids, "all"),
        "m_entries_from_2015_pct": entry_year_share(meta, entry_ids, "M"),
        "entries": {
            g: len([e for e in entry_ids if g in groups_of(meta[e][0])])
            for g in ROLE_GROUPS
        },
    }
    tables = args.out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    (tables / "m-only.json").write_text(
        json.dumps({"notes": notes, **report}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (tables / "m-only.txt").write_text(format_roles(report, notes), encoding="utf-8")


def main(argv: Sequence[str]) -> int:
    """Parse ``argv`` and write the report into the record."""
    args = build_parser().parse_args(argv)
    if args.kind == "roles":
        write_roles(args)
        return 0
    if args.kind == "synthetic":
        write_report(args.record, synthetic_report(args.record))
        return 0
    files = ScoringFiles(
        args.labels,
        args.classes,
        args.entry_classes,
        args.record / "evaluation/buckets.jsonl",
        args.record / "evaluation/version-groups.jsonl",
    )
    if args.kind == "steps":
        write_report(args.record, steps_report(args.record, args.production, files))
    else:
        write_report(args.record, extractors_report(parse_bars(args.bar), files))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
