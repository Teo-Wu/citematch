"""Score the chain runs on the synthetic set, one arm per extractor, by hand.

This tool is not part of the pipeline. It reads the stored outputs of chain
runs (``<pipeline>/chain_*/<year>/<chunk>/{decisions,steps}.jsonl`` and
``<pipeline>/extract/<year>/<chunk>/extractions.jsonl``) and writes counts
and percentages, with no interval and no test, in ``synthetic-score.json``
and ``synthetic-score.txt``. The rules are in
``citematch.evaluation.synthetic_score``; the scoring rule is the version-aware
and strict one of ``citematch.evaluation.scoring``.

Every arm is given as ``--arm NAME=PIPELINE_DIR``. With two or more arms the
output also holds, for each pair, the references that only one arm links
correctly (present) and that only one arm links (absent).

Twins: ``--twin-arm NAME=PIPELINE_DIR`` (the run on the twin entries) and
``--real-arm NAME=PIPELINE_DIR`` (the run of the same extractor on the silver
dev split, of which only the 300 source entries are read) pair every twin
with its real silver entry. They need ``--twin-expected``, ``--twin-sources``
and ``--real-labels``; ``--real-classes``, ``--real-buckets`` and
``--real-version-groups`` give the scoring rule of the real side (default:
the shared rule).

To score all arms with the same identity rules, pass ``--buckets`` (and
``--version-groups``, ``--classes``) of one shared file, as the silver
extractor record does.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from citematch.core.contracts import (
    Decision,
    EntryId,
    Extraction,
    GoldLabel,
    InvariantError,
    VersionClass,
    WorkKey,
)
from citematch.evaluation.scoring import (
    Judge,
    ScoringBuckets,
    build_judge,
    read_alias_map,
    read_scoring_buckets,
)
from citematch.evaluation.synthetic_score import (
    Json,
    Presence,
    Row,
    compare_arms,
    get_labels,
    read_assignments,
    read_expected,
    read_strata,
    read_twin_sources,
    report_arm,
    score_arm,
    score_real,
    split_unlabelled_pairs,
    twin_figures,
)
from citematch.storage.fingerprint import get_code_state, get_sha256
from citematch.storage.jsonl import (
    StrataRecord,
    TwinSourceRecord,
    open_atomic_text,
    read_decisions,
    read_extractions,
    read_labels,
    read_version_classes,
)

ROOT = Path(__file__).parents[2]
MANIFEST_NAME = "manifest.json"


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="EvaluateSynthetic")
    parser.add_argument("--arm", action="append", required=True, metavar="NAME=DIR")
    parser.add_argument("--expected", type=Path, required=True)
    parser.add_argument("--strata", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=None)
    parser.add_argument("--buckets", type=Path, default=None)
    parser.add_argument("--version-groups", type=Path, default=None)
    parser.add_argument("--twin-arm", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--real-arm", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--twin-expected", type=Path, default=None)
    parser.add_argument("--twin-sources", type=Path, default=None)
    parser.add_argument("--real-labels", type=Path, default=None)
    parser.add_argument("--real-classes", type=Path, default=None)
    parser.add_argument("--real-buckets", type=Path, default=None)
    parser.add_argument("--real-version-groups", type=Path, default=None)
    parser.add_argument(
        "--alias-map",
        type=Path,
        default=None,
        help="old gold id to new id map; off by default",
    )
    parser.add_argument("--out", "--out-dir", type=Path, required=True)
    return parser


# ---------------------------------------------------------------- text


def _cell(value: Json) -> str:
    """Format a table cell."""
    return "-" if value is None else str(value)


def _table(title: str, groups: Mapping[str, Json]) -> list[str]:
    """Render the groups of one dimension as an aligned text table."""
    objects = {k: v for k, v in groups.items() if isinstance(v, dict)}
    if not objects:
        return []
    columns = list(next(iter(objects.values())))
    width = max(len(k) for k in objects)
    lines = [f"  {title}", f"    {'group':<{width}}  " + "  ".join(columns)]
    for name, values in objects.items():
        cells = [_cell(values.get(c)).rjust(len(c)) for c in columns]
        lines.append(f"    {name:<{width}}  " + "  ".join(cells))
    return lines


def _render_value(path: str, value: Json) -> list[str]:
    """Render nested figures: tables for groups, ``key: value`` otherwise."""
    if isinstance(value, list):
        return [f"  {path}:", *(f"    {_cell(item)}" for item in value)]
    if not isinstance(value, dict):
        return [f"  {path}: {_cell(value)}"]
    if value and all(isinstance(v, dict) for v in value.values()):
        inner = [v for v in value.values() if isinstance(v, dict)]
        if all(not isinstance(x, dict) for v in inner for x in v.values()):
            return _table(path, value)
    lines: list[str] = []
    for key, inner_value in value.items():
        lines.extend(_render_value(f"{path}.{key}" if path else key, inner_value))
    return lines


def render_text(document: Mapping[str, Json]) -> str:
    """Render the output document as readable text, one section per arm."""
    lines: list[str] = []
    for section, content in document.items():
        lines.append(f"== {section}")
        lines.extend(_render_value("", content))
        lines.append("")
    return "\n".join(lines)


def parse_arms(specs: Sequence[str]) -> dict[str, Path]:
    """Split ``NAME=DIR`` specs; a repeated name is an error."""
    arms: dict[str, Path] = {}
    for spec in specs:
        name, separator, directory = spec.partition("=")
        if not separator or not name or not directory:
            raise InvariantError(f"arm {spec!r} is not NAME=DIR")
        if name in arms:
            raise InvariantError(f"arm {name} is given twice")
        arms[name] = Path(directory)
    return arms


class ArmFiles:
    """The decisions, step assignments and extractions of one pipeline."""

    def __init__(self, pipeline: Path, with_extractions: bool = True) -> None:
        chains = sorted(p for p in pipeline.glob("chain_*") if p.is_dir())
        if len(chains) != 1:
            raise InvariantError(
                f"{pipeline} must hold exactly one chain_* directory, "
                f"found {len(chains)}"
            )
        chain = chains[0]
        self.decisions: list[Decision] = [
            d
            for p in sorted(chain.glob("*/*/decisions.jsonl"))
            for d in read_decisions(p)
        ]
        self.assignments = read_assignments(sorted(chain.glob("*/*/steps.jsonl")))
        self.extractions: list[Extraction] = (
            [
                x
                for p in sorted((pipeline / "extract").glob("*/*/extractions.jsonl"))
                for x in read_extractions(p)
            ]
            if with_extractions
            else []
        )
        if not self.decisions:
            raise InvariantError(f"{pipeline} holds no decisions")


@dataclass(frozen=True)
class RuleFiles:
    """The files that define one scoring rule; ``None`` means not given."""

    classes: Path | None
    buckets: Path | None
    version_groups: Path | None


@dataclass(frozen=True)
class TwinSettings:
    """The options of the twin comparison."""

    arms: Mapping[str, Path]
    real_arms: Mapping[str, Path]
    expected: Path
    sources: Path
    real_labels: Path
    real_rule: RuleFiles


@dataclass(frozen=True)
class Settings:
    """The parsed and checked command line options."""

    arms: Mapping[str, Path]
    expected: Path
    strata: Path
    rule: RuleFiles
    twins: TwinSettings | None
    alias_map: Path | None
    out: Path


@dataclass(frozen=True)
class TwinContext:
    """Everything the twin comparison needs besides the arm directories."""

    expected: Mapping[EntryId, WorkKey | None]
    sources: Sequence[TwinSourceRecord]
    excluded: Sequence[TwinSourceRecord]
    real_labels: Sequence[GoldLabel]
    real_judge: Judge
    twin_judge: Judge


@dataclass(frozen=True)
class Inputs:
    """The expected links, strata, scoring rule and twin context."""

    expected: Mapping[EntryId, WorkKey | None]
    strata: Mapping[EntryId, StrataRecord]
    judge: Judge
    twin_context: TwinContext | None


def parse_settings(argv: Sequence[str] | None) -> Settings:
    """Parse ``argv`` and check that the options fit together.

    Raises
    ------
    InvariantError:
        If arms are malformed or an option needs another one that is missing.
    """
    args = build_parser().parse_args(argv)
    arms = parse_arms(args.arm)
    twin_arms = parse_arms(args.twin_arm)
    real_arms = parse_arms(args.real_arm)
    if set(twin_arms) != set(real_arms) or not set(twin_arms) <= set(arms):
        raise InvariantError("twin and real arms must be the same arms of --arm")
    if twin_arms and not (
        args.twin_expected and args.twin_sources and args.real_labels
    ):
        raise InvariantError(
            "twins need --twin-expected, --twin-sources and --real-labels"
        )
    if args.real_version_groups and not args.real_buckets:
        raise InvariantError("--real-version-groups needs --real-buckets")
    rule = RuleFiles(args.classes, args.buckets, args.version_groups)
    twins: TwinSettings | None = None
    if twin_arms:
        real_rule = RuleFiles(
            args.real_classes or args.classes,
            args.real_buckets or args.buckets,
            args.real_version_groups if args.real_buckets else args.version_groups,
        )
        twins = TwinSettings(
            twin_arms,
            real_arms,
            args.twin_expected,
            args.twin_sources,
            args.real_labels,
            real_rule,
        )
    return Settings(
        arms, args.expected, args.strata, rule, twins, args.alias_map, args.out
    )


def read_inputs(settings: Settings) -> Inputs:
    """Read the expected links and strata and build the judges.

    Raises
    ------
    InvariantError:
        If the files disagree with each other.
    """
    expected = read_expected(settings.expected)
    strata = read_strata(settings.strata)
    if expected.keys() != strata.keys():
        raise InvariantError("expected and strata hold different entries")
    for entry_id, work in expected.items():
        if (work is None) != (strata[entry_id].presence == Presence.ABSENT):
            raise InvariantError(f"{entry_id}: expected and strata disagree")
    aliases = read_alias_map(settings.alias_map) if settings.alias_map else None
    judge = make_judge(get_labels(expected), settings.rule, aliases)
    twin_context = (
        read_twin_context(settings.twins, aliases) if settings.twins else None
    )
    return Inputs(expected, strata, judge, twin_context)


def read_twin_context(
    twins: TwinSettings,
    aliases: Mapping[WorkKey, tuple[WorkKey, ...]] | None,
) -> TwinContext:
    """Read the twin files, build both judges and set the excluded pairs aside.

    Raises
    ------
    InvariantError:
        If the twin sources and the twin expected links name different entries.
    """
    twin_expected = read_expected(twins.expected)
    sources = read_twin_sources(twins.sources)
    if {s.entry_id for s in sources} != set(twin_expected):
        raise InvariantError("twin sources and twin expected differ")
    real_labels = read_labels(twins.real_labels)
    real_judge = make_judge(real_labels, twins.real_rule, aliases)
    twin_judge = make_judge(get_labels(twin_expected), twins.real_rule, aliases)
    kept, excluded = split_unlabelled_pairs(sources, real_labels)
    return TwinContext(
        twin_expected, kept, excluded, real_labels, real_judge, twin_judge
    )


def score_twins(
    context: TwinContext, twin_pipeline: Path, real_pipeline: Path
) -> dict[str, Json]:
    """Score one arm on the twins and on their real entries and pair them."""
    twin_files = ArmFiles(twin_pipeline)
    twin_rows = score_arm(
        list(context.expected),
        context.expected,
        twin_files.decisions,
        twin_files.assignments,
        twin_files.extractions,
        context.twin_judge.judge,
    )
    real_ids: list[EntryId] = [s.source_id for s in context.sources]
    real_files = ArmFiles(real_pipeline, with_extractions=False)
    real_rows = score_real(
        real_ids, context.real_labels, real_files.decisions, context.real_judge.judge
    )
    return twin_figures(twin_rows, real_rows, context.sources, context.excluded)


def score_arms(
    settings: Settings, inputs: Inputs
) -> tuple[dict[str, Json], dict[str, list[Row]]]:
    """Score every arm; return its figures and its rows, each by arm name."""
    entry_ids = list(inputs.expected)
    figures: dict[str, Json] = {}
    rows_by_arm: dict[str, list[Row]] = {}
    for name, pipeline in settings.arms.items():
        files = ArmFiles(pipeline)
        rows = score_arm(
            entry_ids,
            inputs.expected,
            files.decisions,
            files.assignments,
            files.extractions,
            inputs.judge.judge,
        )
        rows_by_arm[name] = rows
        twins: dict[str, Json] | None = None
        twin_settings = settings.twins
        if (
            inputs.twin_context is not None
            and twin_settings is not None
            and name in twin_settings.arms
        ):
            twins = score_twins(
                inputs.twin_context,
                twin_settings.arms[name],
                twin_settings.real_arms[name],
            )
        figures[name] = report_arm(name, rows, inputs.strata, twins).figures
    return figures, rows_by_arm


def compare_pairs(
    rows_by_arm: Mapping[str, Sequence[Row]],
    strata: Mapping[EntryId, StrataRecord],
) -> dict[str, Json]:
    """Compare every pair of arms, in the order the arms were given."""
    names = list(rows_by_arm)
    pairs: dict[str, Json] = {}
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            pairs[f"{first} vs {second}"] = compare_arms(
                rows_by_arm[first], rows_by_arm[second], strata
            )
    return pairs


def write_outputs(document: Mapping[str, Json], out: Path) -> None:
    """Write ``synthetic-score.json`` and ``synthetic-score.txt`` to ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    with open_atomic_text(out / "synthetic-score.json") as stream:
        json.dump(document, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")
    with open_atomic_text(out / "synthetic-score.txt") as stream:
        stream.write(render_text(document))


def get_input_files(settings: Settings) -> list[Path]:
    """Return every input file of the run that was given, in a fixed order."""
    rules = [settings.rule]
    paths: list[Path | None] = [settings.expected, settings.strata]
    paths.append(settings.alias_map)
    if settings.twins is not None:
        twins = settings.twins
        rules.append(twins.real_rule)
        paths += [twins.expected, twins.sources, twins.real_labels]
    for rule in rules:
        paths += [rule.classes, rule.buckets, rule.version_groups]
    return sorted({p for p in paths if p is not None})


def write_manifest(settings: Settings) -> None:
    """Write ``manifest.json``: the commit, the dirty flag and input hashes."""
    manifest = {
        **get_code_state(ROOT),
        "inputs": {str(p): get_sha256(p) for p in get_input_files(settings)},
    }
    with open_atomic_text(settings.out / MANIFEST_NAME) as stream:
        stream.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv``, score every arm and write the JSON and the text file.

    Returns
    -------
    int:
        The exit code, 0 on success.
    """
    settings = parse_settings(argv)
    inputs = read_inputs(settings)
    figures, rows_by_arm = score_arms(settings, inputs)
    document: dict[str, Json] = {"arms": figures}
    pairs = compare_pairs(rows_by_arm, inputs.strata)
    if pairs:
        document["pairs"] = pairs
    write_outputs(document, settings.out)
    write_manifest(settings)
    return 0


def make_judge(
    labels: Sequence[GoldLabel],
    rule: RuleFiles,
    aliases: Mapping[WorkKey, tuple[WorkKey, ...]] | None = None,
) -> Judge:
    """Build the scoring rule; without buckets every key is its own identity."""
    classes: Sequence[VersionClass] = (
        read_version_classes(rule.classes) if rule.classes else ()
    )
    scoring: ScoringBuckets | None = None
    if rule.buckets is not None:
        scoring = read_scoring_buckets(rule.buckets, rule.version_groups)
    elif rule.version_groups is not None:
        raise InvariantError("--version-groups needs --buckets")
    return build_judge(labels, classes, scoring, aliases)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
