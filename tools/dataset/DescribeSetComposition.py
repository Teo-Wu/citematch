"""Describe the make-up of the evaluation sets from stored files, by hand.

This tool answers: what do the silver set, the synthetic set and the two
small real sets (dev207, test89) consist of? It only counts. It reads stored
records, calls no model, opens no index and uses no network, and it is not
part of the pipeline. Every figure it writes can be traced to a file that the
README of the record names.

Three subcommands, each writing ``<name>.json``, ``<name>.md`` and
``<name>.txt`` into ``--out``:

- ``silver``: references per part (development, test) and sample role (M,
  pool, both) by era, citation type, discipline, form and identifier kind,
  and the papers per part and role. The totals are asserted against the
  figures of the silver build.
- ``synthetic``: type, closeness bin and presence of the synthetic targets,
  how the absent titles were made, where the noise comes from, the share of
  strings without a title, the twins and the excluded targets.
- ``real``: the share without a usable title, the type mix and the year mix
  of dev207 or test89.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from citematch.evaluation.citation_type_rules import classify_entry

type Row = Mapping[str, object]
type Table = dict[str, dict[str, int]]

EXPECTED_SILVER_REFERENCES = {"dev": 10694, "test": 28432}
EXPECTED_SILVER_PAPERS = 3721
PARTS = ("dev", "test")
ROLES = ("M", "pool", "both")
ERA_BIN_WIDTH = 5
ERA_FIRST_YEAR = 2000
# Thesis names of the rule classes of the silver strata.
CLASS_NAMES = {
    "arxiv_preprint": "arXiv preprint",
    "journal": "journal article",
    "conference": "conference paper",
    "book_chapter": "book chapter",
    "thesis": "thesis",
    "report": "report",
    "software_data_web": "software/data/web",
    "no_venue": "no venue",
    "unpublished": "unpublished",
}
NO_TITLE_PLACEHOLDERS = frozenset({"", "null", "none", "n/a"})


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Return the rows of a JSON-lines file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def era_bin(year: int) -> str:
    """Return the five-year bin of a year, for example ``2005-2009``."""
    if year < ERA_FIRST_YEAR:
        return f"up to {ERA_FIRST_YEAR - 1}"
    start = ERA_FIRST_YEAR + (year - ERA_FIRST_YEAR) // ERA_BIN_WIDTH * ERA_BIN_WIDTH
    return f"{start}-{start + ERA_BIN_WIDTH - 1}"


def get_role(roles: Sequence[str]) -> str:
    """Collapse the roles of an entry into ``M``, ``pool`` or ``both``."""
    if len(roles) == 1 and roles[0] in ("M", "pool"):
        return roles[0]
    if set(roles) == {"M", "pool"}:
        return "both"
    raise ValueError(f"unexpected roles {list(roles)}")


CELL_ORDER = [f"{p}/{r}" for p in PARTS for r in (*ROLES, "all")] + ["all"]


def count_cells(pairs: Iterable[tuple[str, str, str]], by_size: bool = True) -> Table:
    """Count ``(category, part, role)`` triples into ``{category: {cell: n}}``.

    The cell names are ``<part>/<role>``, ``<part>/all`` and ``all``, in a
    fixed order. The categories are sorted by size, or by name if ``by_size``
    is false (years and era bins).
    """
    raw: Table = {}
    for category, part, role in pairs:
        cells = raw.setdefault(category, {})
        for cell in (f"{part}/{role}", f"{part}/all", "all"):
            cells[cell] = cells.get(cell, 0) + 1
    keys = sorted(raw, key=(lambda k: -raw[k]["all"]) if by_size else str)
    return {k: {c: raw[k].get(c, 0) for c in CELL_ORDER} for k in keys}


def silver_composition(
    meta: Sequence[Row], strata: Sequence[Row], split_counts: Mapping[str, int]
) -> dict[str, object]:
    """Count the kept silver references by part, role and axis.

    Raises
    ------
    AssertionError:
        If the references per part or the papers of the split differ from the
        figures of the silver build.
    """
    by_entry = {str(r["entry_id"]): r for r in strata}
    rows = []
    for row in meta:
        entry = str(row["entry_id"])
        stratum = by_entry[entry]
        axes = stratum["axes"]
        assert isinstance(axes, dict)
        rows.append(
            {
                "part": str(row["split"]),
                "role": get_role(row["roles"]),  # type: ignore[arg-type]
                "year": int(row["year"]),  # type: ignore[call-overload]
                "paper": entry.split("#")[0],
                "class": str(stratum["class"]),
                "discipline": str(axes["discipline"]),
                "form": str(axes["form"]),
                "identifier": str(axes["identifier"]),
            }
        )
    refs = Counter(r["part"] for r in rows)
    assert dict(refs) == EXPECTED_SILVER_REFERENCES, dict(refs)
    papers = {p: split_counts[p] for p in PARTS}
    assert sum(papers.values()) == EXPECTED_SILVER_PAPERS, papers
    both = {
        p: split_counts[f"{p}/M"] + split_counts[f"{p}/pool"] - papers[p] for p in PARTS
    }

    def table(key: str, label=lambda v: v) -> Table:
        return count_cells((label(r[key]), r["part"], r["role"]) for r in rows)

    return {
        "references": {
            "total": len(rows),
            "by_part": dict(refs),
            "by_part_role": {
                p: {
                    x: sum(1 for r in rows if r["part"] == p and r["role"] == x)
                    for x in ROLES
                }
                | {"all": refs[p]}
                for p in PARTS
            },
        },
        "papers": {
            "split_total": papers,
            "split_by_role": {
                p: {
                    "M_only": split_counts[f"{p}/M"] - both[p],
                    "pool_only": split_counts[f"{p}/pool"] - both[p],
                    "both": both[p],
                }
                for p in PARTS
            },
            "with_kept_reference": {
                p: len({r["paper"] for r in rows if r["part"] == p}) for p in PARTS
            },
        },
        "by_era_bin": count_cells(
            ((era_bin(r["year"]), r["part"], r["role"]) for r in rows),  # type: ignore[arg-type]
            by_size=False,
        ),
        "by_year": count_cells(
            ((str(r["year"]), r["part"], r["role"]) for r in rows), by_size=False
        ),
        "by_type": table("class", lambda v: CLASS_NAMES.get(str(v), str(v))),
        "by_discipline": table("discipline"),
        "by_form": table("form"),
        "by_identifier": table("identifier"),
    }


def count_values(values: Iterable[object]) -> dict[str, int]:
    """Count the values, sorted by name."""
    return dict(sorted(Counter(str(v) for v in values).items()))


def synthetic_composition(
    targets: Sequence[Row],
    fabricated: Sequence[Row],
    records: Sequence[Row],
    pool: Sequence[Row],
    profiles: Sequence[Row],
    twin_records: Sequence[Row],
    twin_sources: Sequence[Row],
    silver_dev_ids: frozenset[str],
    scored_twin_sources: frozenset[str],
) -> dict[str, object]:
    """Count the synthetic set from its manifests, records and profiles.

    Raises
    ------
    AssertionError:
        If a donor or twin source has no profile (the profiles read only
        the silver development part), or a fabricated work reuses its seed.
    """
    present = Counter(
        (str(t["class"]), str(t["bin"]), str(t["presence"])) for t in targets
    )
    by_type: dict[str, dict[str, int]] = {}
    by_bin: dict[str, dict[str, int]] = {}
    for (kind, bin_, presence), n in present.items():
        for table, key in ((by_type, CLASS_NAMES[kind]), (by_bin, bin_)):
            cell = table.setdefault(key, {"present": 0, "absent": 0})
            cell[presence] += n
    paths = Counter(str(f["path"]) for f in fabricated)
    paths_by_bin = Counter((str(f["bin"]), str(f["path"])) for f in fabricated)
    assert all(f["seed_work"] != f["donor_work"] for f in fabricated)
    target_works = {str(t["work_id"]) for t in targets}
    pool_class = {str(p["work_id"]): str(p["class"]) for p in pool}
    donor_ok = sum(
        1
        for f in fabricated
        if pool_class.get(str(f["donor_work"])) == f["class"]
        and str(f["donor_work"]) not in target_works
    )
    works = [f["work"] for f in fabricated]
    assert all(isinstance(w, dict) for w in works)
    donors = Counter(str(r["donor"]) for r in records)
    profile_ids = {str(p["entry_id"]) for p in profiles}
    assert set(donors) <= profile_ids, "a donor has no profile"
    applied = [r["applied"] for r in records]
    assert all(isinstance(a, dict) for a in applied)
    n = len(records)

    def share(count: int, whole: int) -> float:
        return round(count / whole, 4)

    missing_title = Counter(
        str(r["presence"])
        for r in records
        if r["applied"]["title"] == "missing"  # type: ignore[index]
    )
    missing_by_type = Counter(
        CLASS_NAMES[str(r["class"])]
        for r in records
        if r["applied"]["title"] == "missing"  # type: ignore[index]
    )
    total_by_type = Counter(CLASS_NAMES[str(r["class"])] for r in records)
    twin_donors = Counter(str(r["donor"]) for r in twin_records)
    source_of = {str(s["entry_id"]): str(s["source"]) for s in twin_sources}
    assert set(source_of.values()) <= profile_ids, "a twin source has no profile"
    assert all(source_of[str(r["entry_id"])] != r["donor"] for r in twin_records)
    bins_by_class: dict[str, dict[str, int]] = {}
    measured = [p for p in pool if p["has_title_words"]]
    for p in measured:
        cell = bins_by_class.setdefault(CLASS_NAMES[str(p["class"])], {})
        cell[str(p["bin"])] = cell.get(str(p["bin"]), 0) + 1
    bin_totals = Counter(str(p["bin"]) for p in measured)
    return {
        "targets": {
            "total": len(targets),
            "present": sum(v for k, v in present.items() if k[2] == "present"),
            "absent": sum(v for k, v in present.items() if k[2] == "absent"),
            "by_type": by_type,
            "by_bin": by_bin,
        },
        "absent_titles": {
            "slots": len(fabricated),
            "by_path": dict(paths),
            "language_model": paths["first_prompt"] + paths["second_prompt"],
            "word_substitution": paths["fallback"],
            "by_bin_and_path": {
                f"{b}/{p}": v for (b, p), v in sorted(paths_by_bin.items())
            },
        },
        "absent_other_fields": {
            "donor_differs_from_seed": len(fabricated),
            "donor_in_pool_same_class_not_a_target": donor_ok,
            "distinct_donor_works": len({str(f["donor_work"]) for f in fabricated}),
            "with_year": sum(1 for w in works if w["year"] is not None),  # type: ignore[index]
            "with_venue": sum(1 for w in works if w["venue"]),  # type: ignore[index]
            "with_volume": sum(1 for w in works if w["volume"]),  # type: ignore[index]
            "with_first_page": sum(1 for w in works if w["first_page"]),  # type: ignore[index]
            "with_doi": sum(1 for w in works if w["doi"]),  # type: ignore[index]
            "with_arxiv_id": sum(1 for w in works if w["arxiv_id"]),  # type: ignore[index]
        },
        "noise": {
            "strings": n,
            "distinct_donors": len(donors),
            "donors_used_at_most": max(donors.values()),
            "donors_in_silver_dev_now": sum(1 for d in donors if d in silver_dev_ids),
            "donors_dropped_by_d1_since": sum(
                1 for d in donors if d not in silver_dev_ids
            ),
            "profiles_total": len(profiles),
            "profiles_by_form": count_values(p["form"] for p in profiles),
            "profiles_not_in_silver_dev_now": sum(
                1 for p in profiles if str(p["entry_id"]) not in silver_dev_ids
            ),
            "donor_era": count_values(r["donor_era"] for r in records),
            "donor_discipline": count_values(r["donor_discipline"] for r in records),
            "styles": count_values(r["style"] for r in records),
            "applied_title": count_values(a["title"] for a in applied),  # type: ignore[index]
            "applied_venue": count_values(a["venue"] for a in applied),  # type: ignore[index]
            "year_missing": sum(1 for a in applied if not a["year"]),  # type: ignore[index]
            "volume_missing": sum(1 for a in applied if not a["volume"]),  # type: ignore[index]
            "pages_missing": sum(1 for a in applied if not a["pages"]),  # type: ignore[index]
            "authors_cut_short": sum(
                1
                for a in applied
                if a["authors_listed"] < a["authors_total"]  # type: ignore[index,operator]
            ),
            "et_al": sum(1 for a in applied if a["et_al"]),  # type: ignore[index]
            "identifier_written_and_masked": sum(
                1
                for a in applied
                if a["identifiers"]  # type: ignore[index]
            ),
        },
        "without_title": {
            "count": sum(missing_title.values()),
            "share": share(sum(missing_title.values()), n),
            "by_presence": dict(missing_title),
            "by_type": {
                k: {
                    "missing": missing_by_type[k],
                    "of": v,
                    "share": share(missing_by_type[k], v),
                }
                for k, v in sorted(total_by_type.items())
            },
        },
        "twins": {
            "built": len(twin_records),
            "by_type": count_values(CLASS_NAMES[str(r["class"])] for r in twin_records),
            "sources_with_a_dev_profile": len(source_of),
            "sources_in_silver_dev_now": sum(
                1 for v in source_of.values() if v in silver_dev_ids
            ),
            "distinct_sources": len(set(source_of.values())),
            "distinct_donors": len(twin_donors),
            "donor_equals_source": 0,
            "scored_with_a_real_label": sum(
                1 for s in source_of.values() if s in scored_twin_sources
            ),
        },
        "excluded_targets": {
            "pool_works": len(pool),
            "pool_works_with_title_words": len(measured),
            "by_bin": dict(sorted(bin_totals.items())),
            "excluded_closeness_at_least_0_8": bin_totals["B2"] + bin_totals["B3"],
            "without_title_words": sum(1 for p in pool if not p["has_title_words"]),
            "by_type_and_bin": bins_by_class,
            "highest_selected_closeness": max(
                float(str(t["closeness"])) for t in targets
            ),
        },
    }


def real_composition(
    gold_source: Sequence[Row],
    extractions: Mapping[str, Sequence[Row]],
    no_title_ids: frozenset[str] | None,
) -> dict[str, object]:
    """Count the title-less share, type mix and year mix of a real set.

    The rule labels use the unmasked reference text of the gold source, as
    the silver strata do. ``extractions`` maps an extractor name to its
    stored extraction rows; a reference without a usable title is one whose
    extraction gave no title (status ``no_result`` or a placeholder title).
    """
    ids = [f"{r['paper_id']}#{r['bib_key']}" for r in gold_source]
    labels = [classify_entry(str(r["bib_entry_raw"])) for r in gold_source]
    n = len(ids)
    no_title: dict[str, dict[str, object]] = {}
    for name, rows in extractions.items():
        bad = {
            str(r["entry_id"])
            for r in rows
            if str(r.get("title") or "").strip().lower() in NO_TITLE_PLACEHOLDERS
        }
        assert bad <= set(ids)
        no_title[name] = {"count": len(bad), "share": round(len(bad) / n, 4)}
    if no_title_ids is not None:
        no_title["record_list"] = {
            "count": len(no_title_ids),
            "share": round(len(no_title_ids) / n, 4),
        }
    form = Counter(label.form.value for label in labels)
    titleless_rule = form["id_only"] + form["titleless_journal"]
    return {
        "references": n,
        "no_usable_title": no_title,
        "rule_form": dict(sorted(form.items())),
        "rule_form_without_title": {
            "count": titleless_rule,
            "share": round(titleless_rule / n, 4),
        },
        "type": count_values(CLASS_NAMES[label.target.value] for label in labels),
        "identifier": count_values(label.identifier.value for label in labels),
        "year": count_values(r["year"] for r in gold_source),
    }


def render_markdown(title: str, sections: Mapping[str, object]) -> str:
    """Render nested counts as markdown: tables for cell grids, lists else."""
    lines = [f"# {title}", ""]

    def walk(name: str, value: object, depth: int) -> None:
        if (
            isinstance(value, dict)
            and value
            and all(
                isinstance(v, dict)
                and all(isinstance(x, int | float) for x in v.values())
                for v in value.values()
            )
        ):
            columns = list(dict.fromkeys(c for v in value.values() for c in v))
            lines.extend(
                [
                    f"{'#' * depth} {name}",
                    "",
                    "| | " + " | ".join(columns) + " |",
                    "|---|" + "---:|" * len(columns),
                ]
            )
            for key, cells in value.items():
                lines.append(
                    f"| {key} | "
                    + " | ".join(str(cells.get(c, 0)) for c in columns)
                    + " |"
                )
            lines.append("")
        elif isinstance(value, dict):
            if any(isinstance(v, dict) for v in value.values()):
                lines.extend([f"{'#' * depth} {name}", ""])
                for key, sub in value.items():
                    walk(str(key), sub, depth + 1)
            else:
                lines.extend([f"{'#' * depth} {name}", ""])
                lines.extend(f"- {key}: {sub}" for key, sub in value.items())
                lines.append("")
        else:
            lines.extend([f"- {name}: {value}", ""])

    for key, value in sections.items():
        walk(key, value, 2)
    return "\n".join(lines).rstrip() + "\n"


def write_outputs(out: Path, name: str, report: Mapping[str, object]) -> None:
    """Write ``<name>.json``, ``<name>.md`` and ``<name>.txt`` into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    markdown = render_markdown(name, report)
    (out / f"{name}.md").write_text(markdown, encoding="utf-8")
    plain = markdown.replace("|---|", "").replace("---:|", "")
    plain = "\n".join(
        line.strip("|").replace(" | ", "\t").replace("#", "").strip()
        if line.startswith("|")
        else line.replace("#", "").strip()
        for line in plain.splitlines()
    )
    (out / f"{name}.txt").write_text(plain + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    silver = sub.add_parser("silver")
    silver.add_argument(
        "--silver",
        type=Path,
        required=True,
        help="silver directory with silver_meta and strata",
    )
    silver.add_argument("--split-manifest", type=Path, required=True)
    synthetic = sub.add_parser("synthetic")
    synthetic.add_argument(
        "--synthetic",
        type=Path,
        required=True,
        help="the record with targets, fabricated, generated",
    )
    synthetic.add_argument("--silver", type=Path, required=True)
    synthetic.add_argument(
        "--real-dev-gold",
        type=Path,
        required=True,
        help="directory with the labels of the real twin sources",
    )
    real = sub.add_parser("real")
    real.add_argument("--gold-source", type=Path, required=True)
    real.add_argument(
        "--extractions",
        nargs="+",
        required=True,
        help="NAME=GLOB-ROOT pairs: name=directory of extract/",
    )
    real.add_argument("--no-title", type=Path, default=None)
    for p in (silver, synthetic, real):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--name", default=None)
    return parser


def main(argv: Sequence[str]) -> int:
    """Run one subcommand."""
    args = build_parser().parse_args(argv)
    if args.command == "silver":
        meta = read_jsonl(args.silver / "silver_meta.jsonl")
        strata = read_jsonl(args.silver / "strata.jsonl")
        counts = json.loads(args.split_manifest.read_text(encoding="utf-8"))["counts"]
        write_outputs(
            args.out, args.name or "silver", silver_composition(meta, strata, counts)
        )
    elif args.command == "synthetic":
        s = args.synthetic
        dev = frozenset(
            str(r["entry_id"])
            for r in read_jsonl(args.silver / "silver_meta.jsonl")
            if r["split"] == "dev"
        )
        labelled = frozenset(
            str(r["entry_id"]) for r in read_jsonl(args.real_dev_gold / "labels.jsonl")
        )
        report = synthetic_composition(
            read_jsonl(s / "targets/targets.jsonl"),
            read_jsonl(s / "fabricated/fabricated.jsonl"),
            read_jsonl(s / "generated/records.jsonl"),
            read_jsonl(s / "targets/pool.jsonl"),
            read_jsonl(s / "profiles/profiles.jsonl"),
            read_jsonl(s / "twins/records.jsonl"),
            read_jsonl(s / "twins/sources.jsonl"),
            dev,
            labelled,
        )
        write_outputs(args.out, args.name or "synthetic", report)
    else:
        extractions: dict[str, list[dict[str, object]]] = {}
        for spec in args.extractions:
            name, _, root = str(spec).partition("=")
            extractions[name] = [
                row
                for f in sorted(Path(root).glob("*/*/extractions.jsonl"))
                for row in read_jsonl(f)
            ]
        listed = (
            frozenset(str(r["entry_id"]) for r in read_jsonl(args.no_title))
            if args.no_title
            else None
        )
        write_outputs(
            args.out,
            args.name or "real",
            real_composition(read_jsonl(args.gold_source), extractions, listed),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
