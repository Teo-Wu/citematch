"""Check that the gold works of a benchmark exist in an index, by hand.

The gold labels and the version classes name OpenAlex works by id. OpenAlex
merges duplicate works and deletes others between releases, so an id that was
valid when the gold was built may be absent from a newer index. This tool
looks up every OpenAlex id of the gold labels and of the members of the
version classes in an index (``citematch.storage.index_store.find_by_work_id``)
and, for each id the index lacks, asks the public OpenAlex API
(``https://api.openalex.org/works/<id>``) what became of it. The answer is one
of three outcomes: the work was merged into another id (the API redirects to
it), it was deleted (the API answers 404), or the API still serves the work
under the same id although the index lacks it. A failed request is reported as
``unresolved`` and is never guessed.

Input: ``--set NAME=LABELS,CLASSES`` (repeatable), the gold labels file and
the version classes file of one benchmark set; the index directory and the
corpus hash file of its corpus. The key of the environment variable
``OPENALEX_API_KEY`` is sent if it is set. Gold keys of the schemes ``doi``
and ``arxiv`` are not OpenAlex ids and are counted as ``other_scheme``.
Output in ``--out-dir``: ``coverage.json`` (counts per set and role, and one
record per id the index lacks), ``coverage.txt`` (the counts in words) and
``merged.tsv`` (old id, new id, and the sets that use the old id). The gold
files are never changed. Run it by hand with ``uv run``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from email.message import Message
from enum import StrEnum
from pathlib import Path
from typing import IO

from citematch.core.contracts import KeyScheme, OpenAlexId, WorkKey
from citematch.storage.index_store import find_by_work_id, load_index
from citematch.storage.jsonl import (
    open_atomic_text,
    read_labels,
    read_version_classes,
)
from citematch.storage.openalex import read_corpus_hash

API_URL = "https://api.openalex.org/works/"
REQUEST_PAUSE_SECONDS = 0.2
REQUEST_TIMEOUT_SECONDS = 30.0
WORK_ID_PATTERN = re.compile(r"W\d+")
ROLE_GOLD = "gold"
ROLE_VERSION_MEMBER = "version_member"


class Outcome(StrEnum):
    """What the OpenAlex API says about an id that the index lacks."""

    MERGED = "merged"
    DELETED = "deleted"
    STILL_LIVE = "still_live"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class Resolution:
    """The API answer for one missing id.

    Attributes
    ----------
    outcome:
        What became of the id.
    new_id:
        The id the work was merged into; only for ``MERGED``.
    detail:
        A short note, for example the HTTP status of an unresolved request.
    """

    outcome: Outcome
    new_id: OpenAlexId | None = None
    detail: str = ""


IdLookup = Callable[[OpenAlexId], bool]
Resolver = Callable[[OpenAlexId], Resolution]


@dataclass
class SetCoverage:
    """The coverage counts of one benchmark set.

    Attributes
    ----------
    ids:
        The distinct ids per role, in sorted order.
    other_scheme:
        Gold keys that are not OpenAlex ids.
    """

    ids: dict[str, list[OpenAlexId]] = field(default_factory=dict)
    other_scheme: int = 0


def collect_ids(labels: Sequence[WorkKey], members: Sequence[WorkKey]) -> SetCoverage:
    """Gather the distinct OpenAlex ids of the gold keys and version members."""
    coverage = SetCoverage()
    for role, keys in ((ROLE_GOLD, labels), (ROLE_VERSION_MEMBER, members)):
        found: set[OpenAlexId] = set()
        for key in keys:
            if key.scheme is KeyScheme.OPENALEX:
                found.add(OpenAlexId(key.value))
            else:
                coverage.other_scheme += 1
        coverage.ids[role] = sorted(found)
    return coverage


def check_coverage(
    sets: Mapping[str, SetCoverage], is_present: IdLookup, resolve: Resolver
) -> dict[str, object]:
    """Look every id up once and resolve the ones the index lacks.

    Returns
    -------
    dict[str, object]:
        ``sets`` holds, per set and role, the counts ``total``, ``present``,
        ``merged``, ``deleted``, ``still_live`` and ``unresolved``;
        ``missing`` holds one record per missing id with its outcome, new id,
        and the sets and roles that use it.
    """
    present: dict[OpenAlexId, bool] = {}
    missing: dict[OpenAlexId, dict[str, object]] = {}
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for name, coverage in sets.items():
        counts[name] = {}
        for role, ids in coverage.ids.items():
            row = {"total": len(ids), "present": 0}
            row.update({outcome.value: 0 for outcome in Outcome})
            for work_id in ids:
                if work_id not in present:
                    present[work_id] = is_present(work_id)
                if present[work_id]:
                    row["present"] += 1
                    continue
                if work_id not in missing:
                    resolution = resolve(work_id)
                    missing[work_id] = {
                        "old_id": work_id,
                        "outcome": resolution.outcome.value,
                        "new_id": resolution.new_id,
                        "detail": resolution.detail,
                        "used_by": [],
                    }
                record = missing[work_id]
                row[str(record["outcome"])] += 1
                used_by = record["used_by"]
                assert isinstance(used_by, list)
                used_by.append(f"{name}:{role}")
            counts[name][role] = row
    return {
        "sets": counts,
        "other_scheme": {name: c.other_scheme for name, c in sets.items()},
        "missing": sorted(missing.values(), key=lambda r: str(r["old_id"])),
    }


def format_report(result: Mapping[str, object]) -> str:
    """Render the counts of ``check_coverage`` as plain text."""
    sets = result["sets"]
    assert isinstance(sets, dict)
    lines: list[str] = []
    for name, roles in sets.items():
        for role, row in roles.items():
            lines.append(
                f"{name} {role}: {row['total']} ids, {row['present']} present, "
                f"{row['merged']} merged, {row['deleted']} deleted, "
                f"{row['still_live']} still live in the API, "
                f"{row['unresolved']} unresolved"
            )
    other = result["other_scheme"]
    assert isinstance(other, dict)
    for name, count in other.items():
        if count:
            lines.append(f"{name}: {count} keys are not OpenAlex ids")
    return "\n".join(lines) + "\n"


def format_merged(result: Mapping[str, object]) -> str:
    """Render the old to new id mapping of the merged ids as TSV."""
    missing = result["missing"]
    assert isinstance(missing, list)
    lines = ["old_id\tnew_id\tused_by"]
    for record in missing:
        if record["outcome"] == Outcome.MERGED.value:
            used_by = ",".join(sorted(set(record["used_by"])))
            lines.append(f"{record['old_id']}\t{record['new_id']}\t{used_by}")
    return "\n".join(lines) + "\n"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Hand a redirect back as an error so that its target can be read."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> None:
        return None


def fetch_resolution(work_id: OpenAlexId, api_key: str | None) -> Resolution:
    """Ask the OpenAlex API what became of ``work_id``.

    A redirect (301 or 302) names the id the work was merged into, a 404
    means the work was deleted, a 200 means the API still serves the work.
    Any other answer, and any network error, is ``UNRESOLVED``.
    """
    query = {"select": "id"}
    if api_key:
        query["api_key"] = api_key
    url = f"{API_URL}{work_id}?{urllib.parse.urlencode(query)}"
    opener = urllib.request.build_opener(_NoRedirect)
    time.sleep(REQUEST_PAUSE_SECONDS)
    try:
        with opener.open(url, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code in (301, 302):
            target = error.headers.get("Location", "")
            match = re.search(r"W\d+", urllib.parse.urlparse(target).path)
            if match:
                return Resolution(Outcome.MERGED, OpenAlexId(match.group(0)))
            return Resolution(Outcome.UNRESOLVED, detail=f"redirect to {target!r}")
        if error.code == 404:
            return Resolution(Outcome.DELETED)
        return Resolution(Outcome.UNRESOLVED, detail=f"HTTP {error.code}")
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        return Resolution(Outcome.UNRESOLVED, detail=type(error).__name__)
    served = str(body.get("id", "")).rsplit("/", 1)[-1]
    if served == work_id:
        return Resolution(Outcome.STILL_LIVE)
    if WORK_ID_PATTERN.fullmatch(served):
        return Resolution(Outcome.MERGED, OpenAlexId(served))
    return Resolution(Outcome.UNRESOLVED, detail="no id in the answer")


def build_parser() -> argparse.ArgumentParser:
    """The command line of the tool."""
    parser = argparse.ArgumentParser(prog="CheckGoldCoverage")
    parser.add_argument(
        "--set", action="append", required=True, help="NAME=LABELS,CLASSES"
    )
    parser.add_argument("--index-dir", type=Path, required=True)
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Run the check and write the three output files."""
    args = build_parser().parse_args(argv)
    sets: dict[str, SetCoverage] = {}
    for spec in args.set:
        name, _, paths = spec.partition("=")
        labels_path, _, classes_path = paths.partition(",")
        classes = read_version_classes(Path(classes_path))
        sets[name] = collect_ids(
            [label.work_id for label in read_labels(Path(labels_path))],
            [member for cls in classes for member in cls.members],
        )
    index = load_index(args.index_dir, read_corpus_hash(args.corpus_hash_file))
    api_key = os.environ.get("OPENALEX_API_KEY")
    result = check_coverage(
        sets,
        lambda work_id: find_by_work_id(index, work_id) is not None,
        lambda work_id: fetch_resolution(work_id, api_key),
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = format_report(result)
    with open_atomic_text(args.out_dir / "coverage.txt") as stream:
        stream.write(report)
    with open_atomic_text(args.out_dir / "merged.tsv") as stream:
        stream.write(format_merged(result))
    with open_atomic_text(args.out_dir / "coverage.json") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
