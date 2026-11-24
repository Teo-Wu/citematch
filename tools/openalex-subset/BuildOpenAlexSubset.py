"""Build the OpenAlex subset by hand (not a Snakemake rule).

This tool was used for the thesis experiments and is kept here for
reproducibility; the pipeline does not call it.

This script exists only for the local development and benchmark run. It
builds a small frozen corpus for one benchmark split, in the style
of dev207b, from the gold labels, the version classes and the extracted
extractions of that split, using the OpenAlex API. A full-scale run does not
use this script at all: it reads the real OpenAlex data directly, which
has the same format, and never builds a subset. The frozen dev207b subset is
reused as data and is not rebuilt.

Output. Two files are written: ``works.jsonl``, OpenAlex data in exactly the
format that ``citematch.storage.openalex.read_openalex`` accepts, sorted by
numeric OpenAlex id, and a manifest (JSON) that describes the build.
Each is written atomically, so a halted or failed build leaves no partial
file behind. DOIs are stored bare and lower-case (``normalise_doi``) and
arXiv ids without prefix and version suffix (``normalise_arxiv_id``), both
from ``citematch.linking.resolve_ids``. This tool writes no identity
buckets: they are built from the finished works file afterwards with
``tools/openalex-subset/BuildIdentityBuckets.py`` (tools do not import each
other). Under the identity-bucket rule a preprint and its journal version
that share an arXiv id in OpenAlex merge into one bucket; that is accepted.

Layers. A work is in the subset because of one of four layers, listed in
priority order; a work that qualifies for several layers is counted only in
the first one, so the layer counts add up to the subset size.

1. ``gold``: every gold work and every member of its version class, looked
   up by key (OpenAlex id, DOI or arXiv id). These are always included.
   A key that OpenAlex does not know is not an error; it is listed in the
   manifest as missing.
2. ``search``: for every successfully extracted, non-empty title, the top
   ``search_top`` OpenAlex title-search hits. This is what the retrieval
   step would see for the benchmark, so the decision meets realistic
   competition. A title is searched once, however many entries share it.
3. ``hard_negative``: for every gold work found, the top
   ``hard_author_top`` works of the same first author within
   ``hard_year_window`` years of the gold year. These are the confusable
   works, such as other papers of the same author. The first author is
   identified by the OpenAlex author id that the client took from the
   authorships of the gold record it had already fetched, without any
   extra lookup; only if the record has no author id the name string is
   used as a fallback.
4. ``random``: distractors drawn with the OpenAlex ``sample`` and the
   configured seed. The requested count is ``random_ratio`` times the number
   of works in the other layers and is computed once, after all other
   layers. Works already in the subset are dropped and not replaced, so the
   layer can be smaller than requested; the manifest records the requested
   and the actual size.

Determinism. The build is a pure function of its inputs, the config
(including the seed) and the API responses. Inputs are processed in sorted
order (entries by id, titles by their normalised text, gold keys by scheme
and value), the output is sorted, and no timestamp is written. Given the
same responses the OpenAlex data is byte-identical. The manifest repeats this:
it holds the sha256 of the OpenAlex data, so a rebuilt subset can be checked
against the frozen one by that hash. The one run-dependent field is
``api_calls``, which counts the network requests of this run only and is
therefore 0 when a rebuild is served from the response cache.

API budget and frugality. Every request attempt is counted. Before each
client call the builder checks the requests made in this run against
``max_api_calls`` (a plain cap on network requests) and raises
``StageHaltError`` as soon as the cap is reached; nothing is written in
that case. A client method issues a small, bounded number of requests, so
the cap can be exceeded by at most one method call. The real client
(``HttpOpenAlexClient``) keeps every raw API response on disk under its
cache directory, keyed by the request (never by credentials), so a rerun
or a resumed build after a halt spends nothing for requests already
answered. Requests that fail with HTTP 429, a 5xx status or a connection
error are retried up to ``max_retries`` times with exponential backoff,
honouring ``Retry-After``; every attempt counts as a call. Any other error
status stops the build with a clear error, except 404 on a lookup, which
means "missing".

Credentials. The API key is read only from the environment variable
``OPENALEX_API_KEY``, and the contact address for the polite pool only from
``OPENALEX_MAILTO`` (or ``--mailto``). No configuration file, in particular
nothing below ``~/.config``, is ever read. The key never enters a cache key,
a log line, an exception message, the manifest or any other file.

Testing seam. All HTTP access sits behind the small ``OpenAlexClient``
protocol, and the real client takes its transport as a parameter, so tests
use a fake and never touch the network.

Input: gold labels, version classes and extracted fields, which exist
only for the benchmark. Run it by hand with ``uv run``.

Budget handling is simple: no ledger, a call cap and a cache. PubMed ids are
taken from the API record.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from citematch.core.contracts import (
    CitematchError,
    ConfigError,
    Extraction,
    ExtractStatus,
    GoldLabel,
    KeyScheme,
    OpenAlexId,
    StageHaltError,
    VersionClass,
    Work,
    WorkKey,
    openalex_id_order,
)
from citematch.core.text import normalise_arxiv_id, normalise_doi
from citematch.storage.jsonl import (
    read_extractions,
    read_labels,
    read_version_classes,
)
from citematch.storage.openalex import project_openalex_work
from citematch.storage.records import work_to_dict

API_KEY_ENV = "OPENALEX_API_KEY"
MAILTO_ENV = "OPENALEX_MAILTO"
API_URL = "https://api.openalex.org/works"
# OpenAlex supports ``per_page`` up to 100; 200 is deprecated legacy behaviour
# (verified 2026-10-11, help.openalex.org).
MAX_PAGE_SIZE = 100
MAX_FILTER_VALUES = 100
# ``sample`` accepts at most 10,000 records per query (verified 2026-10-11,
# help.openalex.org).
SAMPLE_LIMIT = 10_000
RETRY_AFTER_MAX_SECONDS = 60.0
ARXIV_DOI_PREFIX = "10.48550/arxiv."
MANIFEST_FORMAT_VERSION = 1
SELECT_FIELDS = (
    "id,title,display_name,authorships,publication_year,doi,ids,"
    "primary_location,locations,cited_by_count"
)
LAYERS = ("gold", "search", "hard_negative", "random")
RETRY_BASE_SECONDS = 1.0
BUDGET_EXIT_CODE = 2


@dataclass(frozen=True)
class OpenAlexSubsetConfig:
    """The sizes and limits of one subset build.

    The config is recorded in the manifest, so a frozen subset documents how
    it was made. ``__post_init__`` rejects invalid values with a
    ``ConfigError``.

    Attributes
    ----------
    seed:
        Seed of the random layer; passed to the OpenAlex ``sample`` query.
    search_top:
        Hits kept per extracted title in the search layer, at least 1.
    hard_author_top:
        Works kept per gold first author in the hard-negative layer, at
        least 1.
    hard_year_window:
        Years before and after the gold year in which same-author works are
        taken as hard negatives, at least 0.
    random_ratio:
        Size of the random layer as a multiple of the works of all other
        layers; 0 switches the layer off.
    batch_size:
        Keys per lookup call in the gold layer, at least 1.
    max_api_calls:
        The API budget: the build halts when this run has made this many
        network requests (cache hits are free), at least 1.
    """

    seed: int = 42
    search_top: int = 50
    hard_author_top: int = 20
    hard_year_window: int = 2
    random_ratio: float = 3.0
    batch_size: int = 50
    max_api_calls: int = 2000

    def __post_init__(self) -> None:
        """Check the limits of the fields.

        Raises
        ------
        ConfigError:
            If a size is outside its limits (``search_top`` and
            ``hard_author_top`` at most 100, the size of an OpenAlex
            page, ``batch_size`` at most 100, the size of an ``OR`` filter) or the
            ratio is negative.
        """
        minimums = {
            "search_top": (self.search_top, 1),
            "hard_author_top": (self.hard_author_top, 1),
            "hard_year_window": (self.hard_year_window, 0),
            "batch_size": (self.batch_size, 1),
            "max_api_calls": (self.max_api_calls, 1),
        }
        for name, (value, minimum) in minimums.items():
            if value < minimum:
                raise ConfigError(f"{name} must be at least {minimum}, got {value}")
        maximums = {
            "search_top": (self.search_top, MAX_PAGE_SIZE),
            "hard_author_top": (self.hard_author_top, MAX_PAGE_SIZE),
            "batch_size": (self.batch_size, MAX_FILTER_VALUES),
        }
        for name, (value, maximum) in maximums.items():
            if value > maximum:
                raise ConfigError(f"{name} must be at most {maximum}, got {value}")
        if self.random_ratio < 0 or math.isnan(self.random_ratio):
            raise ConfigError(f"random_ratio must be >= 0, got {self.random_ratio}")


@dataclass(frozen=True)
class OpenAlexSubsetArtifacts:
    """The files written by the OpenAlex-subset builder.

    Attributes
    ----------
    openalex:
        The works JSONL of the subset.
    manifest:
        The JSON manifest of the build.
    """

    openalex: Path
    manifest: Path


@dataclass(frozen=True)
class AuthorRef:
    """A first author, by OpenAlex author id if known, else by name.

    Attributes
    ----------
    author_id:
        The short OpenAlex author id such as ``A123``, or ``None`` if the
        gold record had none.
    name:
        The author's name string, used only when ``author_id`` is ``None``.
    """

    author_id: str | None
    name: str


class OpenAlexClient(Protocol):
    """The OpenAlex access that the OpenAlex-subset builder needs, and nothing more.

    The real implementation is ``HttpOpenAlexClient``; tests pass a fake.
    A client returns ``Work`` records with a short OpenAlex id, ``doi``
    taken from the record, ``arxiv_id`` filled from an arXiv DOI or an arXiv
    landing page if there is one, and the PubMed and PMC ids if present. Hits
    come back in the rank order of OpenAlex. One method call may issue a
    small, bounded number of requests; every request attempt counts in
    ``api_calls``.
    """

    @property
    def api_calls(self) -> int:
        """Number of network requests made so far; cache hits do not count."""
        ...

    def get_works(self, keys: Sequence[WorkKey]) -> Sequence[Work]:
        """Look up works by key; keys that OpenAlex does not know are skipped."""
        ...

    def get_first_author_id(self, work: Work) -> str | None:
        """Return the OpenAlex author id of the first author of ``work``.

        The id comes from the authorships of a record the client has
        already fetched; this method never makes a request. It returns
        ``None`` if the record is unknown or has no author id.
        """
        ...

    def search_title(self, title: str, limit: int) -> Sequence[Work]:
        """Return the top ``limit`` works for a title search."""
        ...

    def search_first_author(
        self, author: AuthorRef, years: tuple[int, int] | None, limit: int
    ) -> Sequence[Work]:
        """Return up to ``limit`` works of ``author``, by id or else by name.

        ``years`` is an inclusive publication-year range, or ``None`` for
        no restriction.
        """
        ...

    def sample_random(self, seed: int, count: int) -> Sequence[Work]:
        """Return ``count`` random works, reproducible for one ``seed``."""
        ...


class OpenAlexRequestError(CitematchError):
    """A request to OpenAlex failed for good; the message never holds the key."""


@dataclass(frozen=True)
class HttpResponse:
    """One HTTP answer: status code (0 for a connection error), headers, body."""

    status: int
    headers: Mapping[str, str]
    body: bytes


Fetch = Callable[[str], HttpResponse]


def fetch_with_urllib(url: str) -> HttpResponse:
    """Fetch ``url`` with the standard library; the default transport.

    An HTTP error status is returned as a response; connection failures
    (``OSError``, ``http.client.HTTPException``) propagate and are handled
    as retryable by the client.
    """
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            body = response.read()
            return HttpResponse(response.status, dict(response.headers), body)
    except urllib.error.HTTPError as error:
        return HttpResponse(error.code, dict(error.headers), b"")


def _as_object(value: object) -> dict[str, object]:
    """Return ``value`` as a JSON object or an empty one."""
    if isinstance(value, dict):
        return {str(k): v for k, v in value.items()}
    return {}


def _as_list(value: object) -> list[object]:
    """Return ``value`` as a JSON array or an empty one."""
    return list(value) if isinstance(value, list) else []


def _parse_body(body: bytes) -> dict[str, object] | None:
    """Return the body as a JSON object, or ``None`` if it is not one."""
    try:
        parsed = json.loads(body)
    except ValueError:
        return None
    return _as_object(parsed) if isinstance(parsed, dict) else None


def _as_str(value: object) -> str | None:
    """Return ``value`` if it is a non-empty string, else ``None``."""
    return value if isinstance(value, str) and value else None


class HttpOpenAlexClient:
    """The real OpenAlex client: HTTP requests behind an on-disk response cache.

    Every valid raw API response is stored in ``cache_dir`` under a key
    derived from the request URL without credentials, so a rebuild costs
    nothing and an interrupted build can resume. A 404 is cached as
    "missing" as well. The key is read from ``OPENALEX_API_KEY`` and the
    contact address from ``OPENALEX_MAILTO``; nothing else is consulted, in
    particular no file below ``~/.config``. The credentials are sent on the
    wire only; they are never part of a cache key, a cache file, a log line
    or an exception message.

    The client owns the call cap: before every request attempt, retries and
    pages included, it raises ``StageHaltError`` if ``max_calls`` attempts
    were already made. Requests that fail with HTTP 429, a 5xx status, a
    connection error (``OSError``, ``http.client.HTTPException``) or a 200
    answer that is not a JSON object are retried up to ``max_retries``
    times with exponential backoff, honouring a numeric ``Retry-After``
    (at most 60 seconds); each attempt counts in ``api_calls``. A body is
    cached only after it was validated. Any other error status raises
    ``OpenAlexRequestError`` that names the request without the key.

    The client remembers the first-author id of every record it parses, for
    ``get_first_author_id``. A record without a usable OpenAlex id is
    skipped; a record whose first authorship has no name gets no authors.
    """

    def __init__(
        self,
        cache_dir: Path,
        max_retries: int = 3,
        *,
        max_calls: int | None = None,
        mailto: str | None = None,
        fetch: Fetch = fetch_with_urllib,
        sleep: Callable[[float], None] = time.sleep,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        """Remember the cache directory and read the credentials.

        Parameters
        ----------
        cache_dir:
            Directory of the raw response cache; created on first use.
        max_retries:
            Retries after the first attempt, at least 0.
        max_calls:
            Cap on request attempts of this client, ``None`` for no cap.
        mailto:
            Contact address; overrides ``OPENALEX_MAILTO``.
        fetch:
            The transport; tests pass a fake.
        sleep:
            The waiting function; tests pass a recorder.
        environ:
            The environment to read credentials from; the process
            environment if ``None``.
        """
        env = os.environ if environ is None else environ
        self._cache_dir = cache_dir
        self._max_retries = max(0, max_retries)
        self._max_calls = max_calls
        self._api_key = env.get(API_KEY_ENV, "").strip() or None
        self._mailto = (mailto or env.get(MAILTO_ENV, "")).strip() or None
        self._fetch = fetch
        self._sleep = sleep
        self._calls = 0
        self._first_author_ids: dict[str, str] = {}

    @property
    def api_calls(self) -> int:
        """Number of network requests made so far; cache hits do not count."""
        return self._calls

    def get_works(self, keys: Sequence[WorkKey]) -> Sequence[Work]:
        """Look up works by key with one ``filter`` request per key scheme.

        A DOI that contains a comma or a bar cannot be written in a filter
        value; such a key is not requested and therefore counts as missing.
        """
        values: dict[str, list[str]] = {"openalex": [], "doi": []}
        for key in keys:
            match key.scheme:
                case KeyScheme.OPENALEX:
                    values["openalex"].append(key.value)
                case KeyScheme.DOI:
                    values["doi"].append(normalise_doi(key.value))
                case KeyScheme.ARXIV:
                    arxiv = normalise_arxiv_id(key.value)
                    values["doi"].append(f"{ARXIV_DOI_PREFIX}{arxiv}")
        works: list[Work] = []
        for field in ("openalex", "doi"):
            usable = {v for v in values[field] if "," not in v and "|" not in v}
            if usable:
                joined = "|".join(sorted(usable))
                works.extend(
                    self._query({"filter": f"{field}:{joined}"}, MAX_PAGE_SIZE)
                )
        return works

    def get_first_author_id(self, work: Work) -> str | None:
        """Return the remembered first-author id of ``work``; no request."""
        return self._first_author_ids.get(work.work_id)

    def search_title(self, title: str, limit: int) -> Sequence[Work]:
        """Return the top ``limit`` works of a ``title.search`` filter."""
        words = re.sub(r"[,|]", " ", title)
        return self._query({"filter": f"title.search:{words}"}, limit)

    def search_first_author(
        self, author: AuthorRef, years: tuple[int, int] | None, limit: int
    ) -> Sequence[Work]:
        """Return works by author id or name, most cited first."""
        if author.author_id is not None:
            clauses = [f"authorships.author.id:{author.author_id}"]
        else:
            name = re.sub(r"[,|]", " ", author.name)
            clauses = [f"raw_author_name.search:{name}"]
        if years is not None:
            clauses.append(f"from_publication_date:{years[0]}-01-01")
            clauses.append(f"to_publication_date:{years[1]}-12-31")
        return self._query(
            {"filter": ",".join(clauses), "sort": "cited_by_count:desc"}, limit
        )

    def sample_random(self, seed: int, count: int) -> Sequence[Work]:
        """Return a seeded OpenAlex ``sample`` of ``count`` works, page by page.

        Every page is requested with the same page size, because a changing
        page size would change which records a page holds; the result is cut
        to ``count``.

        Raises
        ------
        ConfigError:
            If ``count`` is above ``SAMPLE_LIMIT``.
        """
        if count > SAMPLE_LIMIT:
            raise ConfigError(f"sample size {count} is above {SAMPLE_LIMIT}")
        works: list[Work] = []
        for page in range(1, math.ceil(count / MAX_PAGE_SIZE) + 1):
            params = {"sample": str(count), "seed": str(seed), "page": str(page)}
            works.extend(self._query(params, MAX_PAGE_SIZE))
        return works[:count]

    def _query(self, params: Mapping[str, str], limit: int) -> list[Work]:
        """Run one query for at most ``limit`` records and parse the answer.

        The page size is ``limit`` capped at 100, so a query for ``limit``
        records is one page; ``sample_random`` passes 100 for every page.
        """
        full = {
            **params,
            "per_page": str(min(limit, MAX_PAGE_SIZE)),
            "select": SELECT_FIELDS,
        }
        query = urllib.parse.urlencode(sorted(full.items()), safe=",:|")
        body = self._get(f"{API_URL}?{query}")
        if body is None:
            return []
        works: list[Work] = []
        for raw in _as_list(body.get("results")):
            work = self._parse_work(_as_object(raw))
            if work is not None:
                works.append(work)
        return works[:limit]

    def _read_cache(self, path: Path) -> dict[str, object] | None:
        """Return the valid cached body at ``path``, else ``None``."""
        try:
            return _parse_body(path.read_bytes())
        except OSError:
            return None

    def _get(self, url: str) -> dict[str, object] | None:
        """Return the parsed body for the credential-free ``url``.

        The answer comes from the disk cache if possible. Returns ``None``
        for a 404 (cached as missing). Raises ``OpenAlexRequestError`` for
        any other failure once the retries are used up and
        ``StageHaltError`` if the call cap is reached.
        """
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        path = self._cache_dir / digest[:2] / f"{digest}.json"
        missing = path.with_suffix(".404")
        if missing.exists():
            return None
        if (cached := self._read_cache(path)) is not None:
            return cached
        auth: dict[str, str] = {}
        if self._api_key:
            auth["api_key"] = self._api_key
        if self._mailto:
            auth["mailto"] = self._mailto
        real_url = url + ("&" + urllib.parse.urlencode(auth) if auth else "")
        status = 0
        for attempt in range(self._max_retries + 1):
            if self._max_calls is not None and self._calls >= self._max_calls:
                raise StageHaltError(
                    f"API budget exhausted: {self._calls} requests made, "
                    f"max_api_calls is {self._max_calls}; cached responses "
                    "are kept, rerun to continue or raise the cap"
                )
            self._calls += 1
            response = self._fetch_safely(real_url)
            status = response.status
            if status == 200 and (body := _parse_body(response.body)) is not None:
                self._write_cache(path, response.body)
                return body
            if status == 404:
                self._write_cache(missing, b"")
                return None
            if status != 200 and not (
                status in (0, 429) or status >= 500
            ):
                raise OpenAlexRequestError(f"HTTP {status} for {url}")
            if attempt < self._max_retries:
                self._sleep(self._get_delay(response, attempt))
        raise OpenAlexRequestError(
            f"HTTP {status} (or an invalid body) for {url} after "
            f"{self._max_retries} retries"
        )

    def _fetch_safely(self, url: str) -> HttpResponse:
        """Call the transport; a connection failure becomes status 0."""
        try:
            return self._fetch(url)
        except (OSError, http.client.HTTPException):
            return HttpResponse(0, {}, b"")

    @staticmethod
    def _write_cache(path: Path, body: bytes) -> None:
        """Write a cache file atomically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.tmp")
        temp.write_bytes(body)
        temp.replace(path)

    @staticmethod
    def _get_delay(response: HttpResponse, attempt: int) -> float:
        """Return the seconds to wait: ``Retry-After`` if numeric, else backoff.

        The wait is at most 60 seconds.
        """
        wait = RETRY_BASE_SECONDS * float(2**attempt)
        for name, value in response.headers.items():
            if name.lower() == "retry-after" and value.strip().isdigit():
                wait = float(value.strip())
        return min(wait, RETRY_AFTER_MAX_SECONDS)

    def _parse_work(self, raw: dict[str, object]) -> Work | None:
        """Convert one OpenAlex record into a ``Work``; remember its author id.

        The projection is the shared ``project_openalex_work``. Returns
        ``None`` for a record without a usable OpenAlex id.
        """
        work = project_openalex_work(raw)
        if work is None:
            return None
        authorships = _as_list(raw.get("authorships"))
        if authorships and work.authors is not None:
            first = _as_object(_as_object(authorships[0]).get("author"))
            author_id = _as_str(first.get("id"))
            if author_id is not None:
                self._first_author_ids[work.work_id] = author_id.rsplit("/", 1)[-1]
        return work


def _normalise_key(key: WorkKey) -> WorkKey:
    """Return the key with its value in the normal form of its scheme."""
    if key.scheme == KeyScheme.DOI:
        return WorkKey(key.scheme, normalise_doi(key.value))
    if key.scheme == KeyScheme.ARXIV:
        return WorkKey(key.scheme, normalise_arxiv_id(key.value))
    return key


def _normalise_work(work: Work) -> Work:
    """Return the work with DOI and arXiv id in their stored form."""
    return dataclasses.replace(
        work,
        doi=normalise_doi(work.doi) if work.doi else None,
        arxiv_id=normalise_arxiv_id(work.arxiv_id) if work.arxiv_id else None,
    )


def _has_key(work: Work, key: WorkKey) -> bool:
    """Tell whether the (normalised) work is the one that ``key`` names."""
    match key.scheme:
        case KeyScheme.OPENALEX:
            return work.work_id == key.value
        case KeyScheme.DOI:
            return work.doi == key.value
        case KeyScheme.ARXIV:
            return work.arxiv_id == key.value


class _Budget:
    """Guards the call cap of one build run."""

    def __init__(self, client: OpenAlexClient, cap: int) -> None:
        self._client = client
        self._cap = cap
        self._start = client.api_calls

    def get_used(self) -> int:
        """Return the network requests made by this run."""
        return self._client.api_calls - self._start

    def check(self) -> None:
        """Raise ``StageHaltError`` if the cap is reached before the next call."""
        if self.get_used() >= self._cap:
            raise StageHaltError(
                f"API budget exhausted: {self.get_used()} requests made, "
                f"max_api_calls is {self._cap}; cached responses are kept, "
                "rerun to continue or raise the cap"
            )


def _batches[T](items: Sequence[T], size: int) -> Iterable[Sequence[T]]:
    """Yield consecutive slices of ``items`` of at most ``size`` elements."""
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _normalise_title(title: str) -> str:
    """Return the title case-folded with collapsed whitespace."""
    return " ".join(title.casefold().split())


def _write_pair(first: tuple[Path, str], second: tuple[Path, str]) -> None:
    """Write two files so that a failure cannot leave a stale pair.

    The output directories are created. Both files are written under
    temporary names first; only then is an old ``second`` file removed and
    both renamed, so a failure while writing leaves the old files untouched
    and a crash between the two renames leaves no manifest rather than a
    manifest of other OpenAlex data.
    """
    temps: list[tuple[Path, Path]] = []
    try:
        for path, text in (first, second):
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(f".{path.name}.tmp")
            temp.write_text(text, encoding="utf-8")
            temps.append((temp, path))
        second[0].unlink(missing_ok=True)
        for temp, path in temps:
            temp.replace(path)
    finally:
        for temp, _ in temps:
            temp.unlink(missing_ok=True)


def _wanted_keys(
    labels: Sequence[GoldLabel], classes: Sequence[VersionClass]
) -> list[WorkKey]:
    """Return the sorted, normalised keys of all gold works and version members."""
    wanted = {_normalise_key(label.work_id) for label in labels}
    for version_class in classes:
        wanted.add(_normalise_key(version_class.gold))
        wanted.update(_normalise_key(member) for member in version_class.members)
    return sorted(wanted, key=lambda k: (k.scheme.value, k.value))


def _search_titles(extractions: Sequence[Extraction]) -> dict[str, str]:
    """Map each normalised title of a successful extraction to its first spelling."""
    titles: dict[str, str] = {}
    for extraction in sorted(extractions, key=lambda c: c.entry_id):
        if extraction.status == ExtractStatus.OK and extraction.title:
            normalised = _normalise_title(extraction.title)
            if normalised:
                titles.setdefault(normalised, extraction.title)
    return titles


def _year_range(members: Sequence[Work], window: int) -> tuple[int, int] | None:
    """Return the gold years of ``members`` widened by ``window``, if all are known."""
    if not all(m.year is not None for m in members):
        return None
    low = min(m.year for m in members if m.year is not None)
    high = max(m.year for m in members if m.year is not None)
    return (low - window, high + window)


class _SubsetBuilder:
    """Collects the works of the four layers of one build run.

    The works are kept in ``subset`` with the layer that first added them.
    Every network call is preceded by a check of the call budget.
    """

    def __init__(self, client: OpenAlexClient, config: OpenAlexSubsetConfig) -> None:
        self._client = client
        self._config = config
        self.budget = _Budget(client, config.max_api_calls)
        self.subset: dict[OpenAlexId, tuple[Work, str]] = {}

    def _add(self, works: Iterable[Work], layer: str) -> list[Work]:
        """Add the works not yet present to ``layer`` and return those added."""
        added = []
        for work in works:
            normalised = _normalise_work(work)
            if normalised.work_id not in self.subset:
                self.subset[normalised.work_id] = (normalised, layer)
                added.append(normalised)
        return added

    def count_layers(self) -> dict[str, int]:
        """Return the number of works per layer."""
        counts = {layer: 0 for layer in LAYERS}
        for _, layer in self.subset.values():
            counts[layer] += 1
        return counts

    def add_gold(self, keys: Sequence[WorkKey]) -> tuple[list[Work], list[str]]:
        """Layer 1: fetch the works for ``keys``.

        Returns the added works and the sorted ``scheme:value`` strings of the
        keys that OpenAlex does not know.
        """
        found: list[Work] = []
        for batch in _batches(keys, self._config.batch_size):
            self.budget.check()
            found.extend(_normalise_work(w) for w in self._client.get_works(batch))
        gold_works = self._add(found, "gold")
        missing = sorted(
            f"{key.scheme.value}:{key.value}"
            for key in keys
            if not any(_has_key(work, key) for work in found)
        )
        return gold_works, missing

    def add_search(self, extractions: Sequence[Extraction]) -> None:
        """Layer 2: add the search hits for the extracted titles."""
        titles = _search_titles(extractions)
        for normalised_title in sorted(titles):
            self.budget.check()
            hits = self._client.search_title(
                titles[normalised_title], self._config.search_top
            )
            self._add(hits, "search")

    def add_hard_negatives(self, gold_works: Sequence[Work]) -> None:
        """Layer 3: add works of the gold first authors.

        One query per author (by id; by name only if there is no id), with
        the year range covering all gold years of that author.
        """
        groups: dict[tuple[str | None, str | None], list[Work]] = {}
        refs: dict[tuple[str | None, str | None], AuthorRef] = {}
        for work in sorted(gold_works, key=lambda w: openalex_id_order(w.work_id)):
            if not work.authors:
                continue
            ref = AuthorRef(self._client.get_first_author_id(work), work.authors[0])
            group = (ref.author_id, None if ref.author_id else ref.name)
            groups.setdefault(group, []).append(work)
            refs.setdefault(group, ref)
        for group, members in groups.items():
            years = _year_range(members, self._config.hard_year_window)
            self.budget.check()
            hits = self._client.search_first_author(
                refs[group], years, self._config.hard_author_top
            )
            self._add(hits, "hard_negative")

    def add_random(self) -> tuple[int, int, int]:
        """Layer 4: add seeded random distractors, sized from the other layers.

        Returns the wanted size, the requested size and the number of works
        actually added.
        """
        wanted_size = round(self._config.random_ratio * len(self.subset))
        requested = min(wanted_size, SAMPLE_LIMIT)
        actual = 0
        if requested > 0:
            self.budget.check()
            sample = self._client.sample_random(self._config.seed, requested)
            actual = len(self._add(sample, "random"))
        return wanted_size, requested, actual


def build_openalex_subset(
    labels: Sequence[GoldLabel],
    classes: Sequence[VersionClass],
    extractions: Sequence[Extraction],
    client: OpenAlexClient,
    config: OpenAlexSubsetConfig,
    out_openalex: Path,
    out_manifest: Path,
) -> OpenAlexSubsetArtifacts:
    """Build the subset and write the OpenAlex data and the manifest.

    The layers, their order, the sorting and the determinism guarantee are
    described in the module docstring. DOI and arXiv id of every work are
    normalised before they are written.

    The manifest is a JSON object with sorted keys and these fields:
    ``format_version``, ``seed``, ``config`` (all fields of ``OpenAlexSubsetConfig``),
    ``layer_counts`` (works per layer, ``gold``, ``search``,
    ``hard_negative`` and ``random``, adding up to ``work_count``),
    ``random_wanted`` (``random_ratio`` times the other layers),
    ``random_requested`` (that, limited to the OpenAlex sample limit of
    10,000, verified 2026-10-11) and ``random_actual`` (the size
    reached after dropping works already in the subset), ``work_count``,
    ``missing_keys`` (gold and version members that OpenAlex does not know,
    as ``scheme:value``, sorted), ``api_calls`` (network requests of this
    run only, 0 for a rebuild from the cache) and ``openalex_sha256``.

    Parameters
    ----------
    labels:
        Gold labels; their works are always included.
    classes:
        Version classes; their members are always included.
    extractions:
        Extracted extractions whose titles drive the search queries; entries
        that are not successful or have no title are ignored.
    client:
        The OpenAlex access; a fake in tests.
    config:
        Sizes, seed and API budget.
    out_openalex:
        Path of the OpenAlex file to write.
    out_manifest:
        Path of the manifest file to write.

    Returns
    -------
    OpenAlexSubsetArtifacts:
        The two written files.

    Raises
    ------
    StageHaltError:
        If this run's requests reach ``config.max_api_calls`` before the
        build completes; the message names the requests made and the
        cap, and no output file is written. The cached responses stay, so a
        rerun continues where the build stopped.
    """
    builder = _SubsetBuilder(client, config)
    keys = _wanted_keys(labels, classes)
    gold_works, missing = builder.add_gold(keys)
    builder.add_search(extractions)
    builder.add_hard_negatives(gold_works)
    wanted_size, requested, actual = builder.add_random()
    ordered = sorted(
        builder.subset.values(), key=lambda p: openalex_id_order(p[0].work_id)
    )
    lines = "".join(
        json.dumps(work_to_dict(w), ensure_ascii=False) + "\n" for w, _ in ordered
    )
    manifest = {
        "format_version": MANIFEST_FORMAT_VERSION,
        "seed": config.seed,
        "config": dataclasses.asdict(config),
        "layer_counts": builder.count_layers(),
        "random_wanted": wanted_size,
        "random_requested": requested,
        "random_actual": actual,
        "work_count": len(builder.subset),
        "missing_keys": missing,
        "api_calls": builder.budget.get_used(),
        "openalex_sha256": hashlib.sha256(lines.encode("utf-8")).hexdigest(),
    }
    _write_pair(
        (out_openalex, lines),
        (out_manifest, json.dumps(manifest, indent=2, sort_keys=True) + "\n"),
    )
    return OpenAlexSubsetArtifacts(out_openalex, out_manifest)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildOpenAlexSubset")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--extractions", type=Path, required=True)
    parser.add_argument(
        "--out-openalex",
        type=Path,
        required=True,
        help="the subset works, one *.jsonl file; as --openalex of the stages "
        "it may also be placed in a directory of chunks",
    )
    parser.add_argument("--out-manifest", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=OpenAlexSubsetConfig.seed)
    parser.add_argument(
        "--random-ratio", type=float, default=OpenAlexSubsetConfig.random_ratio
    )
    parser.add_argument(
        "--max-api-calls", type=int, default=OpenAlexSubsetConfig.max_api_calls
    )
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--mailto", default=None, help=f"overrides {MAILTO_ENV}")
    return parser


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, read the inputs, build the subset and write it.

    The client is an ``HttpOpenAlexClient`` on ``--cache-dir``.

    Parameters
    ----------
    argv:
        The command-line arguments without the program name.

    Returns
    -------
    int:
        The process exit code; 2 if the API budget halted the build.
    """
    args = build_parser().parse_args(argv)
    labels = read_labels(args.labels)
    classes = read_version_classes(args.classes)
    extractions = read_extractions(args.extractions)
    client = HttpOpenAlexClient(
        args.cache_dir,
        args.max_retries,
        max_calls=args.max_api_calls,
        mailto=args.mailto,
    )
    config = OpenAlexSubsetConfig(
        seed=args.seed,
        random_ratio=args.random_ratio,
        max_api_calls=args.max_api_calls,
    )
    try:
        build_openalex_subset(
            labels,
            classes,
            extractions,
            client,
            config,
            args.out_openalex,
            args.out_manifest,
        )
    except StageHaltError as error:
        print(f"BuildOpenAlexSubset: {error}", file=sys.stderr)
        return BUDGET_EXIT_CODE
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
