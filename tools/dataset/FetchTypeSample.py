"""Fetch a seeded sample of OpenAlex works per work type for the synthetic set.

The local OpenAlex corpus carries no work type, so this tool asks the public
OpenAlex API for a sample of works of each class (journal, conference, arXiv
preprint, book chapter, thesis, report, and software, data or web) and keeps
the works that the local index contains. Every sampled work has at least one
citation, and each class follows the field mix of the silver set: the main
research field of a seeded subset of the silver gold works gives the share of
each field, and each class is sampled per field in proportion to it.

How the classes are decided:

- Journal and conference share the OpenAlex types article, review and letter;
  the type of the primary source (journal or conference) separates them.
- An arXiv preprint has the type preprint and arXiv as its primary source. It
  is dropped when it has a published twin inside OpenAlex: a location whose
  source is a journal or a conference, or a DOI that is not an arXiv DOI.
- Book and book chapter form one class, dissertation is a thesis, report and
  standard are reports, dataset and software form the last class. Paratext,
  errata and retractions are never requested.

Each class is fetched at four times its target with the OpenAlex ``sample``
parameter and the seed 42. When fewer than twice the target are present in the
local index, up to three further rounds with the seeds 43, 44 and 45 are
fetched, and their works are added without duplicates.

Every raw response is stored gzipped under ``OUT/cache/`` with the SHA-256 of
its URL as the name, and ``OUT/requests.jsonl`` lists the URLs in order of
first use. A second run reads the cache and sends no request; ``--offline``
makes a cache miss an error. The URLs never contain the key, which is read
only from ``OPENALEX_API_KEY`` and only when it is set.

Outputs: ``OUT/field_mix.json``, ``OUT/selected/<class>.jsonl`` with the
present works of each class, and ``OUT/counts.json`` with the counts, filters,
seeds and the final factor of each class. The index directory is taken from
``--index-dir`` or ``CITEMATCH_INDEX_DIR`` and is opened read-only; it is
never written into any output.

Run it by hand from the repository root with
``uv run --frozen python tools/dataset/FetchTypeSample.py``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

from citematch.core.constants import (
    OPENALEX_URL_PREFIX,
    SYNTH_REQUEST_ATTEMPTS,
    SYNTH_REQUEST_INTERVAL_SECONDS,
    SYNTH_REQUEST_TIMEOUT_SECONDS,
    SYNTH_RETRY_PAUSE_SECONDS,
    TYPE_SAMPLE_API_KEY_ENV,
    TYPE_SAMPLE_ARXIV_DOI_PREFIX,
    TYPE_SAMPLE_ARXIV_SOURCE_ID,
    TYPE_SAMPLE_EXTRA_ROUNDS,
    TYPE_SAMPLE_FIELD_MIX_WORKS,
    TYPE_SAMPLE_FIELD_PREFIX,
    TYPE_SAMPLE_ID_BATCH,
    TYPE_SAMPLE_INDEX_DIR_ENV,
    TYPE_SAMPLE_MAX_SAMPLE,
    TYPE_SAMPLE_MIN_PRESENT_FACTOR,
    TYPE_SAMPLE_OVERSAMPLE,
    TYPE_SAMPLE_PER_PAGE,
    TYPE_SAMPLE_SEED,
    TYPE_SAMPLE_SELECT,
    TYPE_SAMPLE_SOURCE_TYPES,
    TYPE_SAMPLE_TARGETS,
    TYPE_SAMPLE_TWIN_SOURCE_TYPES,
    TYPE_SAMPLE_USER_AGENT,
    TYPE_SAMPLE_WORK_TYPES,
    TYPE_SAMPLE_WORKS_URL,
)
from citematch.core.contracts import CheckError, OpenAlexId
from citematch.evaluation.dataset_io import open_index, write_jsonl
from citematch.storage import index_store
from citematch.storage.jsonl import open_atomic_text

# A fetcher takes a public URL and returns the raw bytes of the response.
type Fetcher = Callable[[str], bytes]
# A presence check tells whether the local index contains a work id.
type PresenceCheck = Callable[[OpenAlexId], bool]

# The HTTP status codes after which a request is tried again.
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class SampleClass(StrEnum):
    """The classes of works that the synthetic set draws its targets from."""

    JOURNAL = "journal"
    CONFERENCE = "conference"
    ARXIV_PREPRINT = "arxiv_preprint"
    BOOK_CHAPTER = "book_chapter"
    THESIS = "thesis"
    REPORT = "report"
    SOFTWARE_DATA_WEB = "software_data_web"


@dataclass(frozen=True)
class SampledWork:
    """One sampled work that passed the class checks, with its metadata."""

    work_id: OpenAlexId
    sample_class: SampleClass
    openalex_type: str
    source_type: str | None
    field_id: str
    cited_by_count: int
    seed: int


@dataclass(frozen=True)
class ClassCounts:
    """The counts of one class over all its sampling rounds."""

    target: int
    rounds: int
    seeds: tuple[int, ...]
    fetched: int
    wrong_type: int
    twin_dropped: int
    eligible: int
    present: int
    factor: float
    shortfall: int


class UrllibFetcher:
    """Send GET requests to the OpenAlex API with retries and a pause.

    The fetcher sends the generic User-Agent of the tool and no contact
    address. The optional key is appended to the URL just before the request,
    so it never reaches the cache, the request list or a log message. A pause
    of a fixed interval separates two requests, and status codes that signal
    overload are retried with a pause that doubles every time.
    """

    def __init__(self, api_key: str | None) -> None:
        self._api_key = api_key
        self._last_request = 0.0

    def __repr__(self) -> str:
        key = "<redacted>" if self._api_key else None
        return f"UrllibFetcher(api_key={key})"

    def __call__(self, url: str) -> bytes:
        """Return the body of a successful response to the given URL.

        Raises
        ------
        CheckError:
            If every attempt failed.
        """
        full_url = url
        if self._api_key:
            full_url += "&" + urllib.parse.urlencode({"api_key": self._api_key})
        request = urllib.request.Request(
            full_url, headers={"User-Agent": TYPE_SAMPLE_USER_AGENT}
        )
        pause = SYNTH_RETRY_PAUSE_SECONDS
        last_error = "no attempt"
        for _ in range(SYNTH_REQUEST_ATTEMPTS):
            wait = self._last_request + SYNTH_REQUEST_INTERVAL_SECONDS
            time.sleep(max(0.0, wait - time.monotonic()))
            self._last_request = time.monotonic()
            try:
                with urllib.request.urlopen(
                    request, timeout=SYNTH_REQUEST_TIMEOUT_SECONDS
                ) as response:
                    body: bytes = response.read()
                    return body
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_STATUS_CODES:
                    raise CheckError(
                        f"OpenAlex answered with status {error.code} for {url}"
                    ) from None
                last_error = f"status {error.code}"
            except (urllib.error.URLError, TimeoutError) as error:
                last_error = type(error).__name__
            time.sleep(pause)
            pause *= 2
        raise CheckError(f"OpenAlex request failed ({last_error}) for {url}")


def refuse_fetch(url: str) -> bytes:
    """Refuse every request; this is the fetcher of an offline run.

    Raises
    ------
    CheckError:
        Always, because the response is not in the cache.
    """
    raise CheckError(f"offline run, but no cached response for {url}")


class ResponseCache:
    """Store raw API responses gzipped, keyed by the SHA-256 of the URL.

    A response that is in the cache is read from it; any other response is
    fetched and stored before it is returned. The URLs are kept in the order
    of first use, so that the request list of a run is reproducible.
    """

    def __init__(self, directory: Path, fetcher: Fetcher) -> None:
        self._directory = directory
        self._fetcher = fetcher
        self._urls: list[str] = []
        self._seen: set[str] = set()
        self.fetched = 0
        directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def get_key(url: str) -> str:
        """Return the cache key of a URL, the hex SHA-256 of its text."""
        return hashlib.sha256(url.encode("utf-8")).hexdigest()

    def get_json(self, url: str) -> dict[str, object]:
        """Return the decoded JSON object of the response to a URL.

        Raises
        ------
        CheckError:
            If the response is not a JSON object, or if the fetcher fails.
        """
        path = self._directory / f"{self.get_key(url)}.json.gz"
        if path.is_file():
            body = gzip.decompress(path.read_bytes())
        else:
            body = self._fetcher(url)
            self.fetched += 1
            # Written through a temporary file, so that an interrupted run never
            # leaves a cut-off response that the next run would trust.
            temp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
            temp_path.write_bytes(gzip.compress(body, mtime=0))
            temp_path.replace(path)
        if url not in self._seen:
            self._seen.add(url)
            self._urls.append(url)
        return as_object(json.loads(body), url)

    def get_urls(self) -> list[str]:
        """Return the URLs used so far, in order of first use."""
        return list(self._urls)


def as_object(value: object, where: str) -> dict[str, object]:
    """Return the value as a JSON object, or raise if it is none.

    Raises
    ------
    CheckError:
        If the value is not a dictionary with string keys.
    """
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise CheckError(f"expected a JSON object in {where}")
    return {str(k): v for k, v in value.items()}


def get_results(response: dict[str, object], url: str) -> list[dict[str, object]]:
    """Return the list of result objects of one API response.

    Raises
    ------
    CheckError:
        If the response has no list of results.
    """
    results = response.get("results")
    if not isinstance(results, list):
        raise CheckError(f"the response to {url} has no list of results")
    return [as_object(item, url) for item in results]


def get_short_id(value: object, prefix: str) -> str | None:
    """Return a string id without its URL prefix, or None if it is no string."""
    if not isinstance(value, str) or not value:
        return None
    return value.removeprefix(prefix)


def get_field_id(work: dict[str, object]) -> str | None:
    """Return the short id of the main field of a work, or None if it has none."""
    topic = work.get("primary_topic")
    if not isinstance(topic, dict):
        return None
    field = topic.get("field")
    if not isinstance(field, dict):
        return None
    return get_short_id(field.get("id"), TYPE_SAMPLE_FIELD_PREFIX)


def get_source_type(location: object) -> str | None:
    """Return the source type of a location, or None if it has no source."""
    if not isinstance(location, dict):
        return None
    source = location.get("source")
    if not isinstance(source, dict):
        return None
    value = source.get("type")
    return value if isinstance(value, str) else None


def read_gold_ids(paths: Sequence[Path]) -> list[OpenAlexId]:
    """Read the distinct OpenAlex gold ids of label files, in order of first use.

    Each line of a label file is a JSON object whose ``work_id`` holds the
    ``scheme`` and the ``value`` of the gold work. Only ids of the scheme
    ``openalex`` are read.

    Raises
    ------
    CheckError:
        If a line is not a label object.
    """
    ids: dict[OpenAlexId, None] = {}
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                where = f"{path.name} line {number}"
                row = as_object(json.loads(line), where)
                work = as_object(row.get("work_id"), where)
                if work.get("scheme") == "openalex" and isinstance(
                    value := work.get("value"), str
                ):
                    ids[OpenAlexId(value)] = None
    return list(ids)


def get_hash_order(seed: int, purpose: str, item: str) -> str:
    """Return a seeded order key for an item, so choices need no random state."""
    text = f"{seed}:{purpose}:{item}".encode()
    return hashlib.blake2b(text, digest_size=16).hexdigest()


def choose_field_mix_ids(ids: Sequence[OpenAlexId], seed: int) -> list[OpenAlexId]:
    """Choose the gold ids whose fields give the field mix, in a seeded order."""
    ordered = sorted(ids, key=lambda i: get_hash_order(seed, "field-mix", i))
    return ordered[:TYPE_SAMPLE_FIELD_MIX_WORKS]


def build_url(parameters: dict[str, str]) -> str:
    """Return the works URL with the given parameters, in a fixed order."""
    query = urllib.parse.urlencode(parameters, safe=":|,>")
    return f"{TYPE_SAMPLE_WORKS_URL}?{query}"


def get_field_shares(
    ids: Sequence[OpenAlexId], cache: ResponseCache
) -> dict[str, tuple[str, float]]:
    """Look up the main field of the given works and return the share of each.

    Returns
    -------
    shares: dict[str, tuple[str, float]]
        The display name and the share of each field id, ordered by falling
        share and then by id. Works without a field are left out of the
        denominator.
    """
    counts: Counter[str] = Counter()
    names: dict[str, str] = {}
    for start in range(0, len(ids), TYPE_SAMPLE_ID_BATCH):
        batch = ids[start : start + TYPE_SAMPLE_ID_BATCH]
        url = build_url(
            {
                "filter": "openalex_id:" + "|".join(batch),
                "per_page": str(TYPE_SAMPLE_ID_BATCH),
                "select": "id,primary_topic",
            }
        )
        for work in get_results(cache.get_json(url), url):
            if (field_id := get_field_id(work)) is None:
                continue
            counts[field_id] += 1
            topic = as_object(work["primary_topic"], url)
            field = as_object(topic["field"], url)
            names[field_id] = str(field.get("display_name", ""))
    total = sum(counts.values())
    if total == 0:
        raise CheckError("none of the field-mix works has a main field")
    ordered = sorted(counts.items(), key=lambda item: (-item[1], int(item[0])))
    return {field_id: (names[field_id], n / total) for field_id, n in ordered}


def get_quotas(target: int, shares: dict[str, tuple[str, float]]) -> dict[str, int]:
    """Return the number of works to sample per field for one class and round.

    The class is sampled at the oversampling multiple of its target, split by
    field share and rounded up, and no request exceeds the largest sample that
    OpenAlex accepts.
    """
    total = TYPE_SAMPLE_OVERSAMPLE * target
    return {
        field_id: min(TYPE_SAMPLE_MAX_SAMPLE, math.ceil(total * share))
        for field_id, (_, share) in shares.items()
    }


def build_filter(sample_class: SampleClass, field_id: str) -> str:
    """Return the OpenAlex filter of one class within one field."""
    parts = [
        "type:" + "|".join(TYPE_SAMPLE_WORK_TYPES[sample_class]),
        "cited_by_count:>0",
        f"primary_topic.field.id:{field_id}",
    ]
    if source_type := TYPE_SAMPLE_SOURCE_TYPES.get(sample_class):
        parts.append(f"primary_location.source.type:{source_type}")
    if sample_class is SampleClass.ARXIV_PREPRINT:
        parts.append(f"primary_location.source.id:{TYPE_SAMPLE_ARXIV_SOURCE_ID}")
    return ",".join(parts)


def fetch_sample(
    filter_text: str, size: int, seed: int, cache: ResponseCache
) -> list[dict[str, object]]:
    """Fetch a seeded sample of the given size, page by page.

    Returns
    -------
    works: list[dict[str, object]]
        The sampled works in the order of the API, which holds fewer than
        ``size`` works when the filter matches fewer.
    """
    works: list[dict[str, object]] = []
    per_page = min(size, TYPE_SAMPLE_PER_PAGE)
    page = 1
    while len(works) < size:
        url = build_url(
            {
                "filter": filter_text,
                "sample": str(size),
                "seed": str(seed),
                "per_page": str(per_page),
                "page": str(page),
                "select": ",".join(TYPE_SAMPLE_SELECT),
            }
        )
        results = get_results(cache.get_json(url), url)
        works.extend(results)
        if len(results) < per_page:
            break
        page += 1
    return works[:size]


def has_published_twin(work: dict[str, object]) -> bool:
    """Tell whether a preprint also appears in a journal or at a conference.

    A twin is a location whose source is a journal or a conference, or a DOI
    of the work that is not an arXiv DOI.
    """
    doi = get_short_id(work.get("doi"), "https://doi.org/")
    if doi is not None and not doi.lower().startswith(TYPE_SAMPLE_ARXIV_DOI_PREFIX):
        return True
    locations = work.get("locations")
    if not isinstance(locations, list):
        return False
    return any(
        get_source_type(location) in TYPE_SAMPLE_TWIN_SOURCE_TYPES
        for location in locations
    )


def to_sampled_work(
    work: dict[str, object], sample_class: SampleClass, seed: int
) -> SampledWork | None:
    """Return the sampled work, or None if its type does not fit the class.

    Raises
    ------
    CheckError:
        If the work has no id.
    """
    work_id = get_short_id(work.get("id"), OPENALEX_URL_PREFIX)
    if work_id is None:
        raise CheckError("a sampled work has no id")
    openalex_type = work.get("type")
    if openalex_type not in TYPE_SAMPLE_WORK_TYPES[sample_class]:
        return None
    assert isinstance(openalex_type, str)
    source_type = get_source_type(work.get("primary_location"))
    required = TYPE_SAMPLE_SOURCE_TYPES.get(sample_class)
    if required is not None and source_type != required:
        return None
    count = work.get("cited_by_count")
    return SampledWork(
        work_id=OpenAlexId(work_id),
        sample_class=sample_class,
        openalex_type=openalex_type,
        source_type=source_type,
        field_id=get_field_id(work) or "",
        cited_by_count=count if isinstance(count, int) else 0,
        seed=seed,
    )


def sample_class_works(
    sample_class: SampleClass,
    shares: dict[str, tuple[str, float]],
    cache: ResponseCache,
    is_present: PresenceCheck,
) -> tuple[list[SampledWork], ClassCounts]:
    """Sample one class in seeded rounds and keep its locally present works.

    The first round uses the base seed. While fewer than the minimum multiple
    of the target are present, a further round with the next seed is fetched,
    at most the configured number of times. A work that an earlier round
    already returned is not counted again.

    Returns
    -------
    present: list[SampledWork]
        The eligible works that the local index contains, in order of round,
        field and API position.
    counts: ClassCounts
        The counts of the class over all rounds.
    """
    target = TYPE_SAMPLE_TARGETS[sample_class]
    quotas = get_quotas(target, shares)
    seen: set[str] = set()
    present: list[SampledWork] = []
    seeds: list[int] = []
    fetched = wrong_type = twin_dropped = eligible = 0
    for round_number in range(1 + TYPE_SAMPLE_EXTRA_ROUNDS):
        if round_number and len(present) >= TYPE_SAMPLE_MIN_PRESENT_FACTOR * target:
            break
        seed = TYPE_SAMPLE_SEED + round_number
        seeds.append(seed)
        for field_id, quota in quotas.items():
            filter_text = build_filter(sample_class, field_id)
            for work in fetch_sample(filter_text, quota, seed, cache):
                work_id = str(work.get("id", ""))
                if work_id in seen:
                    continue
                seen.add(work_id)
                fetched += 1
                sampled = to_sampled_work(work, sample_class, seed)
                if sampled is None:
                    wrong_type += 1
                    continue
                if sample_class is SampleClass.ARXIV_PREPRINT and has_published_twin(
                    work
                ):
                    twin_dropped += 1
                    continue
                eligible += 1
                if is_present(sampled.work_id):
                    present.append(sampled)
    counts = ClassCounts(
        target=target,
        rounds=len(seeds),
        seeds=tuple(seeds),
        fetched=fetched,
        wrong_type=wrong_type,
        twin_dropped=twin_dropped,
        eligible=eligible,
        present=len(present),
        factor=round(len(present) / target, 2),
        shortfall=max(0, TYPE_SAMPLE_MIN_PRESENT_FACTOR * target - len(present)),
    )
    return present, counts


def write_json(path: Path, value: object) -> None:
    """Write a value as indented JSON with sorted keys."""
    text = json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False)
    with open_atomic_text(path) as stream:
        stream.write(text + "\n")


def run(
    labels: Sequence[Path],
    out_dir: Path,
    fetcher: Fetcher,
    is_present: PresenceCheck,
) -> dict[SampleClass, ClassCounts]:
    """Fetch the field mix and the sample of every class, and write the outputs.

    Parameters
    ----------
    labels:
        Gold label files of the silver set; their works give the field mix.
    out_dir:
        Directory of the record. The cache sits in ``cache/`` below it.
    fetcher:
        Sends one request; it is only called on a cache miss.
    is_present:
        Tells whether the local index contains a work id.

    Returns
    -------
    counts: dict[SampleClass, ClassCounts]
        The counts of every class.
    """
    cache = ResponseCache(out_dir / "cache", fetcher)
    mix_ids = choose_field_mix_ids(read_gold_ids(labels), TYPE_SAMPLE_SEED)
    shares = get_field_shares(mix_ids, cache)
    write_json(
        out_dir / "field_mix.json",
        {
            "works": len(mix_ids),
            "fields": {
                field_id: {"name": name, "share": round(share, 4)}
                for field_id, (name, share) in shares.items()
            },
        },
    )
    selected_dir = out_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    all_counts: dict[SampleClass, ClassCounts] = {}
    for sample_class in SampleClass:
        present, counts = sample_class_works(sample_class, shares, cache, is_present)
        all_counts[sample_class] = counts
        write_jsonl(
            selected_dir / f"{sample_class}.jsonl",
            [asdict(work) for work in present],
            sort_keys=True,
        )
    write_jsonl(
        out_dir / "requests.jsonl",
        [{"key": cache.get_key(url), "url": url} for url in cache.get_urls()],
        sort_keys=True,
    )
    write_json(
        out_dir / "counts.json",
        {
            "seed": TYPE_SAMPLE_SEED,
            "oversample": TYPE_SAMPLE_OVERSAMPLE,
            "min_present_factor": TYPE_SAMPLE_MIN_PRESENT_FACTOR,
            "extra_rounds": TYPE_SAMPLE_EXTRA_ROUNDS,
            "label_files": [path.as_posix() for path in labels],
            "requests": len(cache.get_urls()),
            "classes": {
                str(sample_class): {
                    **asdict(counts),
                    "filter": build_filter(sample_class, "<field>"),
                }
                for sample_class, counts in all_counts.items()
            },
        },
    )
    print(f"requests sent: {cache.fetched}, cached: {len(cache.get_urls())}")
    return all_counts


def open_presence_check(index_dir: Path) -> PresenceCheck:
    """Open the local index read-only and return a check for work ids.

    The corpus hash is read from the stamp file of the index itself, so the
    check accepts the index as it is.
    """
    index, _corpus_hash = open_index(index_dir)

    def is_present(work_id: OpenAlexId) -> bool:
        return index_store.find_by_work_id(index, work_id) is not None

    return is_present


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of the command line of this tool."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, action="append", required=True)
    parser.add_argument("--out", "--out-dir", type=Path, required=True)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--offline", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line, run the sample and print the counts per class."""
    parser = build_parser()
    args = parser.parse_args(argv)
    index_dir = args.index_dir
    if index_dir is None:
        env_value = os.environ.get(TYPE_SAMPLE_INDEX_DIR_ENV, "").strip()
        if not env_value:
            parser.error(f"give --index-dir or set {TYPE_SAMPLE_INDEX_DIR_ENV}")
        index_dir = Path(env_value)
    fetcher: Fetcher = refuse_fetch
    if not args.offline:
        api_key = os.environ.get(TYPE_SAMPLE_API_KEY_ENV, "").strip() or None
        fetcher = UrllibFetcher(api_key)
    counts = run(args.labels, args.out, fetcher, open_presence_check(index_dir))
    for sample_class, row in counts.items():
        print(
            f"{sample_class}: fetched {row.fetched}, eligible {row.eligible}, "
            f"present {row.present}, factor {row.factor}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
