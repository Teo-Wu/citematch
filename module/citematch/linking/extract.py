"""Field extraction from raw references with a language model.

A raw reference is free text. This component asks a language model
(hosted by ScaDS.AI) to pull out the title, authors, venue and year, so
that retrieval can search by title. Because every request costs money,
each answer is stored in a cache.

The settings type ``ExtractParams`` lives in ``core.config`` because the
pipeline configuration contains it.

Input: a ``BibEntry``. Output: an ``Extraction``.

Cache format
------------
The cache format is fixed so that the shipped dev207 cache, with its 207
answers (temperature 0), is reused without a single new request.

* Request body, built by ``build_request_body``::

      {"model": <params.model>, "temperature": 0.0,
       "disable_fallbacks": true,
       "response_format": {"type": "json_object"},
       "messages": [{"role": "system", "content": PROMPT},
                    {"role": "user", "content": <entry.raw>}]}

* Key, built by ``make_cache_key``: the sha256 hex digest of the UTF-8
  bytes of ``f"{PROMPT_VERSION}\\0{canonical}"``, where ``canonical`` is the
  body serialised with ``json.dumps(body, sort_keys=True,
  separators=(",", ":"), ensure_ascii=False)``. The key contains no
  credential and no entry id.
* File: ``<cache_dir>/<key[:2]>/<key>``, written atomically (temporary
  file, then rename). It holds one JSON line (ordinary ``json.dumps``
  with ``ensure_ascii=False``) with exactly the keys ``text``, ``model``
  and ``system_fingerprint``, the fields of ``ExtractionAnswer``.
* The file is written without a trailing newline (the old writer wrote
  the bytes of the JSON text as they are); readers must tolerate one, so
  a file with a trailing newline is read as well.
* There is no request counter in the cache directory.
* Optional store: with ``params.cache_store == "sqlite"`` the same key
  and the same text (the content of the file, as it is) live in the
  SQLite file ``<cache_dir>/answers.sqlite`` instead (see
  ``storage.answer_store``). The default ``files`` is unchanged.

Answer handling
---------------
* A fresh answer is checked BEFORE it is cached: its model must be
  ``params.model`` and its text must parse (see below). Only an answer
  that passes is cached, so a failure is never written to the cache.
* A fresh answer that is empty or truncated (JSON that is cut off) is
  asked again with the identical request, up to ``MAX_ANSWER_ATTEMPTS``
  requests in total, as such a failure may not repeat. If every answer is
  empty or truncated, the entry raises ``MalformedExtractionError`` and
  nothing is cached, so a later run asks again. A well-formed but invalid
  answer (wrong keys or types, another model) is not asked again, as the
  identical request would give the same answer: it raises at once and is
  not cached. ``extract_batch`` logs the number of retries per chunk.
* A cached answer is never asked again. A malformed answer that an older
  version cached raises ``MalformedExtractionError`` on every run, from
  the cache, so reruns on the same cache stay deterministic.
* Transient and permanent client failures (``TransientItemError``,
  ``PermanentItemError`` from the client) are never cached, so a later
  run asks again. The client itself retries transient failures (see
  ``OpenAIExtractionClient``).
* An answer whose ``model`` differs from ``params.model`` raises
  ``PermanentItemError`` (the service must not substitute another model;
  the request sets ``disable_fallbacks``). It is not asked again and not
  cached. A cached answer of another model is rejected the same way.

Answer parsing is strict. The answer text must be one JSON object whose
key set is exactly ``RESULT_KEYS`` (no missing and no extra key), with
these types:

* ``title`` and ``venue``: a string or ``null``;
* ``authors``: a list whose items are all strings (an empty list is fine,
  and ``null`` is read as an empty list);
* ``year``: an integer or ``null``; a boolean is not an integer here, and
  a float or a string is rejected.

The one exception is the empty object ``{}``: the model found no field,
which is an answer without a result (status ``NO_RESULT``, see below), not
a malformed one. Anything else (not JSON, not an object, other keys, wrong
types) raises ``MalformedExtractionError``.

When extraction has no result
-----------------------------
A well-formed answer still yields ``ExtractStatus.NO_RESULT`` (with no
title, but with the authors, venue and year of the answer, which the
title-less metadata search uses) in these cases, checked in this order:

1. the title is ``null``, not a string, or empty after ``strip()``;
2. the title is a placeholder: the tokens of the title (see
   ``tokenise``) joined by single spaces equal one of
   ``PLACEHOLDER_TITLES``;
3. the title is really the venue (``is_venue_like``): the normalised
   title equals or is contained in the normalised ``venue`` (on token
   boundaries, only if the venue has tokens; a title that merely contains
   the venue is kept); or the title is made
   only of abbreviations, single capital letters and tokens containing a
   digit, with at least one abbreviation ("Phys. Rev. A 54, 1862"); or
   the title has at most ``MAX_JOURNAL_NAME_WORDS`` words and contains
   one of ``JOURNAL_WORDS`` ("New Journal of Physics").

Otherwise the extraction has status OK, with the stripped title. The
decision in ``linking.retrieve`` maps NO_RESULT to NO_MATCH without retrieval.

Title plausibility check
------------------------
An OK title then passes a plausibility check (``find_title_problem``), which
looks at the extracted fields only and fires in two cases:

* ``AUTHOR_LIST``: every token of the title that is not one of
  ``TITLE_FILLER_TOKENS`` is also a token of the extracted authors
  ("A. Tomadin and R. Fazio");
* ``VENUE_NUMBERS``: the title has at least one token with a digit, and all
  its other tokens, of which there is at least one, are tokens of the venue
  ("Nature 409, 63").

Short correct titles such as "Semibricks" pass. A title that is a generic
phrase of the reference ("Commissioned article") is out of reach of such a
cheap rule: it stands in the raw reference and shares no token with the
authors or the venue. A test of whether the title occurs in the raw reference
was tried and left out, because on the development data it fired only on
correct titles, where the model had replaced a formula or fixed a typo.

When the check fires, the model is asked once more with a corrective request
(``build_correction_body``): the first request, followed by the first answer
as an assistant message and a user message from ``TITLE_CORRECTIONS`` that
names the problem. Its key is computed from its body like any other key, so
the first answer stays cached under its own key and both answers are reused
by later runs. The corrective answer goes through the same answer checks,
retries and caching as the first one; in cache-only mode a missing corrective
answer raises ``PermanentItemError``. If its title is plausible and the
answer has status OK, its fields are used (outcome ``CORRECTED``); otherwise
the entry gets status NO_RESULT with the authors, venue and year of the
corrective answer (outcome ``DROPPED``). Either way ``Extraction.title_check``
records the problem, both titles and the corrective key, and
``Extraction.cache_key`` stays the key of the first request.

The API key is read from the environment variable ``API_KEY_ENV`` and
nowhere else; it is sent only in the ``Authorization`` header and is
never part of a configuration, a cache key, a log line or an error text.

Structure
---------
The real client is ``OpenAIExtractionClient``, built on the ``openai`` SDK,
which owns retries, backoff and timeouts. The cache is
``CachingExtractionClient``, a wrapper around any ``ExtractionClient``.
``extract_batch`` sends the requests of one chunk from a bounded thread pool
(``ExtractParams.workers``) but handles the answers in entry order, so the
output order, the fingerprint pin and the error rows do not depend on timing.

A request cap and a cache-only mode are not implemented.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import cast

import httpx2
import openai
from openai.types.chat import ChatCompletionMessageParam
from openai.types.chat.chat_completion import ChatCompletion, Choice
from openai.types.shared_params import ResponseFormatJSONObject

from citematch.core.config import ExtractParams, PipelineConfig
from citematch.core.constants import (
    API_KEY_ENV as API_KEY_ENV,
)
from citematch.core.constants import (
    MAX_ANSWER_ATTEMPTS,
    PLACEHOLDER_TITLES,
    REQUEST_TIMEOUT_SECONDS,
    RESULT_KEYS,
    RETRY_BASE_DELAY_SECONDS,
    RETRY_MAX_DELAY_SECONDS,
    RETRY_MAX_TOTAL_WAIT_SECONDS,
    TITLE_CORRECTIONS,
    TITLE_FILLER_TOKENS,
)
from citematch.core.constants import (
    MAX_RETRIES as MAX_RETRIES,
)
from citematch.core.constants import (
    PROMPT as PROMPT,
)
from citematch.core.constants import (
    PROMPT_VERSION as PROMPT_VERSION,
)
from citematch.core.constants import (
    TEMPERATURE as TEMPERATURE,
)
from citematch.core.contracts import (
    BibEntry,
    CacheKey,
    CacheStore,
    ConfigError,
    EntryId,
    ErrorInfo,
    Extraction,
    ExtractionAnswer,
    ExtractionClient,
    ExtractStatus,
    MalformedExtractionError,
    PermanentItemError,
    ResolvedWork,
    StageHaltError,
    TitleCheck,
    TitleCheckOutcome,
    TitleProblem,
    TransientItemError,
)
from citematch.core.isolation import run_isolated
from citematch.core.text import is_venue_like, tokenise
from citematch.storage.answer_store import AnswerStore

LOGGER = logging.getLogger(__name__)

# Statuses after which the same request is worth sending again.
RETRY_STATUSES = frozenset({408, 409, 429})

# Statuses (besides 5xx and connection failures) that signal an overloaded
# service and so shrink the adaptive concurrency limit.
OVERLOAD_STATUSES = frozenset({408, 429})

# The status of a request the service gave up waiting for.
REQUEST_TIMEOUT_STATUS = 408

# The first status of the server-side failures (5xx).
SERVER_ERROR_MIN_STATUS = 500



def build_request_body(params: ExtractParams, entry: BibEntry) -> dict[str, object]:
    """Build the request body of one entry, in the fixed cache format.

    The layout is given in the module docstring. The body depends on the
    model name and the raw text of the entry only (besides the constants
    ``PROMPT`` and ``TEMPERATURE``).
    """
    return {
        "model": params.model,
        "temperature": TEMPERATURE,
        "disable_fallbacks": True,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": entry.raw},
        ],
    }


def make_http_client(params: ExtractParams) -> ExtractionClient:
    """Build the real client, backed by the ``openai`` SDK.

    The endpoint comes from ``params.endpoint`` (the SDK posts to
    ``<endpoint>/chat/completions``); the API key is read from the
    environment variable ``API_KEY_ENV`` and from nowhere else.

    Raises
    ------
    ConfigError:
        If ``params.endpoint`` is ``None`` or not an https address, or the
        variable is not set.
    """
    if params.endpoint is None:
        raise ConfigError("no model endpoint is configured for extraction")
    api_key = os.environ.get(API_KEY_ENV)
    if not params.endpoint.startswith("https://"):
        # The key travels in a header, so a plain-text endpoint is refused.
        raise ConfigError("the model endpoint must start with https://")
    if not api_key:
        raise ConfigError(f"the environment variable {API_KEY_ENV} is not set")
    return OpenAIExtractionClient(
        params.endpoint,
        api_key,
        MAX_RETRIES,
        REQUEST_TIMEOUT_SECONDS,
        # Redirects are not followed, so the key can never reach another
        # address; a redirect surfaces as a permanent failure.
        openai.DefaultHttpxClient(follow_redirects=False),
        max_concurrency=params.workers,
    )


def make_cache_key(params: ExtractParams, entry: BibEntry) -> CacheKey:
    """Compute the cache key of one entry, in the fixed cache format.

    The key is the sha256 hex digest of ``f"{PROMPT_VERSION}\\0{canonical}"``,
    where ``canonical`` is ``build_request_body(params, entry)`` serialised
    with sorted keys, separators ``(",", ":")`` and ``ensure_ascii=False``
    (see the module docstring). So the key depends on ``PROMPT_VERSION``,
    ``PROMPT``, ``TEMPERATURE``, ``params.model`` and ``entry.raw``. The
    entry id is not part of the key, so entries with identical raw text
    share one cached answer and are extracted only once. Neither
    ``params.prompt_version``, ``params.endpoint`` nor ``params.cache_dir``
    enters the key.
    """
    return _make_key_of_body(build_request_body(params, entry))


def _make_key_of_body(body: Mapping[str, object]) -> CacheKey:
    """Compute the cache key of a request body (see ``make_cache_key``)."""
    canonical = json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    digest = hashlib.sha256(f"{PROMPT_VERSION}\0{canonical}".encode()).hexdigest()
    return CacheKey(digest)


def extract_fields(
    params: ExtractParams,
    entry: BibEntry,
    client: ExtractionClient | None = None,
) -> Extraction:
    """Return the extracted fields of one entry.

    The answer comes from the cache if present; otherwise the model is
    asked and the answer is cached. The model is asked through ``client``;
    if that is ``None``, through ``make_http_client(params)``. In
    cache-only mode, which means no ``client`` is given and no model
    endpoint is configured, a cache miss raises ``PermanentItemError``
    instead of asking the model.

    Parameters
    ----------
    params:
        Extraction settings.
    entry:
        The entry whose raw text is analysed.
    client:
        Optional replacement of the HTTP client (tests, offline runs).

    Raises
    ------
    ConfigError:
        If ``params.prompt_version`` differs from ``PROMPT_VERSION``.
    TransientItemError:
        If the model service fails in a way that a retry may fix.
    MalformedExtractionError:
        If the model's answer lacks the expected fields.
    PermanentItemError:
        For any other failure that a retry will not fix, and for a cache
        miss in cache-only mode. The pipeline catches these errors and
        writes an error row for the entry, which becomes a extraction with
        status ERROR and kind PERMANENT.
    """
    _check_prompt_version(params)
    if _is_blank(entry):
        return Extraction(entry.entry_id, ExtractStatus.NO_RESULT)
    cache = _make_cache(params, client)
    body = build_request_body(params, entry)
    answer, fresh = _fetch_valid(params, entry, cache, body)
    return _finish(params, entry, cache, body, answer, fresh, None)


def _is_blank(entry: BibEntry) -> bool:
    """Tell whether an entry has no raw text to extract from.

    Such an entry never reaches the model or the cache; it gets the status
    NO_RESULT, so the later stages find no match.
    """
    return not entry.raw.strip()


def extract_batch(
    config: PipelineConfig,
    entries: Sequence[BibEntry],
    resolved: Sequence[ResolvedWork],
    client: ExtractionClient | None = None,
) -> Sequence[Extraction]:
    """Extract fields for the entries of one chunk that are not resolved.

    An entry whose raw text is empty or only whitespace gets status
    NO_RESULT without a request or a cache lookup.

    An ``ItemError`` for one entry is isolated through ``core.isolation``
    and becomes a extraction with status ERROR.

    All requests of the chunk are submitted up front to a thread pool of
    ``config.extract.workers`` threads; the answers are then consumed in
    the order of the entries, so rows, fingerprint pin and error rows do
    not depend on timing. Entries with identical raw text share one
    request, and so does its failure: if it fails, all of these entries
    get the same error row (a later run asks again, as failures are never
    cached).

    When the stage halts, the requests that have not started are
    cancelled and the running ones are awaited. Every fresh answer that
    completed but was not cached yet is then cached, provided its
    fingerprint equals the pinned one (or, if nothing is pinned yet, the
    fingerprint of the first completed answer in entry order), so no paid
    answer is lost. The answer that caused a fingerprint halt is never
    cached.

    Parameters
    ----------
    config:
        Supplies the extraction settings and the error ratio.
    entries:
        The entries of one chunk.
    resolved:
        Entries that were already resolved and are skipped.
    client:
        Optional replacement of the HTTP client, passed on to
        ``extract_fields``; ``None`` means the real client from
        ``config.extract``.

    Returns
    -------
    Sequence[Extraction]:
        One extraction per unresolved entry.

    Raises
    ------
    StageHaltError:
        If too large a share of this stage's own failures exceeds the
        ratio, or if the service rejects the API key, or if the system
        fingerprint changes within the batch. The error carries the rows
        processed so far in ``rows``; the stage script writes them to
        ``<output>.halted.jsonl`` and writes no regular output. Errors of
        other stages are not counted.
    """
    params = config.extract
    _check_prompt_version(params)
    resolved_ids = {item.entry_id for item in resolved}
    todo = [entry for entry in entries if entry.entry_id not in resolved_ids]
    cache = _make_cache(params, client)
    guard = _FingerprintGuard()
    retries = _RetryCounter()
    chunk = _ChunkConsumer(params, cache, guard)

    with ThreadPoolExecutor(max_workers=params.workers) as pool:
        chunk.requests = _submit_requests(pool, todo, params, cache, retries)
        try:
            return run_isolated(
                todo,
                lambda entry: entry.entry_id,
                chunk.process,
                chunk.make_error_row,
                config.max_error_ratio,
            )
        except StageHaltError as halt:
            if not halt.rows:
                halt.rows = tuple(chunk.seen)
            pool.shutdown(wait=True, cancel_futures=True)
            _store_completed(todo, params, cache, chunk.requests, chunk.consumed, guard)
            raise
        finally:
            # After a halt the requests that have not started are pointless.
            for request in chunk.requests.values():
                request.cancel()
            pool.shutdown(wait=True)
            LOGGER.info("extraction retries in this chunk: %d", retries.count)


def _submit_requests(
    pool: ThreadPoolExecutor,
    todo: Sequence[BibEntry],
    params: ExtractParams,
    cache: CachingExtractionClient,
    retries: _RetryCounter,
) -> dict[CacheKey, Future[tuple[ExtractionAnswer, bool]]]:
    """Submit one request per distinct request body of the chunk.

    Only the requests run in parallel. Everything that depends on the order
    of the entries (fingerprint pin, cache writes, error rows) happens in
    the calling thread, in the order of ``todo``. Blank entries get no
    request, and entries with equal request bodies share one.
    """
    requests: dict[CacheKey, Future[tuple[ExtractionAnswer, bool]]] = {}
    for entry in todo:
        if _is_blank(entry):
            continue
        body = build_request_body(params, entry)
        key = _make_key_of_body(body)
        if key not in requests:
            requests[key] = pool.submit(
                _fetch_valid, params, entry, cache, body, retries
            )
    return requests


class _ChunkConsumer:
    """Hands the answers of a chunk to its entries, in the order of entries.

    It keeps the rows produced so far in ``seen``, because ``run_isolated``
    does not hand them out when a halt interrupts the chunk (so no work is
    lost). ``consumed`` holds the keys whose answer was already handed to
    an entry: entries with equal raw text share one request, and for the
    later ones the answer counts as cached, as it did when the first one
    had written the cache file. ``requests`` is set once the requests are
    submitted.
    """

    def __init__(
        self,
        params: ExtractParams,
        cache: CachingExtractionClient,
        guard: _FingerprintGuard,
    ) -> None:
        """Remember the settings, the cache and the fingerprint guard."""
        self._params = params
        self._cache = cache
        self._guard = guard
        self.requests: dict[CacheKey, Future[tuple[ExtractionAnswer, bool]]] = {}
        self.seen: list[Extraction] = []
        self.consumed: set[CacheKey] = set()

    def process(self, entry: BibEntry) -> Extraction:
        """Finish one entry with the answer of its request."""
        if _is_blank(entry):
            blank = Extraction(entry.entry_id, ExtractStatus.NO_RESULT)
            self.seen.append(blank)
            return blank
        body = build_request_body(self._params, entry)
        key = _make_key_of_body(body)
        answer, fresh = self.requests[key].result()
        first_use = key not in self.consumed
        self.consumed.add(key)
        extraction = _finish(
            self._params,
            entry,
            self._cache,
            body,
            answer,
            fresh and first_use,
            self._guard,
        )
        self.seen.append(extraction)
        return extraction

    def make_error_row(self, entry_id: EntryId, info: ErrorInfo) -> Extraction:
        """Make the error row of an entry whose request failed."""
        row = Extraction(entry_id, ExtractStatus.ERROR, error=info)
        self.seen.append(row)
        return row


def _store_completed(
    todo: Sequence[BibEntry],
    params: ExtractParams,
    cache: CachingExtractionClient,
    requests: Mapping[CacheKey, Future[tuple[ExtractionAnswer, bool]]],
    consumed: set[CacheKey],
    guard: _FingerprintGuard,
) -> None:
    """Cache the paid answers that a halt left unhandled.

    Only fresh answers of finished requests that no entry has consumed are
    stored, in the order of ``todo``, and only if their fingerprint equals
    the pinned one. Without a pin, the first such answer pins it.
    """
    pinned = guard.pinned
    for entry in todo:
        if _is_blank(entry):
            continue
        body = build_request_body(params, entry)
        key = _make_key_of_body(body)
        request = requests[key]
        if key in consumed or request.cancelled() or not request.done():
            continue
        if request.exception() is not None:
            continue
        answer, fresh = request.result()
        if not fresh:
            continue
        if pinned is None:
            pinned = answer.system_fingerprint
        if answer.system_fingerprint == pinned:
            cache.store(body, answer)
        consumed.add(key)


class OpenAIExtractionClient:
    """The real client: sends a request body through the ``openai`` SDK.

    A request that fails in a transient way (status 408, 409, 429, 5xx,
    network trouble) is repeated up to ``max_retries`` times, with
    exponential backoff and jitter; a ``Retry-After`` header (in seconds)
    sets the wait instead, capped at ``RETRY_MAX_DELAY_SECONDS``. A retry
    is skipped if the waits would exceed ``RETRY_MAX_TOTAL_WAIT_SECONDS``.
    The SDK's own retrying is switched off. One log line is written per
    retry, with the status and the wait only. What still fails after that
    is mapped to the errors of the ``ExtractionClient`` contract, and the
    error texts name only the kind of failure and the status, never the key
    or the service's reply:

    * status 401 or 403: ``StageHaltError``, as every further request
      would fail the same way;
    * status 408, 429, 5xx, connection trouble and timeouts:
      ``TransientItemError``, so a later run asks again;
    * any other status (409 too, after the SDK has retried it), and a
      reply that is not a chat completion or lacks the model:
      ``PermanentItemError``;
    * a reply without text: ``MalformedExtractionError``, which
      ``extract_fields`` and ``extract_batch`` ask again (see
      ``MAX_ANSWER_ATTEMPTS``).

    The client is safe to use from several threads. With ``max_concurrency``
    set, the requests in flight are limited by an adaptive limit (see
    ``_AdaptiveLimit``) that is private to this instance. There is no
    request cap yet.
    """

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        max_retries: int,
        timeout: float,
        http_client: httpx2.Client | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        """Create the SDK client.

        Parameters
        ----------
        endpoint:
            Base address of the service; the SDK appends
            ``/chat/completions``.
        api_key:
            The key; it lives only in the SDK client.
        max_retries:
            How often a transient failure is repeated.
        timeout:
            Seconds to wait for the service per attempt.
        http_client:
            Optional replacement of the SDK's HTTP client (tests).
        max_concurrency:
            Ceiling of the adaptive limit on requests in flight; ``None``
            means no limit.
        """
        self._max_retries = max_retries
        self._limit = (
            None if max_concurrency is None else _AdaptiveLimit(max_concurrency)
        )
        self._client = openai.OpenAI(
            base_url=endpoint,
            api_key=api_key,
            max_retries=0,
            timeout=timeout,
            http_client=http_client,
        )

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        """Send ``body``, retrying transient failures, and read the reply."""
        jitter = random.Random()
        waited = 0.0
        attempt = 0
        limit = self._limit
        epoch = 0 if limit is None else limit.acquire()
        held = True
        try:
            while True:
                try:
                    answer = self._complete_once(body)
                    if limit is not None:
                        limit.succeed()
                    return answer
                except (openai.APIStatusError, openai.APIConnectionError) as error:
                    if limit is not None:
                        self._note_overload(error, limit, epoch)
                    delay = self._plan_retry(error, attempt, waited, jitter)
                    if limit is not None:
                        # The slot is free while this thread waits.
                        held = False
                        limit.release()
                    time.sleep(delay)
                    if limit is not None:
                        epoch = limit.acquire()
                        held = True
                    waited += delay
                    attempt += 1
                except (
                    openai.APIError,
                    AttributeError,
                    TypeError,
                    ValueError,
                ) as error:
                    raise _map_error(error) from None
        finally:
            if limit is not None and held:
                limit.release()

    @staticmethod
    def _note_overload(
        error: openai.APIStatusError | openai.APIConnectionError,
        limit: _AdaptiveLimit,
        epoch: int,
    ) -> None:
        """Tell the adaptive limit if the failure says the service is loaded."""
        status = getattr(error, "status_code", None)
        if (
            status is None
            or status in OVERLOAD_STATUSES
            or status >= SERVER_ERROR_MIN_STATUS
        ):
            limit.overloaded(epoch)

    def _plan_retry(
        self,
        error: openai.APIStatusError | openai.APIConnectionError,
        attempt: int,
        waited: float,
        jitter: random.Random,
    ) -> float:
        """Return the seconds to wait before the next attempt.

        Raises
        ------
        Exception:
            The mapped error, if the failure is not transient, if the retries
            are used up, or if the wait would exceed the total wait budget.
        """
        status = getattr(error, "status_code", None)
        transient = (
            status is None
            or status in RETRY_STATUSES
            or status >= SERVER_ERROR_MIN_STATUS
        )
        if not transient or attempt >= self._max_retries:
            raise _map_error(error) from None
        response = getattr(error, "response", None)
        header = None
        if response is not None:
            header = response.headers.get("retry-after")
        delay = _retry_delay(header, attempt, jitter)
        if waited + delay > RETRY_MAX_TOTAL_WAIT_SECONDS:
            raise _map_error(error) from None
        LOGGER.warning(
            "model service %s, retry %d of %d in %.1f s",
            status if status is not None else type(error).__name__,
            attempt + 1,
            self._max_retries,
            delay,
        )
        return delay

    def _complete_once(self, body: Mapping[str, object]) -> ExtractionAnswer:
        """Send ``body`` once and read text, model and fingerprint."""
        known = ("model", "messages", "temperature", "response_format")
        extra = {key: value for key, value in body.items() if key not in known}
        reply = self._client.chat.completions.create(
            model=str(body["model"]),
            messages=cast(Iterable[ChatCompletionMessageParam], body["messages"]),
            temperature=cast(float, body["temperature"]),
            response_format=cast(ResponseFormatJSONObject, body["response_format"]),
            extra_body=extra,
        )
        if not isinstance(reply, ChatCompletion):
            # E.g. an HTML page: the SDK hands back the text unparsed.
            raise TypeError("the reply is not a chat completion")
        return _read_reply(reply.choices, reply.model, reply.system_fingerprint)


class _AdaptiveLimit:
    """A limit on requests in flight that adapts to the service (AIMD).

    The limit starts at the ceiling and never falls below one. Every
    success adds ``1 / limit``, so about one slot per round trip of all
    slots; an overload answer halves it. Overload answers of requests that
    started before the last halving are ignored, so a burst of parallel
    429s halves the limit once. The limit belongs to one client; clients
    in other processes balance on their own.
    """

    def __init__(self, ceiling: int) -> None:
        self._ceiling = float(max(1, ceiling))
        self._limit = self._ceiling
        self._in_flight = 0
        self._epoch = 0
        self._cond = threading.Condition()

    @property
    def limit(self) -> float:
        """Return the current limit."""
        with self._cond:
            return self._limit

    def acquire(self) -> int:
        """Wait for a free slot, take it and return the current epoch."""
        with self._cond:
            while self._in_flight >= int(self._limit):
                self._cond.wait()
            self._in_flight += 1
            return self._epoch

    def release(self) -> None:
        """Give a slot back."""
        with self._cond:
            self._in_flight -= 1
            self._cond.notify_all()

    def succeed(self) -> None:
        """Raise the limit a little after a success."""
        with self._cond:
            self._limit = min(self._ceiling, self._limit + 1.0 / self._limit)
            self._cond.notify_all()

    def overloaded(self, epoch: int) -> None:
        """Halve the limit unless it was halved since ``epoch``."""
        with self._cond:
            if epoch == self._epoch:
                self._limit = max(1.0, self._limit / 2.0)
                self._epoch += 1


def _map_error(error: Exception) -> Exception:
    """Map an SDK or reply error to the failure of the client contract.

    The text names only the kind of failure and the status, never the key.
    """
    if isinstance(error, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return StageHaltError(
            f"the model service rejected the API key ({error.status_code})"
        )
    if isinstance(error, (openai.RateLimitError, openai.InternalServerError)):
        return TransientItemError(
            f"the model service answered status {error.status_code}"
        )
    if isinstance(error, openai.APIConnectionError):
        # Includes ``APITimeoutError``.
        return TransientItemError(
            f"the model service failed ({type(error).__name__})"
        )
    if isinstance(error, openai.APIStatusError):
        failure = (
            TransientItemError
            if error.status_code == REQUEST_TIMEOUT_STATUS
            else PermanentItemError
        )
        return failure(f"the model service answered status {error.status_code}")
    if isinstance(error, openai.APIError):
        return PermanentItemError(
            f"the model service sent an unusable reply ({type(error).__name__})"
        )
    # A reply that parsed but lacks the expected structure.
    return PermanentItemError("the model service sent a malformed reply")


def _retry_delay(retry_after: str | None, attempt: int, jitter: random.Random) -> float:
    """Return the seconds to wait before retry number ``attempt + 1``.

    A ``Retry-After`` value in seconds is honoured, capped at
    ``RETRY_MAX_DELAY_SECONDS``; any other value is ignored. Without it the
    wait is the exponential backoff, scaled by a random factor between one
    half and one.
    """
    if retry_after is not None:
        try:
            seconds = float(retry_after)
        except ValueError:
            seconds = -1.0
        if seconds >= 0:
            return min(seconds, RETRY_MAX_DELAY_SECONDS)
    backoff = min(RETRY_BASE_DELAY_SECONDS * 2**attempt, RETRY_MAX_DELAY_SECONDS)
    return float(backoff * jitter.uniform(0.5, 1.0))


def _read_reply(
    choices: Sequence[Choice], model: str, fingerprint: str | None
) -> ExtractionAnswer:
    """Take text, model and fingerprint of a reply; raise if text or model miss.

    A reply without text (no choice, or no content) raises
    ``MalformedExtractionError``, so the request is asked again; a reply
    without a model name raises ``PermanentItemError``.
    """
    text = choices[0].message.content if choices else None
    if not isinstance(model, str) or not model:
        raise PermanentItemError("the model service sent a malformed reply")
    if not isinstance(text, str):
        raise MalformedExtractionError("the model service sent an empty reply")
    return ExtractionAnswer(text, model, fingerprint or "")


class _LazyClient:
    """Builds the real client at the first request.

    A batch that is served from the cache then needs neither the API key
    nor the network. Creation is guarded by a lock, as requests may come
    from several threads.
    """

    def __init__(self, params: ExtractParams) -> None:
        self._params = params
        self._client: ExtractionClient | None = None
        self._lock = threading.Lock()

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        """Send ``body`` through the real client, creating it if needed."""
        with self._lock:
            if self._client is None:
                self._client = make_http_client(self._params)
            client = self._client
        return client.complete(body)


class CachingExtractionClient:
    """Puts the answer cache of the module docstring around another client.

    The cache key is computed from the request body alone, so any
    ``ExtractionClient`` can be wrapped. ``complete`` reads the cache and
    asks ``inner`` on a miss, caching the raw answer before anyone parses
    it. A failure of ``inner`` is never cached. Without an ``inner``
    client (cache-only mode) a miss raises ``PermanentItemError``.

    ``fetch`` and ``store`` are the two halves of ``complete``, for a
    caller that wants to check the answer before it is cached.
    """

    def __init__(
        self,
        cache_dir: Path,
        inner: ExtractionClient | None,
        cache_store: CacheStore = CacheStore.FILES,
    ) -> None:
        self._cache_dir = cache_dir
        self._inner = inner
        self._store = (
            AnswerStore(cache_dir) if cache_store is CacheStore.SQLITE else None
        )

    def complete(self, body: Mapping[str, object]) -> ExtractionAnswer:
        """Return the cached answer for ``body``, or ask and cache it."""
        answer, fresh = self.fetch(body)
        if fresh:
            self.store(body, answer)
        return answer

    def fetch(self, body: Mapping[str, object]) -> tuple[ExtractionAnswer, bool]:
        """Return the answer for ``body`` and whether it is fresh, uncached.

        A fresh answer is not written; call ``store`` for that.

        Raises
        ------
        PermanentItemError:
            If the cache file is corrupt, or on a miss without a client.
        """
        cached = self._read(body)
        if cached is not None:
            return cached, False
        if self._inner is None:
            raise PermanentItemError(
                "the answer is not cached and no model endpoint is configured"
            )
        return self._inner.complete(body), True

    def store(self, body: Mapping[str, object], answer: ExtractionAnswer) -> None:
        """Write the raw answer for ``body`` to the cache."""
        if self._store is None:
            _write_cache(self._get_path(body), answer)
        else:
            self._store.put(_make_key_of_body(body), _encode_answer(answer))

    def _read(self, body: Mapping[str, object]) -> ExtractionAnswer | None:
        """Read the cached answer of ``body`` from the configured store."""
        if self._store is None:
            return _read_cache(self._get_path(body))
        key = _make_key_of_body(body)
        text = self._store.get(key)
        if text is None:
            return None
        return _parse_cache(text, f"answer {key[:12]}")

    def _get_path(self, body: Mapping[str, object]) -> Path:
        """Return the cache file of ``body``: ``<dir>/<key[:2]>/<key>``."""
        key = _make_key_of_body(body)
        return self._cache_dir / key[:2] / key


def _make_cache(
    params: ExtractParams, client: ExtractionClient | None
) -> CachingExtractionClient:
    """Wrap ``client``, or the lazily built real client, in the cache.

    Without a ``client`` and without an endpoint the cache stands alone.
    """
    if client is None and params.endpoint is not None:
        client = _LazyClient(params)
    return CachingExtractionClient(params.cache_dir, client, params.cache_store)


class _FingerprintGuard:
    """Pins the system fingerprint of the first answer seen in a batch.

    A fresh answer with another fingerprint halts the stage, because the
    answers of the batch are then no longer comparable. Cached answers
    pin the fingerprint but are never refused, as they are already stored.

    The pin lives for one call of ``extract_batch``, that is one chunk. It
    is not shared between chunks or runs, so a service that changes its
    fingerprint between two chunks is not noticed.
    """

    def __init__(self) -> None:
        self._pinned: str | None = None

    @property
    def pinned(self) -> str | None:
        """The pinned fingerprint, or ``None`` if no answer was seen yet."""
        return self._pinned

    def check(self, answer: ExtractionAnswer, fresh: bool) -> None:
        """Pin or compare the fingerprint of ``answer``.

        Raises
        ------
        StageHaltError:
            If ``answer`` is fresh and its fingerprint differs from the
            pinned one.
        """
        if self._pinned is None:
            self._pinned = answer.system_fingerprint
        elif fresh and answer.system_fingerprint != self._pinned:
            raise StageHaltError(
                f"system_fingerprint changed from {self._pinned!r} "
                f"to {answer.system_fingerprint!r} within one batch"
            )


def _fetch_valid(
    params: ExtractParams,
    entry: BibEntry,
    cache: CachingExtractionClient,
    body: Mapping[str, object],
    retries: _RetryCounter | None = None,
) -> tuple[ExtractionAnswer, bool]:
    """Fetch the answer for ``body``, asking again while a fresh one is cut off.

    The check of a fresh answer is the model check followed by the strict
    parse. Only an empty or truncated answer is asked again. A cached
    answer is returned unchecked; ``_finish`` checks it. Each retry is
    counted in ``retries`` if given.

    Raises
    ------
    MalformedExtractionError:
        If all ``MAX_ANSWER_ATTEMPTS`` fresh answers are empty or truncated,
        or if a fresh answer is well-formed but invalid.
    PermanentItemError:
        If the answer comes from another model, or the client or the cache
        fails permanently.
    TransientItemError:
        If the client fails in a way that a later run may not.
    """
    key = _make_key_of_body(body)

    def check(answer: ExtractionAnswer) -> None:
        _check_model(params, answer)
        if _is_cut_off(answer.text):
            raise _CutOffAnswerError("the answer is empty or cut off")
        _citation_from_text(entry.entry_id, key, answer.text)

    return _ask_until_valid(
        lambda: cache.fetch(body),
        check,
        MAX_ANSWER_ATTEMPTS,
        retries.add if retries is not None else None,
    )


class _CutOffAnswerError(MalformedExtractionError):
    """A fresh answer is empty or ends early, so asking again may help."""


class _RetryCounter:
    """Count the retries of one chunk; safe to use from several threads."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.count = 0

    def add(self) -> None:
        """Count one retry."""
        with self._lock:
            self.count += 1


def _is_cut_off(text: str) -> bool:
    """Tell whether ``text`` is empty or JSON that ends before it is complete."""
    try:
        json.loads(text)
    except json.JSONDecodeError as error:
        return error.pos >= len(text.rstrip()) or error.msg.startswith(
            "Unterminated string"
        )
    return False


def _ask_until_valid(
    ask: Callable[[], tuple[ExtractionAnswer, bool]],
    check: Callable[[ExtractionAnswer], None],
    attempts: int,
    on_retry: Callable[[], None] | None = None,
) -> tuple[ExtractionAnswer, bool]:
    """Ask for an answer until a fresh one passes ``check``, ``attempts`` at most.

    This is the retry policy for answers that are empty or cut off.
    ``ask`` returns an answer and whether it is fresh; ``check`` raises
    ``_CutOffAnswerError`` for an answer that is worth asking again, and
    any other error, including a plain ``MalformedExtractionError``, for
    one that is not, as the identical request would fail the same way. A
    cached answer (not fresh) is returned without a check and without a
    further request, so a rerun on the same cache stays deterministic. A
    ``MalformedExtractionError`` raised by ``ask`` itself, such as an empty
    reply, is retried. One log line is written per retry, with the kind of
    failure only.

    Parameters
    ----------
    ask:
        Fetches one answer, from the cache or the model.
    check:
        Validates a fresh answer.
    attempts:
        The most answers that are asked for, at least one.
    on_retry:
        Called once per retry, if given.

    Returns
    -------
    tuple[ExtractionAnswer, bool]:
        The first answer that is cached or passes ``check``, and whether it
        is fresh.

    Raises
    ------
    MalformedExtractionError:
        The error of the last attempt, if every attempt was empty or cut off.
    """
    attempt = 1
    while True:
        try:
            answer, fresh = ask()
        except MalformedExtractionError as error:
            failure: MalformedExtractionError = error
        else:
            try:
                if fresh:
                    check(answer)
                return answer, fresh
            except _CutOffAnswerError as error:
                failure = error
        if attempt >= attempts:
            raise failure
        LOGGER.warning(
            "unusable model answer (%s), attempt %d of %d",
            failure,
            attempt + 1,
            attempts,
        )
        if on_retry is not None:
            on_retry()
        attempt += 1


def _check_prompt_version(params: ExtractParams) -> None:
    """Raise ``ConfigError`` unless the configured prompt version is ours."""
    if params.prompt_version != PROMPT_VERSION:
        raise ConfigError(
            f"prompt_version {params.prompt_version} is configured, but the "
            f"code has prompt version {PROMPT_VERSION}"
        )


def _finish(
    params: ExtractParams,
    entry: BibEntry,
    cache: CachingExtractionClient,
    body: Mapping[str, object],
    answer: ExtractionAnswer,
    fresh: bool,
    guard: _FingerprintGuard | None,
) -> Extraction:
    """Check, cache and parse the answer of one entry, then check its title.

    An implausible title leads to the corrective request (see
    ``_correct_title``).
    """
    if guard is not None:
        guard.check(answer, fresh)
    if fresh:
        # A fresh answer has already passed the model check and the parse in
        # ``_fetch_valid``, so only a usable answer reaches the cache.
        cache.store(body, answer)
    _check_model(params, answer)
    extraction = _citation_from_text(
        entry.entry_id, _make_key_of_body(body), answer.text
    )
    if extraction.title is None:
        return extraction
    problem = find_title_problem(extraction.title, extraction.authors, extraction.venue)
    if problem is None:
        return extraction
    return _correct_title(
        params, entry, cache, body, answer, extraction, problem, guard
    )


def _correct_title(
    params: ExtractParams,
    entry: BibEntry,
    cache: CachingExtractionClient,
    body: Mapping[str, object],
    answer: ExtractionAnswer,
    first: Extraction,
    problem: TitleProblem,
    guard: _FingerprintGuard | None,
) -> Extraction:
    """Ask the corrective request for an implausible title and use its answer.

    The corrective answer is fetched, checked and cached like a first answer.
    The result carries the fields of the corrective answer, a ``TitleCheck``
    record and the cache key of the first request. Its status is OK if the
    corrective answer has a plausible title, and NO_RESULT otherwise.

    Raises
    ------
    MalformedExtractionError:
        If every fresh corrective answer is malformed.
    PermanentItemError:
        If the corrective answer is missing in cache-only mode, comes from
        another model, or the client or the cache fails permanently.
    TransientItemError:
        If the client fails in a way that a later run may not.
    StageHaltError:
        If a fresh corrective answer changes the pinned fingerprint.
    """
    first_title = str(first.title)
    retry_body = build_correction_body(body, answer.text, first_title, problem)
    retry_key = _make_key_of_body(retry_body)
    retried, fresh = _fetch_valid(params, entry, cache, retry_body)
    if guard is not None:
        guard.check(retried, fresh)
    if fresh:
        cache.store(retry_body, retried)
    _check_model(params, retried)
    second = _citation_from_text(entry.entry_id, retry_key, retried.text)
    is_plausible = second.title is not None and (
        find_title_problem(second.title, second.authors, second.venue) is None
    )
    outcome = TitleCheckOutcome.CORRECTED if is_plausible else TitleCheckOutcome.DROPPED
    check = TitleCheck(problem, first_title, second.title, retry_key, outcome)
    LOGGER.info(
        "entry %s: implausible title (%s), corrective request %s",
        entry.entry_id,
        problem.value,
        outcome.value,
    )
    if is_plausible:
        return replace(second, cache_key=first.cache_key, title_check=check)
    return replace(
        second,
        status=ExtractStatus.NO_RESULT,
        title=None,
        cache_key=first.cache_key,
        title_check=check,
    )


def find_title_problem(
    title: str, authors: Sequence[str] | None, venue: str | None
) -> TitleProblem | None:
    """Return why an extracted title is implausible, or ``None`` if it is not.

    The rules are given in the module docstring: the title is the author
    list (``AUTHOR_LIST``), or it is made of venue words and numbers
    (``VENUE_NUMBERS``). Tokens are compared after ``tokenise``.

    Parameters
    ----------
    title:
        The extracted title, which is not empty.
    authors:
        The extracted author names, or ``None``.
    venue:
        The extracted venue, or ``None``.

    Returns
    -------
    TitleProblem | None:
        The first rule that fires, or ``None``.
    """
    tokens = tokenise(title)
    author_tokens = {token for name in authors or () for token in tokenise(name)}
    content = [token for token in tokens if token not in TITLE_FILLER_TOKENS]
    if content and all(token in author_tokens for token in content):
        return TitleProblem.AUTHOR_LIST
    venue_tokens = set(tokenise(venue or ""))
    words = [token for token in tokens if not any(c.isdigit() for c in token)]
    if (
        words
        and len(words) < len(tokens)
        and all(token in venue_tokens for token in words)
    ):
        return TitleProblem.VENUE_NUMBERS
    return None


def build_correction_body(
    body: Mapping[str, object],
    answer_text: str,
    title: str,
    problem: TitleProblem,
) -> dict[str, object]:
    """Build the corrective request that follows an implausible title.

    The corrective request is the first request ``body`` with two more
    messages: the first answer ``answer_text`` as the assistant's reply, and
    the follow-up of ``TITLE_CORRECTIONS`` for ``problem`` with ``title``
    filled in. All other keys of the body stay as they are, so the request
    is deterministic and has its own cache key.
    """
    messages = cast(list[object], body["messages"])
    follow_up = TITLE_CORRECTIONS[problem.value].format(title=title)
    return {
        **body,
        "messages": [
            *messages,
            {"role": "assistant", "content": answer_text},
            {"role": "user", "content": follow_up},
        ],
    }


def _check_model(params: ExtractParams, answer: ExtractionAnswer) -> None:
    """Refuse an answer of another model than the configured one."""
    if answer.model != params.model:
        raise PermanentItemError(
            f"the answer came from model {answer.model!r}, "
            f"but {params.model!r} was requested"
        )


def _read_cache(path: Path) -> ExtractionAnswer | None:
    """Read a cache file; return ``None`` if there is none.

    A trailing newline is tolerated. A file that cannot be read or has
    the wrong content raises ``PermanentItemError``. The cache does not
    heal itself: such a file stays in place and fails on every run until
    someone removes it.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        raise PermanentItemError(f"cache file {path.name} is corrupt") from None
    return _parse_cache(text, f"cache file {path.name}")


def _parse_cache(text: str, name: str) -> ExtractionAnswer:
    """Parse the stored text of one answer; ``name`` is used in the error."""
    try:
        data = json.loads(text)
        if set(data) != {"text", "model", "system_fingerprint"}:
            raise ValueError("unexpected keys")
        if not all(isinstance(value, str) for value in data.values()):
            raise ValueError("a value is not a string")
        return ExtractionAnswer(
            data["text"], data["model"], data["system_fingerprint"]
        )
    except (ValueError, TypeError):
        raise PermanentItemError(f"{name} is corrupt") from None


def _encode_answer(answer: ExtractionAnswer) -> str:
    """Return the text that the file store writes for ``answer``."""
    return json.dumps(
        {
            "text": answer.text,
            "model": answer.model,
            "system_fingerprint": answer.system_fingerprint,
        },
        ensure_ascii=False,
    )


def _write_cache(path: Path, answer: ExtractionAnswer) -> None:
    """Write the cache file atomically: temporary file, then rename."""
    line = _encode_answer(answer)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("wb") as handle:
        handle.write(line.encode("utf-8"))
        handle.flush()
        # Flushed to disk before the rename, so that a crash cannot leave
        # a cache file with a name but without its content.
        os.fsync(handle.fileno())
    temporary.replace(path)


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def scrub_lone_surrogates(text: str | None) -> str | None:
    """Replace each lone UTF-16 surrogate with U+FFFD; other text is unchanged.

    ``json.loads`` turns an unpaired ``\\ud83d`` escape into a lone surrogate,
    which cannot be written as UTF-8. Valid pairs are already one character.
    """
    if text is None:
        return None
    return _LONE_SURROGATE.sub("\ufffd", text)


def _citation_from_text(
    entry_id: EntryId, key: CacheKey, text: str
) -> Extraction:
    """Parse the answer strictly and apply the NO_RESULT rules.

    Raises
    ------
    MalformedExtractionError:
        If the text is not an object with exactly the expected fields.
    """
    try:
        data = json.loads(text)
    except ValueError:
        raise MalformedExtractionError("the answer is not JSON") from None
    if data == {}:
        # The model found no field at all, for example in a reference that is
        # only a list of authors. Nothing is guessed from it.
        return Extraction(entry_id, ExtractStatus.NO_RESULT, cache_key=key)
    if not isinstance(data, dict) or set(data) != RESULT_KEYS:
        raise MalformedExtractionError("the answer is not an object with the keys")
    title, authors, venue, year = (
        data["title"],
        data["authors"],
        data["venue"],
        data["year"],
    )
    if authors is None:
        authors = []
    if (
        not isinstance(title, str | None)
        or not isinstance(venue, str | None)
        or not isinstance(authors, list)
        or not all(isinstance(author, str) for author in authors)
        or isinstance(year, bool)
        or not isinstance(year, int | None)
    ):
        raise MalformedExtractionError("the answer has a field of the wrong type")
    title = scrub_lone_surrogates(title)
    venue = scrub_lone_surrogates(venue)
    authors = [str(scrub_lone_surrogates(author)) for author in authors]
    stripped = title.strip() if title is not None else ""
    if (
        not stripped
        or " ".join(tokenise(stripped)) in PLACEHOLDER_TITLES
        or is_venue_like(stripped, venue)
    ):
        return Extraction(
            entry_id,
            ExtractStatus.NO_RESULT,
            authors=tuple(authors),
            venue=venue,
            year=year,
            cache_key=key,
        )
    return Extraction(
        entry_id,
        ExtractStatus.OK,
        title=stripped,
        authors=tuple(authors),
        venue=venue,
        year=year,
        cache_key=key,
    )
