"""Build a robustness set from real silver test strings, by hand.

This tool answers the question: how much does the accuracy of the pipeline
fall when a reference string carries a controlled mistake? It is not part of
the pipeline. It takes the masked silver test entries (their gold labels stay
as they are), draws a subsample of about ``--entries`` entries stratified by
the silver class, and writes one benchmark input per perturbation variant.

Variants are a family at a severity. The rule-based families locate the title,
the first author, the year and the venue of a string (see below) and change
exactly one thing, or the whole string for OCR-like noise:

- ``title_typo`` 1 and 2: character edits in the title (3 and 8 percent);
- ``title_words`` 1 and 2: one title word dropped; a quarter dropped and two
  pairs of neighbouring words swapped;
- ``title_truncated`` 1 and 2: the title cut to 70 and to 40 percent of its
  words;
- ``authors`` 1 and 2: the surname of the first author misspelled; all authors
  after the first replaced by "et al.";
- ``year`` 1 and 2: the year moved by one and by two, in a drawn direction;
- ``venue`` 1 and 2: the venue abbreviated; the venue replaced by a wrong but
  plausible one;
- ``ocr`` 1 and 2: OCR-like confusions (l and 1, O and 0, m and rn, ...) in 2
  and 6 percent of the characters, plus one and two word-space edits;
- ``title_removed`` 1: the title cut out of the string.

The ``restyle`` family (severity 1: another citation style; severity 2: the
venue abbreviated, initials, "et al.") is written by a language model through
the caching extraction client. The answer is rejected if it holds a number
that the original lacks, an identifier pattern or an implausible length.
A ``base`` variant holds the unperturbed entries, so that evaluation compares
each variant with the same strings before the change.

Spans come from the cached extraction of the pipeline (``--extraction-cache``
with the cache directory of the production chain) and are searched in the raw
string. Without a cached answer a few rules apply (a quoted title, the last
year). An entry for which the span of a family cannot be found is skipped for
that variant, and the manifest counts every reason.

Every choice is a keyed hash of the seed, a purpose and the entry id, so equal
inputs give equal files. The language model has three modes: live (``--endpoint``;
the key comes from the environment variable of the extraction step and
nowhere else), ``--cache-only`` (a miss skips the entry and is counted) and
``--no-llm`` (the restyle family is left out).

Output under ``--out``: ``<variant>/in/<year>/<variant>.jsonl``,
``<variant>/gold/labels.jsonl`` and ``<variant>/strata.jsonl`` for each
variant (the class is ``family/severity``; the axes are the family, the
severity, the silver class and the source entry), ``sample.jsonl``,
``examples.md`` (three entries per family) and ``manifest.json``, written last.
A perturbed entry has the id ``<paper>#<key>~<variant>``, so that ids are
unique over all variants; its gold label is that of the source entry.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from citematch.core.config import ExtractParams
from citematch.core.constants import (
    LABEL_TEMPERATURE,
    PERTURB_BASE_VARIANT,
    PERTURB_DEFAULT_ENTRIES,
    PERTURB_DEFAULT_SEED,
    PERTURB_DROP_SHARE,
    PERTURB_DROP_SWAPS,
    PERTURB_EXAMPLES_NAME,
    PERTURB_EXAMPLES_PER_FAMILY,
    PERTURB_EXTRACTION_MODEL,
    PERTURB_KEY_SEPARATOR,
    PERTURB_MANIFEST_NAME,
    PERTURB_MIN_PER_CLASS,
    PERTURB_MIN_SURNAME_LETTERS,
    PERTURB_MIN_TITLE_WORDS_DROP,
    PERTURB_MIN_TITLE_WORDS_TRUNCATE,
    PERTURB_OCR_CONFUSIONS,
    PERTURB_OCR_RATES,
    PERTURB_PURPOSE_SAMPLE,
    PERTURB_RESTYLE_ANSWER_KEY,
    PERTURB_RESTYLE_MAX_LENGTH_RATIO,
    PERTURB_RESTYLE_MIN_LENGTH_RATIO,
    PERTURB_RESTYLE_MODEL,
    PERTURB_RESTYLE_PROMPT_ABBREVIATE,
    PERTURB_RESTYLE_PROMPT_STYLE,
    PERTURB_RESTYLE_STYLES,
    PERTURB_TRUNCATE_KEEP,
    PERTURB_TYPO_RATES,
    PERTURB_WRONG_VENUES,
    PERTURB_YEAR_SHIFTS,
    PROMPT_VERSION,
    SYNTH_VENUE_ABBREVIATIONS,
    SYNTH_VENUE_DROPPED_WORDS,
)
from citematch.core.contracts import (
    BibEntry,
    ConfigError,
    EntryId,
    Extraction,
    ExtractionAnswer,
    MalformedExtractionError,
    PermanentItemError,
    TransientItemError,
)
from citematch.core.keyed_hash import get_key
from citematch.evaluation.dataset_io import write_jsonl
from citematch.evaluation.masking import find_mask_spans, tidy
from citematch.linking.extract import (
    CachingExtractionClient,
    extract_fields,
    make_http_client,
    scrub_lone_surrogates,
)
from citematch.storage.fingerprint import get_code_state, get_sha256
from citematch.storage.jsonl import open_atomic_text

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKERS = 8
_KEY_RANGE = 2**64
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_QUOTES = "\"'“”‘’«»"
_YEAR = re.compile(r"(?<!\d)(?:1[89]\d\d|20[0-3]\d)(?!\d)")
_QUOTED_TITLE = re.compile(r"[“\"]([^”\"]{12,})[”\"]")
_INITIALS_AFTER = re.compile(r",?\s*(?:[A-Z]\.[\s-]*)+")
_DIGITS = re.compile(r"\d+")

Span = tuple[int, int]


class Family(StrEnum):
    """The kinds of change; the value is the file and class name."""

    TITLE_TYPO = "title_typo"
    TITLE_WORDS = "title_words"
    TITLE_TRUNCATED = "title_truncated"
    AUTHORS = "authors"
    YEAR = "year"
    VENUE = "venue"
    OCR = "ocr"
    TITLE_REMOVED = "title_removed"
    RESTYLE = "restyle"


class LlmMode(StrEnum):
    """How the restyle family gets its answers."""

    LIVE = "live"
    CACHE_ONLY = "cache_only"
    NONE = "none"


@dataclass(frozen=True)
class Variant:
    """A family at a severity."""

    family: Family
    severity: int

    @property
    def name(self) -> str:
        """The variant name, used as chunk name and in the entry id."""
        return f"{self.family.value}-{self.severity}"

    @property
    def stratum(self) -> str:
        """The class of the entries of this variant in the strata file."""
        return f"{self.family.value}/{self.severity}"


RULE_VARIANTS = tuple(
    Variant(family, severity)
    for family in Family
    if family is not Family.RESTYLE
    for severity in ((1,) if family is Family.TITLE_REMOVED else (1, 2))
)
RESTYLE_VARIANTS = (Variant(Family.RESTYLE, 1), Variant(Family.RESTYLE, 2))


class NotApplicableError(Exception):
    """A variant cannot be built for an entry; the message is the reason."""


@dataclass(frozen=True)
class Draw:
    """The keyed choices of one entry in one variant."""

    seed: int
    entry_id: str
    variant: str

    def key(self, label: str) -> int:
        """Return the keyed 64-bit hash of the choice ``label``."""
        return get_key(self.seed, f"perturb-{self.variant}-{label}", self.entry_id)

    def unit(self, label: str) -> float:
        """Return the choice ``label`` as a number in [0, 1)."""
        return self.key(label) / _KEY_RANGE

    def pick(self, label: str, n: int) -> int:
        """Return the choice ``label`` as an integer in [0, n)."""
        return self.key(label) % n

    def lowest(self, label: str, candidates: Sequence[int], count: int) -> list[int]:
        """Return the ``count`` candidates with the lowest keys, sorted."""
        ranked = sorted(candidates, key=lambda i: self.key(f"{label}-{i}"))
        return sorted(ranked[:count])


# ------------------------------------------------------------------- spans


@dataclass(frozen=True)
class Spans:
    """Where the fields of a reference string are, as offsets into the string.

    Attributes
    ----------
    title, year, venue:
        The span of the field, or ``None`` if it was not found.
    first_surname:
        The span of the surname of the first author, if the first author is
        found before the title.
    authors_end:
        The end of the author block (the last located author, with initials).
    n_authors:
        The number of authors located before the title.
    source:
        ``extraction`` or ``rules``.
    """

    title: Span | None = None
    first_surname: Span | None = None
    authors_end: int | None = None
    n_authors: int = 0
    year: Span | None = None
    venue: Span | None = None
    source: str = "rules"


def _find_text(raw: str, needle: str, start: int = 0) -> Span | None:
    """Find ``needle`` in ``raw`` from ``start``, ignoring case and spacing."""
    needle = needle.strip()
    if not needle:
        return None
    at = raw.find(needle, start)
    if at >= 0:
        return at, at + len(needle)
    pattern = r"\s+".join(re.escape(word) for word in needle.split())
    match = re.compile(pattern, re.IGNORECASE).search(raw, start)
    return match.span() if match else None


def _trim_title(raw: str, span: Span | None) -> Span | None:
    """Cut closing punctuation off a title span, so that it stays outside."""
    if span is None:
        return None
    start, end = span
    while end > start and raw[end - 1] in ",.;: ":
        end -= 1
    return (start, end) if end > start else None


def _surname_of(author: str) -> str | None:
    """Return the surname of an extracted author name, or ``None``."""
    head, comma, _ = author.strip().partition(",")
    parts = head.split() if comma else author.split()
    if not parts:
        return None
    token = (parts[0] if comma else parts[-1]).strip(".,;")
    return token if len(token) >= 2 and token[0].isalpha() else None


def _extend_initials(raw: str, end: int, limit: int) -> int:
    """Extend ``end`` over initials that follow a surname, up to ``limit``."""
    match = _INITIALS_AFTER.match(raw, end)
    if match:
        end = match.end()
        while end > 0 and raw[end - 1].isspace():
            end -= 1
    return min(end, limit)


def _last_year(raw: str, wanted: int | None, outside: Span | None) -> Span | None:
    """Return the last year in ``raw`` (equal to ``wanted`` if given)."""
    found = [
        m.span()
        for m in _YEAR.finditer(raw)
        if (wanted is None or int(m.group()) == wanted)
        and not (outside and outside[0] <= m.start() < outside[1])
    ]
    return found[-1] if found else None


def locate_spans(raw: str, extraction: Extraction | None) -> Spans:
    """Locate the title, authors, year and venue of ``raw``.

    With an extraction the fields it names are searched in ``raw``; without
    one a quoted title and the last year are used. A field that cannot be found
    is ``None``.
    """
    if extraction is None:
        quoted = _QUOTED_TITLE.search(raw)
        title = _trim_title(raw, quoted.span(1) if quoted else None)
        return Spans(title=title, year=_last_year(raw, None, title))
    title = _find_text(raw, extraction.title) if extraction.title else None
    title = _trim_title(raw, title)
    venue = (
        _find_text(raw, extraction.venue, title[1] if title else 0)
        if extraction.venue
        else None
    )
    limit = title[0] if title else len(raw)
    located: list[tuple[int, Span]] = []
    cursor = 0
    for index, author in enumerate(extraction.authors or ()):
        surname = _surname_of(author)
        if surname is None:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(surname)}(?!\w)")
        match = pattern.search(raw, cursor, limit)
        if match:
            located.append((index, match.span()))
            cursor = match.end()
    first = located[0][1] if located and located[0][0] == 0 else None
    authors_end = located[-1][1][1] if located else None
    if first is not None and first[0] == 0 and authors_end is not None:
        # Surname first ("Braun, V."): the initials after a surname belong to it.
        authors_end = _extend_initials(raw, authors_end, limit)
    return Spans(
        title=title,
        first_surname=first,
        authors_end=authors_end,
        n_authors=len(located),
        year=_last_year(raw, extraction.year, title) if extraction.year else None,
        venue=venue,
        source="extraction",
    )


# -------------------------------------------------------------- perturbations


def replace_span(raw: str, span: Span, new: str) -> str:
    """Return ``raw`` with the text of ``span`` replaced by ``new``."""
    return raw[: span[0]] + new + raw[span[1] :]


def apply_typos(text: str, n_edits: int, draw: Draw, label: str) -> str:
    """Change ``n_edits`` letters of ``text``: replace, delete, double, swap."""
    positions = [i for i, c in enumerate(text) if c.isalpha()]
    chosen = draw.lowest(f"{label}-pos", positions, n_edits)
    chars = list(text)
    for i in reversed(chosen):
        char = chars[i]
        operation = draw.pick(f"{label}-op-{i}", 4)
        if operation == 0:
            options = [x for x in _LETTERS if x != char.lower()]
            new = options[draw.pick(f"{label}-sub-{i}", len(options))]
            chars[i] = new.upper() if char.isupper() else new
        elif operation == 1 and len(chars) > 1:
            del chars[i]
        elif (
            operation == 3
            and i + 1 < len(chars)
            and chars[i + 1].isalpha()
            and chars[i + 1] != char
        ):
            chars[i], chars[i + 1] = chars[i + 1], char
        else:
            chars.insert(i, char)
    return "".join(chars)


def _need_title(spans: Spans) -> Span:
    if spans.title is None:
        raise NotApplicableError("no_title_span")
    return spans.title


def perturb_title_typo(raw: str, spans: Spans, severity: int, draw: Draw) -> str:
    """Make character edits in the title."""
    span = _need_title(spans)
    title = raw[span[0] : span[1]]
    letters = sum(c.isalpha() for c in title)
    count = max(1, round(PERTURB_TYPO_RATES[severity - 1] * letters))
    return replace_span(raw, span, apply_typos(title, count, draw, "typo"))


def perturb_title_words(raw: str, spans: Spans, severity: int, draw: Draw) -> str:
    """Drop one title word (severity 1) or a quarter and swap pairs (2)."""
    span = _need_title(spans)
    words = raw[span[0] : span[1]].split(" ")
    if len(words) < PERTURB_MIN_TITLE_WORDS_DROP:
        raise NotApplicableError("title_too_short")
    drop = 1 if severity == 1 else max(2, round(PERTURB_DROP_SHARE * len(words)))
    gone = set(draw.lowest("drop", range(len(words)), drop))
    kept = [w for i, w in enumerate(words) if i not in gone]
    if severity == 2:
        for n in range(PERTURB_DROP_SWAPS):
            at = draw.pick(f"swap-{n}", len(kept) - 1)
            kept[at], kept[at + 1] = kept[at + 1], kept[at]
    return replace_span(raw, span, " ".join(kept))


def perturb_title_truncated(raw: str, spans: Spans, severity: int, draw: Draw) -> str:
    """Cut the title to a share of its words."""
    span = _need_title(spans)
    words = raw[span[0] : span[1]].split(" ")
    if len(words) < PERTURB_MIN_TITLE_WORDS_TRUNCATE:
        raise NotApplicableError("title_too_short")
    keep = max(2, math.ceil(PERTURB_TRUNCATE_KEEP[severity - 1] * len(words)))
    short = " ".join(words[:keep]).rstrip(",:;-–— ")
    return replace_span(raw, span, short)


def perturb_authors(raw: str, spans: Spans, severity: int, draw: Draw) -> str:
    """Misspell the first surname (severity 1) or reduce to "et al." (2)."""
    first, end = spans.first_surname, spans.authors_end
    if first is None or end is None:
        raise NotApplicableError("no_author_span")
    if severity == 1:
        surname = raw[first[0] : first[1]]
        if sum(c.isalpha() for c in surname) < PERTURB_MIN_SURNAME_LETTERS:
            raise NotApplicableError("surname_too_short")
        return replace_span(raw, first, apply_typos(surname, 1, draw, "surname"))
    if spans.n_authors < 2:
        raise NotApplicableError("single_author")
    first_end = first[1] if first[0] > 0 else _extend_initials(raw, first[1], end)
    window = raw[first_end : end + 10]
    if first_end >= end or re.search(r"et\s+al", window, re.IGNORECASE):
        raise NotApplicableError("authors_not_reducible")
    tail = raw[end:]
    return raw[:first_end] + " et al." + tail.removeprefix(".")


def perturb_year(raw: str, spans: Spans, severity: int, draw: Draw) -> str:
    """Move the year by one or two, in a drawn direction."""
    if spans.year is None:
        raise NotApplicableError("no_year_span")
    sign = 1 if draw.pick("sign", 2) else -1
    year = int(raw[spans.year[0] : spans.year[1]]) + sign * PERTURB_YEAR_SHIFTS[
        severity - 1
    ]
    return replace_span(raw, spans.year, str(year))


def abbreviate_venue(venue: str) -> str:
    """Abbreviate a venue name in the manner of ISO 4."""
    words = venue.split()
    if len(words) < 2:
        return venue
    kept = [w for w in words if w.lower() not in SYNTH_VENUE_DROPPED_WORDS]
    return " ".join(SYNTH_VENUE_ABBREVIATIONS.get(w.lower(), w) for w in kept)


def perturb_venue(raw: str, spans: Spans, severity: int, draw: Draw) -> str:
    """Abbreviate the venue (severity 1) or replace it by another (2)."""
    if spans.venue is None:
        raise NotApplicableError("no_venue_span")
    venue = raw[spans.venue[0] : spans.venue[1]]
    if severity == 1:
        return replace_span(raw, spans.venue, abbreviate_venue(venue))
    lowered = venue.lower()
    options = [
        v
        for v in PERTURB_WRONG_VENUES
        if v.lower() not in lowered and lowered not in v.lower()
    ]
    return replace_span(raw, spans.venue, options[draw.pick("venue", len(options))])


def _space_edit(text: str, draw: Draw, step: int) -> str:
    """Merge two words (even step) or split one word (odd step)."""
    if step % 2 == 0:
        spots = [
            i
            for i in range(1, len(text) - 1)
            if text[i] == " " and text[i - 1].isalpha() and text[i + 1].isalpha()
        ]
        if spots:
            at = draw.lowest(f"merge-{step}", spots, 1)[0]
            return text[:at] + text[at + 1 :]
    else:
        spots = [
            i
            for i in range(2, len(text) - 2)
            if all(c.isalpha() for c in text[i - 2 : i + 2])
        ]
        if spots:
            at = draw.lowest(f"split-{step}", spots, 1)[0]
            return text[:at] + " " + text[at:]
    return text


def perturb_ocr(raw: str, spans: Spans, severity: int, draw: Draw) -> str:
    """Apply OCR-like character confusions and word-space edits to ``raw``."""
    chars = list(raw)
    candidates = [i for i, c in enumerate(chars) if c in PERTURB_OCR_CONFUSIONS]
    visible = sum(not c.isspace() for c in raw)
    count = max(1, round(PERTURB_OCR_RATES[severity - 1] * visible))
    for i in draw.lowest("ocr", candidates, count):
        chars[i] = PERTURB_OCR_CONFUSIONS[chars[i]]
    text = "".join(chars)
    for step in range(severity):
        text = _space_edit(text, draw, step)
    return text


def perturb_title_removed(raw: str, spans: Spans, severity: int, draw: Draw) -> str:
    """Cut the title (with its quotes) out of the string."""
    start, end = _need_title(spans)
    quoted = start > 0 and raw[start - 1] in _QUOTES
    while start > 0 and raw[start - 1] in _QUOTES:
        start -= 1
    if quoted:
        # The closing quote may stand behind the comma that ends the title.
        while end < len(raw) and raw[end] in _QUOTES + ",.;: ":
            end += 1
    text = tidy(raw[:start] + " " + raw[end:])
    if len(text) < 10:
        raise NotApplicableError("nothing_left")
    return text


Perturbation = Callable[[str, Spans, int, Draw], str]
RULE_FUNCTIONS: Mapping[Family, Perturbation] = {
    Family.TITLE_TYPO: perturb_title_typo,
    Family.TITLE_WORDS: perturb_title_words,
    Family.TITLE_TRUNCATED: perturb_title_truncated,
    Family.AUTHORS: perturb_authors,
    Family.YEAR: perturb_year,
    Family.VENUE: perturb_venue,
    Family.OCR: perturb_ocr,
    Family.TITLE_REMOVED: perturb_title_removed,
}


def apply_rule(
    variant: Variant, raw: str, spans: Spans, seed: int, entry_id: str
) -> str:
    """Perturb ``raw`` for a rule-based variant.

    Raises
    ------
    NotApplicableError:
        If a span is missing, the string does not change, or the result
        shows an identifier pattern.
    """
    draw = Draw(seed, entry_id, variant.name)
    new = RULE_FUNCTIONS[variant.family](raw, spans, variant.severity, draw)
    if new == raw:
        raise NotApplicableError("no_change")
    if find_mask_spans(new):
        raise NotApplicableError("identifier_residue")
    return new


# -------------------------------------------------------------------- restyle


def build_restyle_request(
    model: str, raw: str, severity: int, style: str
) -> dict[str, object]:
    """Build the request body that asks the model to rewrite ``raw``."""
    prompt = (
        PERTURB_RESTYLE_PROMPT_STYLE.replace("{style}", style)
        if severity == 1
        else PERTURB_RESTYLE_PROMPT_ABBREVIATE
    )
    return {
        "model": model,
        "temperature": LABEL_TEMPERATURE,
        "disable_fallbacks": True,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": raw},
        ],
    }


def parse_restyle_answer(answer: ExtractionAnswer) -> str:
    """Read the rewritten string out of a model answer.

    Raises
    ------
    MalformedExtractionError:
        If the text is not a JSON object with a non-empty string ``reference``.
    """
    try:
        data = json.loads(answer.text)
    except json.JSONDecodeError as error:
        raise MalformedExtractionError("the restyle answer is not JSON") from error
    value = data.get(PERTURB_RESTYLE_ANSWER_KEY) if isinstance(data, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise MalformedExtractionError("the restyle answer has no reference")
    return " ".join((scrub_lone_surrogates(value) or "").split())


def check_restyle(raw: str, new: str) -> None:
    """Reject a rewrite that adds facts, an identifier or has a odd length.

    Raises
    ------
    NotApplicableError:
        With the reason ``restyle_unchanged``, ``restyle_length``,
        ``restyle_adds_numbers`` or ``identifier_residue``.
    """
    if new == raw:
        raise NotApplicableError("restyle_unchanged")
    ratio = len(new) / max(len(raw), 1)
    low, high = PERTURB_RESTYLE_MIN_LENGTH_RATIO, PERTURB_RESTYLE_MAX_LENGTH_RATIO
    if not low <= ratio <= high:
        raise NotApplicableError("restyle_length")
    known = set(_DIGITS.findall(raw))
    if any(len(d) >= 2 and d not in known for d in _DIGITS.findall(new)):
        raise NotApplicableError("restyle_adds_numbers")
    if find_mask_spans(new):
        raise NotApplicableError("identifier_residue")


def restyle_one(
    client: CachingExtractionClient,
    model: str,
    variant: Variant,
    entry_id: str,
    raw: str,
    seed: int,
) -> tuple[str | None, str, bool]:
    """Restyle one string; return (text, reason if skipped, whether fresh)."""
    draw = Draw(seed, entry_id, variant.name)
    style = PERTURB_RESTYLE_STYLES[draw.pick("style", len(PERTURB_RESTYLE_STYLES))]
    body = build_restyle_request(model, raw, variant.severity, style)
    try:
        answer, fresh = client.fetch(body)
        if fresh:
            client.store(body, answer)
        text = parse_restyle_answer(answer)
        check_restyle(raw, text)
    except NotApplicableError as skip:
        return None, str(skip), fresh
    except MalformedExtractionError:
        return None, "llm_malformed", fresh
    except (PermanentItemError, TransientItemError):
        return None, "llm_unavailable", False
    return text, "", fresh


# ------------------------------------------------------------------- the set


@dataclass(frozen=True)
class Source:
    """One entry of the input."""

    entry_id: str
    paper_id: str
    key: str
    year: str
    raw: str
    entry: Mapping[str, object]
    silver_class: str


def read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read the JSON objects of a JSONL file."""
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read_sources(
    chunks: Sequence[Path], labels: Mapping[str, object], classes: Mapping[str, str]
) -> list[Source]:
    """Read the labelled entries with a silver class, ordered by id."""
    found: dict[str, Source] = {}
    for chunk in chunks:
        for paper in read_jsonl(chunk):
            paper_id = str(paper["paper_id"])
            bib = paper["bib_entries"]
            assert isinstance(bib, dict)
            for key, entry in bib.items():
                entry_id = f"{paper_id}#{key}"
                raw = entry.get("bib_entry_raw")
                if entry_id in labels and entry_id in classes and isinstance(raw, str):
                    found[entry_id] = Source(
                        entry_id, paper_id, key, chunk.parent.name, raw, entry,
                        classes[entry_id],
                    )  # fmt: skip
    return [found[k] for k in sorted(found)]


def draw_subsample(
    sources: Sequence[Source], total: int, seed: int
) -> list[Source]:
    """Draw about ``total`` sources, stratified by the silver class.

    Each class gets its share of ``total``, at least ``PERTURB_MIN_PER_CLASS``
    (or all of a smaller class); within a class the lowest keyed hashes win.
    """
    by_class: dict[str, list[Source]] = defaultdict(list)
    for source in sources:
        by_class[source.silver_class].append(source)
    chosen: list[Source] = []
    for name in sorted(by_class):
        members = by_class[name]
        quota = max(PERTURB_MIN_PER_CLASS, round(total * len(members) / len(sources)))
        ranked = sorted(
            members, key=lambda s: get_key(seed, PERTURB_PURPOSE_SAMPLE, s.entry_id)
        )
        chosen.extend(ranked[:quota])
    return sorted(chosen, key=lambda s: s.entry_id)


def variant_entry_id(source: Source, variant: str) -> str:
    """Return the id of the source entry in a variant."""
    return f"{source.paper_id}#{source.key}{PERTURB_KEY_SEPARATOR}{variant}"


def make_cache_lookup(
    cache_dir: Path, model: str
) -> Callable[[str, str], Extraction | None]:
    """Return a function that reads the cached extraction of a string, if any."""
    params = ExtractParams(PROMPT_VERSION, model, cache_dir)

    def lookup(entry_id: str, raw: str) -> Extraction | None:
        entry = BibEntry(EntryId(entry_id), raw, (), ())
        try:
            return extract_fields(params, entry)
        except (PermanentItemError, TransientItemError, MalformedExtractionError):
            return None

    return lookup


@dataclass(frozen=True)
class Settings:
    """The choices of one build."""

    seed: int = PERTURB_DEFAULT_SEED
    entries: int = PERTURB_DEFAULT_ENTRIES
    restyle_model: str = PERTURB_RESTYLE_MODEL
    llm_mode: LlmMode = LlmMode.NONE
    workers: int = DEFAULT_WORKERS


def write_variant(
    out: Path,
    name: str,
    stratum: Variant | None,
    texts: Mapping[str, str],
    sources: Sequence[Source],
    labels: Mapping[str, Mapping[str, object]],
) -> None:
    """Write the input, the labels and the strata of one variant."""
    papers: dict[tuple[str, str], dict[str, object]] = {}
    label_rows: list[dict[str, object]] = []
    strata: list[dict[str, object]] = []
    for source in sources:
        if source.entry_id not in texts:
            continue
        new_id = variant_entry_id(source, name)
        paper = papers.setdefault(
            (source.year, source.paper_id),
            {"paper_id": source.paper_id, "bib_entries": {}},
        )
        bib = paper["bib_entries"]
        assert isinstance(bib, dict)
        bib[f"{source.key}{PERTURB_KEY_SEPARATOR}{name}"] = {
            **source.entry, "bib_entry_raw": texts[source.entry_id],
        }  # fmt: skip
        label_rows.append({**labels[source.entry_id], "entry_id": new_id})
        family, severity = (
            (stratum.family.value, stratum.severity) if stratum else (name, 0)
        )
        strata.append(
            {
                "entry_id": new_id,
                "class": f"{family}/{severity}",
                "axes": {
                    "family": family,
                    "severity": str(severity),
                    "silver_class": source.silver_class,
                    "source_entry": source.entry_id,
                },
            }
        )
    for year in sorted({y for y, _ in papers}):
        write_jsonl(
            out / name / "in" / year / f"{name}.jsonl",
            [p for (y, _), p in sorted(papers.items()) if y == year],
        )
    write_jsonl(out / name / "gold" / "labels.jsonl", label_rows)
    write_jsonl(out / name / "strata.jsonl", strata)


def write_examples(
    path: Path,
    sources: Sequence[Source],
    results: Mapping[str, Mapping[str, str]],
    seed: int,
) -> None:
    """Write three examples per family: the original and each severity."""
    lines = ["# Examples of the perturbation families", ""]
    for family in Family:
        names = [
            v.name
            for v in (*RULE_VARIANTS, *RESTYLE_VARIANTS)
            if v.family is family
        ]
        first = results.get(names[0], {})
        usable = [s for s in sources if s.entry_id in first]
        both = [
            s
            for s in usable
            if all(s.entry_id in results.get(n, {}) for n in names)
        ]
        pool = both or usable
        pool = sorted(pool, key=lambda s: get_key(seed, "perturb-example", s.entry_id))
        lines += [f"## {family.value}", ""]
        for source in pool[:PERTURB_EXAMPLES_PER_FAMILY]:
            lines.append(f"- `{source.entry_id}` ({source.silver_class})")
            lines.append(f"  - original: {source.raw}")
            for name in names:
                if source.entry_id in results.get(name, {}):
                    lines.append(f"  - {name}: {results[name][source.entry_id]}")
        if not pool:
            lines.append("No entry was perturbed.")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def build_set(
    chunks: Sequence[Path],
    labels_path: Path,
    strata_path: Path,
    out: Path,
    settings: Settings,
    lookup: Callable[[str, str], Extraction | None] | None,
    client: CachingExtractionClient | None,
) -> dict[str, object]:
    """Draw the subsample, build every variant and write the output.

    Raises
    ------
    ConfigError:
        If ``out`` already has a manifest, or the restyle family is asked
        for without a client.
    """
    if (out / PERTURB_MANIFEST_NAME).exists():
        raise ConfigError(f"{out} already has a manifest; use a fresh directory")
    if (settings.llm_mode is LlmMode.NONE) != (client is None):
        raise ConfigError("the client is given exactly when the model is used")
    labels = {str(r["entry_id"]): r for r in read_jsonl(labels_path)}
    classes = {str(r["entry_id"]): str(r["class"]) for r in read_jsonl(strata_path)}
    all_sources = read_sources(chunks, labels, classes)
    sources = draw_subsample(all_sources, settings.entries, settings.seed)
    spans = {
        s.entry_id: locate_spans(s.raw, lookup(s.entry_id, s.raw) if lookup else None)
        for s in sources
    }
    results: dict[str, dict[str, str]] = {}
    skipped: dict[str, Counter[str]] = {}
    for variant in RULE_VARIANTS:
        texts: dict[str, str] = {}
        reasons: Counter[str] = Counter()
        for s in sources:
            try:
                texts[s.entry_id] = apply_rule(
                    variant, s.raw, spans[s.entry_id], settings.seed, s.entry_id
                )
            except NotApplicableError as skip:
                reasons[str(skip)] += 1
        results[variant.name], skipped[variant.name] = texts, reasons
    n_requests = n_fresh = 0
    if client is not None:
        for variant in RESTYLE_VARIANTS:
            with ThreadPoolExecutor(max_workers=settings.workers) as pool:
                answers = list(
                    pool.map(
                        lambda s, variant=variant: restyle_one(
                            client,
                            settings.restyle_model,
                            variant,
                            s.entry_id,
                            s.raw,
                            settings.seed,
                        ),
                        sources,
                    )
                )
            texts, reasons = {}, Counter()
            for s, (text, reason, fresh) in zip(sources, answers, strict=True):
                n_requests += 1
                n_fresh += fresh
                if text is None:
                    reasons[reason] += 1
                else:
                    texts[s.entry_id] = text
            results[variant.name], skipped[variant.name] = texts, reasons
    results[PERTURB_BASE_VARIANT] = {s.entry_id: s.raw for s in sources}
    by_name = {v.name: v for v in (*RULE_VARIANTS, *RESTYLE_VARIANTS)}
    for name, texts in results.items():
        write_variant(out, name, by_name.get(name), texts, sources, labels)
    write_jsonl(
        out / "sample.jsonl",
        [
            {"entry_id": s.entry_id, "class": s.silver_class, "year": s.year,
             "spans_source": spans[s.entry_id].source}
            for s in sources
        ],
    )  # fmt: skip
    write_examples(out / PERTURB_EXAMPLES_NAME, sources, results, settings.seed)
    manifest: dict[str, object] = {
        "seed": settings.seed,
        "entries_requested": settings.entries,
        "input_entries": len(all_sources),
        "sampled_entries": len(sources),
        "sampled_per_class": dict(Counter(s.silver_class for s in sources)),
        "spans_source": dict(Counter(sp.source for sp in spans.values())),
        "variants": {
            name: {"entries": len(texts), "skipped": dict(skipped.get(name, {}))}
            for name, texts in results.items()
        },
        "llm": {
            "mode": settings.llm_mode.value,
            "model": settings.restyle_model,
            "requests": n_requests,
            "fresh_requests": n_fresh,
        },
        "inputs_sha256": {
            str(p): get_sha256(p) for p in (*chunks, labels_path, strata_path)
        },
        "outputs_sha256": {
            str(p.relative_to(out)): get_sha256(p)
            for p in sorted(out.rglob("*"))
            if p.is_file()
        },
        **get_code_state(ROOT),
    }
    with open_atomic_text(out / PERTURB_MANIFEST_NAME) as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="PerturbStrings", description=__doc__)
    parser.add_argument("--chunks", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--strata", type=Path, required=True)
    parser.add_argument("--out", "--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=PERTURB_DEFAULT_SEED)
    parser.add_argument("--entries", type=int, default=PERTURB_DEFAULT_ENTRIES)
    parser.add_argument("--extraction-cache", type=Path, default=None)
    parser.add_argument("--extraction-model", default=PERTURB_EXTRACTION_MODEL)
    parser.add_argument("--llm-cache-dir", type=Path, default=None)
    parser.add_argument("--model", default=PERTURB_RESTYLE_MODEL)
    parser.add_argument("--endpoint", default=None)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    return parser


def make_client(
    args: argparse.Namespace,
) -> tuple[LlmMode, CachingExtractionClient | None]:
    """Choose the model mode and build the caching client.

    Raises
    ------
    ConfigError:
        If the model options contradict each other or are incomplete.
    """
    if args.no_llm:
        if args.cache_only or args.endpoint:
            raise ConfigError("--no-llm excludes --cache-only and --endpoint")
        return LlmMode.NONE, None
    if args.llm_cache_dir is None:
        raise ConfigError("give --llm-cache-dir, or --no-llm")
    if args.cache_only:
        if args.endpoint:
            raise ConfigError("--cache-only excludes --endpoint")
        return LlmMode.CACHE_ONLY, CachingExtractionClient(args.llm_cache_dir, None)
    if not args.endpoint:
        raise ConfigError("give --endpoint, or --cache-only, or --no-llm")
    params = ExtractParams(
        PROMPT_VERSION, args.model, args.llm_cache_dir, args.endpoint, args.workers
    )
    return LlmMode.LIVE, CachingExtractionClient(
        args.llm_cache_dir, make_http_client(params)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the tool; return the exit code."""
    args = build_parser().parse_args(argv)
    try:
        mode, client = make_client(args)
        lookup = (
            make_cache_lookup(args.extraction_cache, args.extraction_model)
            if args.extraction_cache
            else None
        )
        settings = Settings(
            args.seed, args.entries, args.model, mode, args.workers
        )
        manifest = build_set(
            args.chunks, args.labels, args.strata, args.out, settings, lookup, client
        )
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({k: manifest[k] for k in ("sampled_entries", "variants", "llm")},
                     indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
