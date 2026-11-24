"""Identifier masking of reference text, as the benchmark input needs it.

The gold labels of the benchmarks were derived from the identifiers that
sit in the raw reference text (arXiv ids, DOIs, URLs). The benchmark input
therefore carries the reference text with those identifiers removed, so
that the decision cannot read the answer off the text. The rule keeps venue
words. It is used by ``tools/openalex-subset/BuildBenchmarkInput.py``.

The rule, in two steps:

1. Ten patterns are searched in the raw text. They are tried independently
   and the matched spans of all of them are collected:

   - ``doi``: a DOI ``10.<4-9 digits>/<suffix>``, with an optional leading
     ``doi:`` or ``https://(dx.)doi.org/``; the suffix ends before the
     first whitespace, comma or semicolon and must not end in ``.``, ``)``
     or ``]``.
   - ``arxiv_url``: an ``arxiv.org`` or ``xxx.lanl.gov`` ``/abs/`` or
     ``/pdf/`` URL, with or without scheme and ``www.``.
   - ``corr_abs``: ``abs/<arXiv number>`` with an optional ``CoRR,``
     before it.
   - ``arxiv_prefix``: ``arXiv:<arXiv number>`` (also ``arxiv.org:``),
     with an optional trailing ``[category]``.
   - ``doi_host``: a bare ``doi.org`` host, with optional scheme.
   - ``other_url``: any ``http(s)://`` or ``www.`` URL.
   - ``mr_zbl``: ``MR`` and ``Zbl`` numbers and ACL ids such as
     ``P19-1234``.
   - ``old_id``: an old-style arXiv id ``archive/YYMMNNN``.
   - ``new_id``: a new-style arXiv id ``YYMM.NNNN(N)`` that is not part
     of a longer number.
   - ``category_tag``: a bracketed arXiv category such as ``[math.AG]``.

   An arXiv number is an optional archive and ``/``, then seven digits or
   ``YYMM.NNNN(N)``, then an optional ``vN``. Patterns match
   case-insensitively except ``mr_zbl``, ``new_id`` and ``category_tag``.
2. Overlapping or nested spans are merged into one span, so a URL is
   removed whole around a DOI inside it. The spans are cut out of the text
   and the rest is tidied: empty ``()``, ``[]`` and ``{}`` are dropped
   (repeatedly), whitespace is collapsed, whitespace before ``.,;`` is
   removed, a run of ``.,;`` collapses to its first character (so ``. ,``
   becomes ``.``), and spaces, commas and semicolons at both ends are
   stripped. A text
   without a match is returned unchanged, not even tidied.

The words ``arXiv``, ``preprint`` and ``e-print`` stay in the text.
"""

from __future__ import annotations

import re

from citematch.core.constants import SILVER_RESIDUE_PATTERNS

_ARCHIVE = r"[a-z]+(?:-[a-z]+)*(?:\.\s*[A-Za-z]{2})?"
_ARXIV_NUMBER = rf"(?:{_ARCHIVE}/)?(?:\d{{7}}|\d{{4}}\.\d{{4,5}})(?:v\d+)?"
_URL = r"(?:https?://|www\.)[^\s,;)\]]*[^\s,;.)\]]"

MASK_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "doi",
        re.compile(
            r"(?:(?:doi\s*:?\s*)|(?:https?://(?:dx\.)?doi\.org/))?"
            r"10\.\d{4,9}/[^\s,;]*[^\s,;.)\]]",
            re.IGNORECASE,
        ),
    ),
    (
        "arxiv_url",
        re.compile(
            r"(?:https?://)?(?:www\.)?(?:arxiv\.org|xxx\.lanl\.gov)/(?:abs|pdf)/"
            r"[^\s,;)\]]*[^\s,;.)\]]",
            re.IGNORECASE,
        ),
    ),
    ("corr_abs", re.compile(rf"(?:CoRR,?\s*)?abs/{_ARXIV_NUMBER}", re.IGNORECASE)),
    (
        "arxiv_prefix",
        re.compile(
            rf"arxiv\s*(?:\.org)?\s*:\s*{_ARXIV_NUMBER}(?:\s*\[[^\]]+\])?",
            re.IGNORECASE,
        ),
    ),
    ("doi_host", re.compile(r"(?:https?://)?(?:dx\.)?doi\.org/?", re.IGNORECASE)),
    ("other_url", re.compile(_URL, re.IGNORECASE)),
    (
        "mr_zbl",
        re.compile(r"\b(?:MR\s*\d{5,}|Zbl\s*(?:pre)?\d{4}\.\d{5}|[A-Z]\d{2}-\d{4})\b"),
    ),
    ("old_id", re.compile(rf"\b{_ARCHIVE}/\d{{7}}(?:v\d+)?\b")),
    ("new_id", re.compile(r"(?<![\d.])\d{2}(?:0[1-9]|1[0-2])\.\d{4,5}(?:v\d+)?(?!\d)")),
    (
        "category_tag",
        re.compile(r"\[(?:[a-z\-]+\.[A-Za-z]{2}|[a-z]+-[a-z]+|math|physics|stat|cs)\]"),
    ),
)


def merge_spans(found: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return ``found`` sorted, with overlapping spans merged into one."""
    spans: list[tuple[int, int]] = []
    for start, end in found:
        if spans and start < spans[-1][1]:
            spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
        else:
            spans.append((start, end))
    return spans


def find_mask_spans(raw: str) -> list[tuple[int, int]]:
    """Return the merged spans of ``raw`` that the masking rule removes.

    The spans are offsets into ``raw``, sorted and not overlapping.
    """
    return merge_spans(
        sorted(m.span() for _, rule in MASK_RULES for m in rule.finditer(raw))
    )


def tidy(text: str) -> str:
    """Collapse whitespace and drop brackets or punctuation left empty."""
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\(\s*\)|\[\s*\]|\{\s*\}", "", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,;])", r"\1", text)
    text = re.sub(r"([.,;])(?:\s*[.,;])+", r"\1", text)
    return text.strip(" ,;")


def mask_identifiers(raw: str) -> str:
    """Return ``raw`` with identifier surface forms removed.

    See the module docstring for the rule. A text in which nothing matches
    is returned unchanged.
    """
    spans = find_mask_spans(raw)
    if not spans:
        return raw
    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        pieces.append(raw[cursor:start])
        cursor = end
    pieces.append(raw[cursor:])
    return tidy("".join(pieces))


_CLOSER = {"(": ")", "[": "]", "{": "}"}


def _join_at_cut(left: str, right: str) -> str:
    """Join the text before a removed span to the text after it.

    Only the seam is tidied: a bracket pair that the cut left empty is
    dropped, whitespace at the seam becomes one space, and the punctuation
    at the seam collapses to its first character. A comma or semicolon is
    dropped when the cut sits at the start or the end of the text.
    """
    while True:
        inner_left, inner_right = left.rstrip(), right.lstrip()
        if (
            inner_left
            and inner_right
            and _CLOSER.get(inner_left[-1]) == inner_right[0]
        ):
            left, right = inner_left[:-1], inner_right[1:]
        else:
            break
    left_core = left.rstrip(" \t\n.,;")
    right_core = right.lstrip(" \t\n.,;")
    seam = left[len(left_core) :] + right[: len(right) - len(right_core)]
    punctuation = next((c for c in seam if c in ".,;"), "")
    if not right_core:
        return left_core + (punctuation if punctuation == "." else "")
    if not left_core:
        return right_core
    space = " " if any(c.isspace() for c in seam) else ""
    return left_core + punctuation + space + right_core


def cut_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """Return ``text`` without ``spans``, tidied only at the cuts.

    The text between the cuts stays byte for byte as it was, so author
    lists such as ``Fratini, S.; Mayou, D.`` keep their separators.
    """
    if not spans:
        return text
    result = text[: spans[0][0]]
    for index, (_, end) in enumerate(spans):
        following = spans[index + 1][0] if index + 1 < len(spans) else len(text)
        result = _join_at_cut(result, text[end:following])
    return result


def mask_identifiers_at_cuts(raw: str) -> str:
    """Return ``raw`` with identifier surface forms removed, tidied at the cuts.

    It finds the same spans as ``mask_identifiers`` but, unlike it, does not
    collapse punctuation or whitespace elsewhere in the text. A text in
    which nothing matches is returned unchanged.
    """
    return cut_spans(raw, find_mask_spans(raw))


def scrub_residue(text: str) -> str:
    """Remove what the masking rule leaves on purpose and a leak may use.

    The masking rule keeps the words ``arXiv`` and ``e-print`` and does not
    know every spelling of an identifier. This removes ``arXiv:``, ``doi:``,
    ``e-print``, category tags and anything that the identifier patterns of
    ``resolve_ids`` still match (``SILVER_RESIDUE_PATTERNS``). Only the
    seams of the cuts are tidied.
    """
    found = [
        match.span()
        for _, pattern in SILVER_RESIDUE_PATTERNS
        for match in pattern.finditer(text)
        if match.end() > match.start()
    ]
    return cut_spans(text, merge_spans(found))


def mask_like_silver(raw: str) -> str:
    """Return ``raw`` masked as the silver set masks it.

    The masking rule tidied at the cuts runs first, then the residue scrub.
    """
    return scrub_residue(mask_identifiers_at_cuts(raw))
