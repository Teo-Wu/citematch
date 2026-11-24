"""Classify reference strings by rules and by a language model.

This module describes what the references of arXiv papers look like. It is
used by hand tools only and never by the pipeline. It has two parts.

Rule axes. Every raw reference string gets three rule-based labels, without
any model call: its form (``EntryForm``), the identifiers it carries
(``IdentifierKind``) and a guess of the type of the cited work
(``TargetType``). The discipline of the citing paper is not computed here; it
is read from the paper's metadata by the caller.

Model labels. ``label_with_llm`` asks a language model for the target type of
one string. It only needs an ``ExtractionClient``, so the caller decides
whether the answers come from the network, from a cache or from a test
double. The request body has the same layout as the one of the extraction
step, so a caching client can store the answers.

The module follows the import rules for package code: it imports ``core``
only.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum

from citematch.core.constants import (
    ANSWER_KEY,
    ENOUGH_FREE_TITLE_WORDS,
    LABEL_TEMPERATURE,
    MAX_PLAIN_JOURNAL_CHARS,
    MIN_BODY_WORDS,
    MIN_CONTENT_WORD_CHARS,
    MIN_FREE_TITLE_WORDS,
    MIN_LOWER_TITLE_WORDS,
    MIN_MERGED_SEGMENTS,
    SHORT_PREPRINT_RUN_WORDS,
)
from citematch.core.contracts import (
    ExtractionAnswer,
    ExtractionClient,
    MalformedExtractionError,
)


class EntryForm(StrEnum):
    """What a raw reference string consists of."""

    TITLED = "titled"
    TITLELESS_JOURNAL = "titleless_journal"
    AUTHOR_OR_VENUE_ONLY = "author_or_venue_only"
    ID_ONLY = "id_only"
    MULTI_REFERENCE = "multi_reference"
    BODY_FRAGMENT = "body_fragment"


class IdentifierKind(StrEnum):
    """Which identifiers a raw reference string carries."""

    ARXIV = "arxiv"
    DOI = "doi"
    BOTH = "both"
    URL_ONLY = "url_only"
    NONE = "none"


class TargetType(StrEnum):
    """The kind of work that a reference points to."""

    JOURNAL = "journal"
    CONFERENCE = "conference"
    ARXIV_PREPRINT = "arxiv_preprint"
    BOOK_CHAPTER = "book_chapter"
    THESIS = "thesis"
    REPORT = "report"
    SOFTWARE_DATA_WEB = "software_data_web"
    UNPUBLISHED = "unpublished"
    NO_VENUE = "no_venue"


@dataclass(frozen=True)
class RuleLabel:
    """The three rule-based labels of one raw reference string.

    Attributes
    ----------
    form:
        What the string consists of.
    identifier:
        Which identifiers the string carries.
    target:
        The rule-based guess of the type of the cited work. It is coarse and
        is meant to define strata and to be corrected by a hand check.
    """

    form: EntryForm
    identifier: IdentifierKind
    target: TargetType


# ---------------------------------------------------------------- patterns


def _any(*alternatives: str, flags: int = 0) -> re.Pattern[str]:
    """Compile the alternation of ``alternatives``, each a regular expression."""
    return re.compile("|".join(alternatives), flags)


_ARXIV_NEW = re.compile(r"(?<![\d.])(0[7-9]|1\d|2[0-6])(0[1-9]|1[0-2])\.\d{4,5}(?!\d)")
_ARXIV_OLD = re.compile(
    r"\b(hep-th|hep-ph|hep-ex|hep-lat|gr-qc|astro-ph|cond-mat|quant-ph|math-ph"
    r"|math|nucl-th|nucl-ex|physics|nlin|cs|q-bio|chao-dyn|solv-int|alg-geom"
    r"|dg-ga|funct-an|q-alg|patt-sol|adap-org|comp-gas|supr-con|mtrl-th"
    r"|chem-ph|atom-ph|acc-phys|ao-sci|plasm-ph)(\.[A-Za-z\-]{2,})?\s?/\s?\d{7}"
    r"(v\d+)?\b",
    re.IGNORECASE,
)
_ARXIV_WORD = _any(
    r"arXiv", r"ArXiv", r"ARXIV", r"CoRR", r"e-?print", r"[Pp]reprint",
    r"hep-th/", r"hep-ph/", r"gr-qc/", r"quant-ph/", r"cond-mat/", r"astro-ph/",
    r"math/",
)  # fmt: skip
_DOI = re.compile(r"\b10\.\d{4,9}/\S+")
_URL = re.compile(r"https?://|www\.|\burl\b", re.IGNORECASE)
_URL_TOKEN = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)
_YEAR = re.compile(r"(?<!\d)(1[6-9]\d\d|20[0-2]\d)(?!\d)")
_YEAR_STRIP = re.compile(r"\b(1[6-9]|20)\d\d\b")
_QUOTE = re.compile('[“"«‘”„]\\s*\\S[^“”"„]{8,}' "[”\"»’“]|``[^`]{8,}''")
_IBID = re.compile(r"\bibid\b", re.IGNORECASE)
_BODY_WORD = re.compile(
    r"\b(we|is|are|this|that|which|our|can|was|were|thus|here|since|because|not)\b",
    re.IGNORECASE,
)
_FORMULA = "{{formula"

_THESIS = re.compile(
    r"thesis|dissertation|ph\.?\s?d\b|diplom|habilitation|master'?s", re.IGNORECASE
)
_SOFTWARE_HOST = re.compile(
    r"github\.|gitlab\.|zenodo|huggingface\.co|pypi|cran\.r-project", re.IGNORECASE
)
_SOFTWARE_WORD = re.compile(
    r"\b[Ss]oftware\b|[Cc]omputer program|[Tt]oolbox|\bR package"
)
_UNPUBLISHED = re.compile(
    r"in preparation|private communication|personal communication|unpublished"
    r"|in progress|to be published|forthcoming",
    re.IGNORECASE,
)
_REPORT = re.compile(
    r"tech(nical|\.)\s*rep|report|white ?paper|memorandum|note no"
    r"|\b(CERN|SLAC|FERMILAB|DESY|KEK|LA-UR|ATL-|CMS-PAS|LBNL|BNL|IFT|MIT-CTP)[-\s/]",
    re.IGNORECASE,
)
_REPORT_JOURNAL = re.compile(
    r"Rep(orts)?\.?\s*(Prog|Math|Phys)|Physics Reports|Phys\.\s*Rep"
    r"|Sci\.\s*Rep|Scientific Reports",
    re.IGNORECASE,
)
_PROCEEDINGS_JOURNAL = re.compile(
    r"Proc(eedings|\.)?\s*(of the\s*)?(Natl|Nat\.|National|R\.|Roy|Royal|Amer|Am\."
    r"|London|Cambridge|Edinburgh|Japan|Indian|IEEE\b(?!\s*(Int|Conf|Symp|Work)))",
    re.IGNORECASE,
)
_CONFERENCE = _any(
    r"\bProc\.", r"Proceedings", r"Conference", r"\bConf\.", r"Workshop",
    r"Symposium", r"\bSymp\.", r"Colloquium",
    r"\b[Ii]n\s*:?\s*(Proc|Advances|[A-Z]{3,}\b)",
    r"NeurIPS", r"\bNIPS", r"\bICML", r"\bICLR", r"\bCVPR", r"\bICCV", r"\bECCV",
    r"\bACL\b", r"EMNLP", r"NAACL", r"EACL", r"COLING", r"\bAAAI", r"IJCAI",
    r"\bKDD\b", r"SIGIR", r"SIGMOD", r"\bVLDB", r"[Ii]nterspeech", r"INTERSPEECH",
    r"ICASSP", r"\bLREC", r"\bSTOC", r"\bFOCS", r"\bSODA", r"\bICALP",
    r"Lecture Notes in Comput", r"\bWWW\b", r"ECIR", r"CIKM", r"WSDM", r"\bMICCAI",
    r"\bIROS", r"\bICRA", r"\bRSS\b", r"\bCoRL", r"\bUAI", r"AISTATS", r"\bCOLT\b",
    r"ECML", r"\bBMVC", r"\bWACV", r"\bICDM", r"\bSIGGRAPH", r"\bCHI\b",
)  # fmt: skip
_BOOK = _any(
    r"Univ(ersity|\.)?\s*Press", r"\bPress\b", r"Publishers", r"Publishing",
    r"Springer", r"Wiley", r"Birkh", r"Verlag", r"Addison", r"McGraw", r"Prentice",
    r"Kluwer", r"North[- ]Holland", r"World Scientific", r"Dover", r"Academic Press",
    r"Pergamon", r"Benjamin", r"CRC", r"Chapman", r"Cambridge U", r"Oxford U",
    r"\beds?\.", r"\(eds?\)", r"edited by", r"\bChapter\b", r"\bCh\.\s*\d",
    r"\bedition\b", r"\bed\.\b", r"\d(st|nd|rd|th) ed",
    r"Lecture Notes in (Math|Phys)", r"Graduate Texts", r"Grundlehren",
    r"Ann\.\s*of\s*Math\.\s*Stud", r"Progr(ess|\.) in Math", r"book",
    flags=re.IGNORECASE,
)  # fmt: skip
_WEB_WORD = re.compile(
    r"accessed|retrieved|\[online\]|online at|available (at|from|online)"
    r"|last visited|webpage|web page|blog",
    re.IGNORECASE,
)
_JOURNAL = _any(
    r"\bJ\.\s*[A-Z][a-z]{2,}\.", r"Journal", r"Phys\.", r"\bRev\.", r"Lett\.",
    r"\bAnn\.", r"Math\.",
    r"Comm(un)?\.", r"Nucl\.", r"Astrophys", r"Astron\.", r"\bApJ", r"MNRAS",
    r"\bA&A", r"\bAJ\b", r"PASP", r"Nature", r"Science\b", r"Trans\.", r"Acta",
    r"Bull\.", r"\bZ\.", r"Eur\.", r"Chem\.", r"Mod\.", r"Sov\.", r"JETP", r"JHEP",
    r"JCAP", r"Prog\.", r"Theor\.", r"Invent\.", r"Duke", r"Topology", r"Adv\.",
    r"Compos\.", r"Geom\.", r"Mon\.\s*Not", r"Physica", r"Opt\.", r"Appl\.", r"Sci\.",
    r"\b[Vv]ol\.", r"Phys Rev", r"PRL", r"\bPRD\b", r"\bPRB\b", r"Rep\. Prog",
    r"IEEE Trans", r"ACM Trans", r"Mach\. Learn", r"JMLR", r"TPAMI", r"Neural Comput",
    r"Biometrika", r"Ann\. Stat", r"Statist",
)  # fmt: skip
_VOLUME_PAGE = re.compile(
    r"\b[A-Z]?\d{1,4}\s*(\(\d{1,4}\))?\s*[,:]\s*(p\.\s*|pp\.\s*)?[A-Z]?\d{1,6}\b"
    r"(?!\.\d)"
    r"|\b[A-Z]?\d{1,4}\s*\((1[89]|20)\d\d\)\s*[A-Z]?\d{1,6}"
    r"|\b[Vv]ol\.?\s*\d|\b\d{1,4}\(\d{1,3}\)"
)

# Words that never make a run of words a title.
_STOP_WORDS = frozenset(
    "and et al in of the for on with to by from at as an or its is are be via pp"  # noqa: SIM905 (word list reads better as text)
    " vol no eds ed preprint press submitted published appear see also references"
    " therein ibid arxiv private communication unpublished phys rev lett nucl"
    " astrophys astron math theor comm commun proc journal letters review physics"
    " mathematics university eprint print hep th ph qc cond mat quant lat gr astro"
    " doi e-print paper this that des der die und de la le du di del von van pages page"
    " chapter edition accepted".split()
)
# Words that name a venue and so do not count as title words.
_VENUE_WORDS = frozenset(
    "journal review reviews letters physical proceedings conference transactions"  # noqa: SIM905 (word list reads better as text)
    " annals university press society international workshop symposium mathematical"
    " physics american european national academy sciences institute notes lecture"
    " series reports report communications quarterly bulletin association"
    " computational linguistics advances neural information processing systems ieee"
    " acm springer publishers publishing phys rev lett mod nucl astrophys math sci"
    " comm commun nat opt appl chem theor acta ann bull trans res technical system"
    " mol atom inform comput quant stat mech applied pure nature science".split()
)
# Function words that do not count as content words of a run.
_FUNCTION_WORDS = frozenset(
    "a an the of in on for and with to by from at as via or its is are be into"  # noqa: SIM905 (word list reads better as text)
    " under over between using toward towards through without about".split()
)
_TOKEN = re.compile(r"[^\W\d_][\w'’\-]*", re.UNICODE)
_RUN_SPLIT = re.compile(r"[,.;:()\[\]“”\"«»{}]|\s-\s|\s–\s")
_PLACEHOLDER = re.compile(r"\{\{[^}]*\}\}")
_PREPRINT_RUN = re.compile(
    r"\b(arxiv|preprint|eprint|e-print|hep-|gr-qc|quant-ph|cond-mat|astro-ph|math)\b",
    re.IGNORECASE,
)
# ---------------------------------------------------------------- rule axes


def _strip_identifiers(raw: str) -> str:
    """Replace links, DOIs and arXiv identifiers in ``raw`` by spaces."""
    text = _URL_TOKEN.sub(" ", raw)
    return _ARXIV_NEW.sub(" ", _ARXIV_OLD.sub(" ", _DOI.sub(" ", text)))


def has_title(raw: str) -> bool:
    """Tell whether ``raw`` contains a run of words that looks like a title.

    A quoted passage counts as a title. Otherwise the string is cut at field
    separators and a run of words counts as a title if it has enough content
    words that are neither venue words nor author initials.
    """
    if _QUOTE.search(raw):
        return True
    text = _PLACEHOLDER.sub(" X ", _strip_identifiers(raw))
    for chunk in _RUN_SPLIT.split(text):
        tokens = _TOKEN.findall(chunk)
        if not tokens:
            continue
        if _PREPRINT_RUN.search(chunk) and len(tokens) < SHORT_PREPRINT_RUN_WORDS:
            continue
        content = [
            w
            for w in tokens
            if len(w) >= MIN_CONTENT_WORD_CHARS and w.lower() not in _FUNCTION_WORDS
        ]
        lower = [w for w in content if w[0].islower() and w.lower() not in _STOP_WORDS]
        venue = [w for w in content if w.lower() in _VENUE_WORDS]
        initials = [w for w in tokens if len(w) == 1 and w.isupper()]
        free = len(content) - len(venue)
        if free < MIN_FREE_TITLE_WORDS or (initials and not lower):
            continue
        if (
            len(lower) >= MIN_LOWER_TITLE_WORDS
            or free >= ENOUGH_FREE_TITLE_WORDS
            or (len(lower) >= 1 and not initials)
        ):
            return True
    return False


def _has_arxiv_id(raw: str) -> bool:
    return bool(_ARXIV_NEW.search(raw) or _ARXIV_OLD.search(raw))


def _count_merged_references(raw: str) -> int:
    """Count the segments, split at semicolons, that carry their own year."""
    return max(1, sum(1 for part in raw.split(";") if _YEAR.search(part)))


def _is_body_fragment(raw: str) -> bool:
    """Tell whether running text leaked into the bibliography.

    A fragment has no year and no identifier, and either several words of
    running text or at least two formula placeholders.
    """
    if _YEAR.search(raw) or _has_arxiv_id(raw) or _DOI.search(raw):
        return False
    return len(_BODY_WORD.findall(raw)) >= MIN_BODY_WORDS or (
        raw.count(_FORMULA) >= MIN_BODY_WORDS - 1
    )


def classify_identifier(raw: str) -> IdentifierKind:
    """Return which identifiers the string ``raw`` carries.

    Only the text of the string is looked at. A link without an arXiv id or
    a DOI gives ``URL_ONLY``.
    """
    has_arxiv = _has_arxiv_id(raw)
    has_doi = bool(_DOI.search(raw))
    if has_arxiv and has_doi:
        return IdentifierKind.BOTH
    if has_arxiv:
        return IdentifierKind.ARXIV
    if has_doi:
        return IdentifierKind.DOI
    if _URL.search(raw):
        return IdentifierKind.URL_ONLY
    return IdentifierKind.NONE


def classify_form(raw: str) -> EntryForm:
    """Return what the string ``raw`` consists of.

    The checks run in a fixed order: body fragment, several merged
    references, a title, a journal citation without a title (a volume and page, or a
    journal name with a year), an identifier
    alone, and finally everything else (authors, venue or year only).
    """
    if _is_body_fragment(raw):
        return EntryForm.BODY_FRAGMENT
    if _count_merged_references(raw) >= MIN_MERGED_SEGMENTS or _IBID.search(raw):
        return EntryForm.MULTI_REFERENCE
    if has_title(raw):
        return EntryForm.TITLED
    bare = _strip_identifiers(raw)
    if _VOLUME_PAGE.search(bare) or (_JOURNAL.search(bare) and _YEAR.search(bare)):
        return EntryForm.TITLELESS_JOURNAL
    if _has_arxiv_id(raw) or _DOI.search(raw):
        return EntryForm.ID_ONLY
    return EntryForm.AUTHOR_OR_VENUE_ONLY


def classify_target(raw: str) -> TargetType:  # noqa: C901 (flat cue cascade)
    """Guess the type of the cited work from cue words in ``raw``.

    The cues are checked in a fixed order, from the most specific kind
    (thesis, software, unpublished, report) to the most general. A volume
    and page pattern, once years and identifiers are removed, outweighs a
    book or preprint cue, because a journal citation names its volume.
    """
    bare = _ARXIV_NEW.sub(
        "", _ARXIV_OLD.sub("", _DOI.sub("", _YEAR_STRIP.sub("", raw)))
    )
    has_volume_page = bool(_VOLUME_PAGE.search(bare))
    if _THESIS.search(raw):
        return TargetType.THESIS
    if _SOFTWARE_HOST.search(raw) or _SOFTWARE_WORD.search(raw):
        return TargetType.SOFTWARE_DATA_WEB
    if _UNPUBLISHED.search(raw):
        return TargetType.UNPUBLISHED
    if _REPORT.search(raw) and not _REPORT_JOURNAL.search(raw):
        return TargetType.REPORT
    if _CONFERENCE.search(raw) and not _PROCEEDINGS_JOURNAL.search(raw):
        return TargetType.CONFERENCE
    if _BOOK.search(raw) and not has_volume_page:
        return TargetType.BOOK_CHAPTER
    if _ARXIV_WORD.search(raw) and not has_volume_page:
        return TargetType.ARXIV_PREPRINT
    if _JOURNAL.search(bare) and (
        has_volume_page or len(bare) < MAX_PLAIN_JOURNAL_CHARS
    ):
        return TargetType.JOURNAL
    if has_volume_page:
        return TargetType.JOURNAL
    if _ARXIV_WORD.search(raw) or _has_arxiv_id(raw):
        return TargetType.ARXIV_PREPRINT
    if _BOOK.search(raw):
        return TargetType.BOOK_CHAPTER
    if _URL.search(raw) or _WEB_WORD.search(raw):
        return TargetType.SOFTWARE_DATA_WEB
    return TargetType.NO_VENUE


def classify_entry(raw: str) -> RuleLabel:
    """Return the three rule-based labels of one raw reference string."""
    return RuleLabel(
        form=classify_form(raw),
        identifier=classify_identifier(raw),
        target=classify_target(raw),
    )


# ---------------------------------------------------------------- model labels

_LABEL_PROMPT = (
    "You classify one bibliography entry of a scientific paper by the kind of "
    'work it cites. Answer with a JSON object {"type": <class>} where <class> '
    "is exactly one of: "
    + ", ".join(t.value for t in TargetType)
    + ". Use journal for a journal article, conference for a conference or "
    "workshop paper, arxiv_preprint for a preprint that the entry gives only "
    "as an arXiv or e-print reference, book_chapter for a book or a chapter in "
    "a book, thesis for a doctoral, master or habilitation thesis, report for a "
    "technical report or white paper, software_data_web for software, a data "
    "set or a web page, unpublished for work in preparation or a private "
    "communication, and no_venue if the entry names no venue at all."
)


def build_type_request(model: str, raw: str) -> dict[str, object]:
    """Build the request body that asks for the target type of ``raw``.

    The layout is that of the extraction request (model, temperature, JSON
    reply, system and user message), so a caching client can key the answer
    by the body.
    """
    return {
        "model": model,
        "temperature": LABEL_TEMPERATURE,
        "disable_fallbacks": True,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": _LABEL_PROMPT},
            {"role": "user", "content": raw},
        ],
    }


def parse_type_answer(answer: ExtractionAnswer) -> TargetType:
    """Read the target type out of a language-model answer.

    Raises
    ------
    MalformedExtractionError:
        If the text is not a JSON object with a ``type`` key whose value is
        one of the ``TargetType`` values.
    """
    try:
        data = json.loads(answer.text)
    except json.JSONDecodeError as error:
        raise MalformedExtractionError("the type answer is not JSON") from error
    if not isinstance(data, dict):
        raise MalformedExtractionError("the type answer is not a JSON object")
    value = data.get(ANSWER_KEY)
    if isinstance(value, str) and value in TargetType:
        return TargetType(value)
    raise MalformedExtractionError(f"the type answer has an unknown class {value!r}")


def label_with_llm(client: ExtractionClient, model: str, raw: str) -> TargetType:
    """Ask the language model for the target type of ``raw``.

    Raises
    ------
    MalformedExtractionError:
        If the answer cannot be read (see ``parse_type_answer``).
    PermanentItemError, TransientItemError:
        As raised by the client, for example on a cache miss in cache-only
        mode.
    """
    return parse_type_answer(client.complete(build_type_request(model, raw)))
