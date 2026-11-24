"""Module-level constants of core, storage and integration, in one place.

The constants are grouped by topic. Each has a comment that says what it is
for, so that a value can be changed here without reading its users first.
"""

import re

# --- URLs and identifiers -----------------------------------------------------
# Prefixes of the OpenAlex, PubMed and DOI links that the pipeline reads and writes.

# The prefix of an OpenAlex work URL, which is removed to get the short id and
# put back when links are exported.
OPENALEX_URL_PREFIX = "https://openalex.org/"

# The prefix of a SemOpenAlex work URL, put in front of the short work id when
# links are exported.
SEMOPENALEX_URL_PREFIX = "https://semopenalex.org/work/"

# The prefix of a PubMed URL, put in front of the bare PubMed id when links are
# exported; unarXive stores the OpenAlex form,
# ``https://pubmed.ncbi.nlm.nih.gov/<digits>``.
PUBMED_URL_PREFIX = "https://pubmed.ncbi.nlm.nih.gov/"

# The prefix of a PubMed Central URL, put in front of the bare PMC id
# (``PMC123``) when links are exported; unarXive stores the OpenAlex form.
PMC_URL_PREFIX = "https://www.ncbi.nlm.nih.gov/pmc/articles/"

# Matches the resolver prefix of a DOI written as a URL, in either scheme and
# in any letter case, so that it can be removed to leave the bare DOI.
DOI_URL_PREFIX = re.compile(r"^https?://doi\.org/", re.IGNORECASE)

# --- Configuration and files --------------------------------------------------
# Config keys, file suffixes and the hashing of corpus files.

# The config keys that only Snakemake uses; ``load_config`` ignores them.
SNAKEMAKE_PATH_KEYS = (
    "in_dir",
    "out_dir",
    "openalex",
    "index_cache_dir",
    "index_threads",
)

# File name suffixes of the chunk files of an OpenAlex directory.
OPENALEX_CHUNK_SUFFIXES = (".jsonl", ".jsonl.gz")

# How many bytes of an OpenAlex file are read at a time when hashing it.
HASH_CHUNK_BYTES = 1 << 20

# Length of a SHA-256 hex digest, the corpus hash.
HASH_HEX_LENGTH = 64

# The name of the file inside the index directory that holds the stamp, that
# is the hash of the corpus the index was built from.
CORPUS_HASH_FILE = "corpus_hash.txt"

# --- Index layout -------------------------------------------------------------
# Field names, schema tag and build settings of the Tantivy index.

# The stored field that holds the whole work as JSON, so that a hit gives back
# exactly the work that was indexed. It is not searchable.
RECORD_FIELD = "record"

# The folded title that the retrieval query searches It is the
# title as ``tokenise`` splits it, joined by spaces and indexed with the
# whitespace tokenizer, as the earlier pipeline indexed its titles, so that
# scores are the same.
TITLE_TOKENS_FIELD = "title_tokens"

# The name of the file that describes the index schema for other tools.
SCHEMA_FILE = "schema.json"

# The name of Tantivy's analyzer that keeps a value as one whole token, used
# for the identifier fields.
RAW_ANALYZER = "raw"

# The name of Tantivy's analyzer that splits at whitespace only, used for the
# folded title field.
WHITESPACE_ANALYZER = "whitespace"

# The name of the key in the stamp file that holds the corpus hash.
HASH_KEY = "corpus_hash"

# The name of the key in the stamp file that holds the schema tag.
TAG_KEY = "schema_tag"

# Identifies the layout and the normalisation of the index (fields, text
# analysis, lower-cased DOI). Change it whenever one of them changes, so that
# an index built with the old layout is refused by ``load_index``.
SCHEMA_TAG = (
    "v4: stamp keyed by corpus_hash; title+authors+venue default analysis; "
    "doi and arxiv id lower-cased; title_tokens whitespace over tokenise(); "
    "metadata fields author_surnames, venue_tokens, year, present_fields; "
    "v5: raw title_key field holding normalise_title(title), for exact lookup; "
    "v6: raw bibliographic fields volume, first_page, last_page, issn_l; "
    "v7: no author_surnames, venue_tokens, present_fields, title, authors, venue"
)

# Part of the key of the index cache (``storage.index_cache``) next to the
# corpus hash, ``SCHEMA_TAG`` and the Tantivy version of the Rust builder.
# Raise it whenever a change of ``tools/index-builder/src`` (or of the way the
# document chunks are written) can change the index, so that cached indexes of
# the old builder are no longer found and a new one is built.
BUILDER_VERSION = "1"

# The heap of the Rust index writer per indexing thread, in bytes. A thread
# writes a new segment whenever its share of the heap is full, so a small heap
# gives many small segments and much merging. Tantivy needs less than 4 GiB per
# thread. The heap does not change the index, so it is not part of the cache key.
INDEX_HEAP_BYTES_PER_THREAD = 1 << 30

# The gzip level of the index document chunks. They are read once by the
# builder and then deleted, so fast writing matters more than a small file.
# The level does not change the index, so it is not part of the cache key.
INDEX_DOCS_GZIP_LEVEL = 1

# The name prefix of the directory that holds the index document chunks while
# an index is built. The cache key follows it, so that an interrupted build of
# the same index finds and reuses the chunks that were already written.
INDEX_DOCS_DIR_PREFIX = ".index-docs-"

# The suffix of the temporary files that ``open_atomic_text`` writes. Such a
# file left behind by a killed process is removed when the build resumes.
ATOMIC_TEMP_SUFFIX = ".tmp"

# The raw (untokenised) field that holds ``normalise_title(work.title)``,
# so that retrieval can find every work whose normalised title equals the
# one of a citation, as in the unarXive database lookup. A work whose normalised
# title is empty has no value in it.
TITLE_KEY_FIELD = "title_key"

# How many works with one title key ``find_by_title_key`` returns at
# most. More works with an identical normalised title do not occur in
# practice (the commonest titles have a few dozen); the cap only bounds the
# damage of a degenerate title such as "introduction", and the lookup warns
# when it cuts.
MAX_TITLE_KEY_HITS = 1000

# The score of every candidate of the exact-title retrieval variant
# (``RetrievalMode.EXACT_TITLE``). The variant has no text ranking: every
# candidate is an equal-title match, so they share this one constant score
# (the tie rule then keeps them all, in numeric work-id order).
EXACT_TITLE_SCORE = 1.0

# How many works with one volume and first page ``find_by_biblio`` returns at
# most. A volume and page identify one article in a journal, but the lookup has
# no journal, so a few works of other journals share the pair; the cap only
# bounds the damage of a degenerate pair, and the lookup warns when it cuts.
MAX_BIBLIO_HITS = 1000

# The score of every candidate of the bibliographic lookup
# (``RetrievalMode.BIBLIO``). The lookup has no text ranking: every candidate
# agrees in volume, first page and first author, so they share this one score.
BIBLIO_SCORE = 1.0

# Folded words that may trail an author name but are not its surname: the
# "et al." of a shortened author list and the generational suffixes. The
# bibliographic lookup removes them from the end of a name before it takes the
# surname, so that "P. Kurpiers et al." and "J. Smith Jr." give the surname.
AUTHOR_TRAILING_ET_AL = ("et", "al")
AUTHOR_NAME_SUFFIXES = frozenset({"jr", "sr", "ii", "iii", "iv"})

# A name without a comma that ends in a block of two or three capital letters,
# such as "Smith JA", may be written surname first with run-together initials.
# For such a name the first word is also read as a possible surname, but only
# if it is shaped like one: a capitalised word of at least this many letters.
# Shorter words ("Wei LIU") are given names written before an all-capitals
# surname, so for them the surname-first reading would be wrong.
INITIALS_BLOCK = re.compile(r"[A-Z]{2,3}")
SURNAME_FIRST_MIN_LETTERS = 4

# The publication year as an indexed integer, so that the biblio lookup can ask
# for a range. Works without a year have no value in this field.
YEAR_FIELD = "year"

# The memory in bytes that the Tantivy index writer may use while building.
WRITER_HEAP_BYTES = 256_000_000

# --- Retrieval ----------------------------------------------------------------
# Tie handling and query limits of candidate retrieval.

# Two scores whose relative gap is at most this are tied. Tantivy sums f32
# scores in an order that differs in the last bits for identical titles, so
# exact equality would let that noise decide (as in the unarXive code).
TIE_TOLERANCE = 1e-5

# How many works with one DOI or arXiv id ``find_by_identifier`` looks at when
# it picks the smallest work id. More duplicates than this do not occur.
MAX_IDENTIFIER_DUPLICATES = 1000

# Matches a run of characters that are not letters or digits, which
# ``tokenise`` replaces by a space.
NON_WORD = re.compile(r"\W+")

# The names of the Greek letters, for ``fold_text``: a lone letter in a maths
# title and its spelled-out name are the same word. ``ς`` is casefolded to ``σ``
# before the lookup.
GREEK_LETTER_NAMES = {
    "α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon",
    "ζ": "zeta", "η": "eta", "θ": "theta", "ι": "iota", "κ": "kappa",
    "λ": "lambda", "μ": "mu", "ν": "nu", "ξ": "xi", "ο": "omicron",
    "π": "pi", "ρ": "rho", "ς": "sigma", "σ": "sigma", "τ": "tau",
    "υ": "upsilon", "φ": "phi", "χ": "chi", "ψ": "psi", "ω": "omega",
}

# The biblio lookup accepts a work whose year differs from the cited year by
# at most this many years, because a work is often dated one year before or
# after its printed citation (preprint versus journal year).
YEAR_TOLERANCE = 1

# Tie expansion fetches at most this multiple of ``top_k`` hits.
MAX_TIE_EXPANSION = 10

# Each round of tie expansion asks for this many times as many hits as the
# round before, up to the cap of ``MAX_TIE_EXPANSION``.
TIE_EXPANSION_GROWTH = 2

# --- Extraction ---------------------------------------------------------------
# The LLM extraction: prompt, request limits, retries and title checks.

# The name of the environment variable that holds the API key.
API_KEY_ENV = "SCADS_API_KEY"

# Part of the cache key; the first dev207 answers came from this prompt.
# ``ExtractParams.prompt_version`` must equal it and extraction raises
# ``ConfigError`` otherwise, because the prompt is code and not a setting.
PROMPT_VERSION = 1

# The sampling temperature of every request; it is part of the request body.
TEMPERATURE = 0.0

# The system prompt of the extraction. Changing one character
# changes every cache key, so change it only together with ``PROMPT_VERSION``.
PROMPT = (
    "You extract fields from one bibliography entry. Answer with a single "
    'JSON object with exactly the keys "title", "authors", "venue" and '
    '"year". "title" is the title of the cited work (not the journal), '
    '"authors" a list of author names as written, "venue" the journal, '
    'book or conference, and "year" an integer. Use null (or an empty '
    "list for authors) for anything the entry does not contain. Do not "
    "guess and do not add keys."
)

# The exact key set of a valid answer object.
RESULT_KEYS = frozenset({"title", "authors", "venue", "year"})

# Titles that only say "no title", compared after ``tokenise`` (the
# ``fold_text`` form, split on non-word characters) and
# joining the tokens with one space, so ``"N/A"`` becomes ``"n a"``.
PLACEHOLDER_TITLES = frozenset(
    {"not provided", "n a", "unknown", "none", "untitled", "not available", "null"}
)

# A short title containing one of these words is taken to be a journal.
JOURNAL_WORDS = frozenset(
    {"journal", "letters", "proceedings", "transactions", "annals"}
)

# The longest title, counted in whitespace-separated words (commas count as
# spaces), that is taken to be a journal name if it holds a journal word.
MAX_JOURNAL_NAME_WORDS = 5

# A word like ``Phys.`` or ``Rev.``; it is matched against a whole token.
ABBREVIATION = re.compile(r"[A-Z][a-z]{0,6}\.")

# A single capital letter such as the ``A`` in ``Phys. Rev. A``.
CAPITAL = re.compile(r"[A-Z]")

# Words that join author names in an author list ("A. Smith and B. Jones",
# "Smith et al."). A title whose other tokens are all tokens of the extracted
# authors is taken to be the author list. The words are compared after
# ``tokenise``.
TITLE_FILLER_TOKENS = frozenset({"and", "et", "al"})

# The follow-up message of the corrective request, one per title problem
# (keyed by the value of ``TitleProblem``). ``{title}`` is replaced by the
# implausible title. The text is part of the corrective request body and so
# of its cache key; changing it makes every corrective request new.
TITLE_CORRECTIONS = {
    "author_list": (
        'The title you gave, "{title}", is the list of authors, not the title '
        "of the cited work. Answer again with a single JSON object with the "
        "same keys. If the entry does not contain the title of the cited work, "
        "use null for the title."
    ),
    "venue_numbers": (
        'The title you gave, "{title}", is the venue with its volume or page '
        "numbers, not the title of the cited work. Answer again with a single "
        "JSON object with the same keys. If the entry does not contain the "
        "title of the cited work, use null for the title."
    ),
}

# How long the SDK client waits for the service before it gives up.
REQUEST_TIMEOUT_SECONDS = 120.0

# How often the client repeats a request that failed in a transient way (status
# 408, 409, 429, 5xx, connection trouble, timeouts), so a request is sent at
# most ``MAX_RETRIES + 1`` times. The client does the waiting itself, not the
# SDK, with exponential backoff and jitter; a ``Retry-After`` header wins.
MAX_RETRIES = 8

# The wait before the first retry; it doubles with every further retry.
RETRY_BASE_DELAY_SECONDS = 2.0

# The longest single wait, also the cap on a ``Retry-After`` value.
RETRY_MAX_DELAY_SECONDS = 60.0

# The most time one request may spend waiting between its attempts. A retry
# whose wait would exceed this budget is not made; the failure is returned.
RETRY_MAX_TOTAL_WAIT_SECONDS = 300.0

# How often extraction asks the model for one request body in total when the
# fresh answer fails the answer check (a malformed, truncated or empty answer).
# The repeated request is identical to the first one; it helps only when the
# service does not answer the same way twice. An answer that fails every
# attempt becomes an ERROR row and is not cached, so a later run asks again.
MAX_ANSWER_ATTEMPTS = 3

# --- Baseline extractor (GROBID) ----------------------------------------------
# The first-year pattern and the timeout of the GROBID baseline.

# The first four-digit year of a GROBID date, and the seconds to wait for a
# GROBID server's reply to one reference.
GROBID_YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
GROBID_TIMEOUT_SECONDS = 60

# --- Identifier resolution ----------------------------------------------------
# Patterns that find and clean DOIs and arXiv ids in a reference string.

# The patterns are those of the unarXive code. A DOI
# ends before a comma or semicolon and does not end in a dot, a bracket or a
# parenthesis. A hit is trusted if the identifier names exactly one work.
DOI_HINT = re.compile(r"\b10\.\d{4,9}/[^\s,;]*[^\s,;.)\]]")

# Matches an arXiv id inside a reference string: a new-style number
# (YYMM.NNNN[N]) or an old-style one (archive/NNNNNNN), with an optional
# version.
ARXIV_HINT = re.compile(
    r"(?<![\w./-])(?:[a-z]+(?:-[a-z]+)*/\d{7}|\d{2}(?:0[1-9]|1[0-2])\.\d{4,5})"
    r"(?:v\d+)?(?!\d)",
    re.IGNORECASE,
)

# Matches the resolver prefix of a DOI (URL forms or ``doi:``), which is
# removed to leave the bare DOI.
DOI_PREFIX = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:)", re.IGNORECASE)

# Matches the prefix of an arXiv id (``arxiv:`` or an abs or pdf URL), which
# is removed to leave the bare id.
ARXIV_PREFIX = re.compile(
    r"^(?:arxiv:|https?://arxiv\.org/(?:abs|pdf)/)", re.IGNORECASE
)

# Matches an optional version and ``.pdf`` at the end of an arXiv id, which
# are removed to leave the id without them.
ARXIV_SUFFIX = re.compile(r"(?:v\d+)?(?:\.pdf)?$", re.IGNORECASE)

# --- Matching -----------------------------------------------------------------
# Rules that tell a preprint from a published work.

# A DOI that starts with this prefix (compared in lower case) is an arXiv
# DOI, so the work is a preprint.
ARXIV_DOI_PREFIX = "10.48550/"

# An arXiv DOI is this prefix followed by the arXiv id (lower case).
ARXIV_DOI_ID_PREFIX = ARXIV_DOI_PREFIX + "arxiv."

# A work whose venue contains this word (compared in lower case) is an
# arXiv work, so it is a preprint.
ARXIV_VENUE_WORD = "arxiv"

# Whether the retrieval step also writes the candidate lists
# (``retrievals.jsonl``) for the recall evaluations; off by default.
DEFAULT_KEEP_TOP_K = False

# --- OpenAlex data download ---------------------------------------------------
# Settings of the OpenAlex download and projection tools.

# The first bytes of every gzip stream; they tell gzip from plain text.
GZIP_MAGIC = b"\x1f\x8b"

# After how many projected works the projection prints a progress line.
PROJECTION_PROGRESS_EVERY = 1_000_000

# The https host of the OpenAlex open data bucket. The manifest names its parts
# with ``s3://openalex/`` URLs, which are mapped to this host.
OPENALEX_S3_PREFIX = "s3://openalex/"
OPENALEX_HTTPS_PREFIX = "https://openalex.s3.amazonaws.com/"

# The manifest of the works part files of the OpenAlex data.
OPENALEX_WORKS_MANIFEST_URL = (
    "https://openalex.s3.amazonaws.com/data/jsonl/works/manifest.json"
)

# Matches a manifest part URL; the groups are the ``updated_date`` and the
# part name, which together name the chunk file.
OPENALEX_PART_URL = re.compile(r"/updated_date=([^/]+)/(part_\d+)\.gz$")

# How often a part is tried before it counts as failed, and the pause before
# the first retry in seconds (it doubles with every further retry).
FETCH_ATTEMPTS = 4
FETCH_BACKOFF_SECONDS = 5.0

# The default number of download processes of ``FetchOpenAlex``. One process
# decompresses and projects about 10 to 15 MB/s of compressed data, so twelve
# of them keep up with a 1 Gbit/s link (about 110 MB/s).
FETCH_DEFAULT_WORKERS = 12

# The seconds between two throughput lines of ``FetchOpenAlex``.
FETCH_LOG_SECONDS = 30.0

# The seconds after which a stalled connection to the bucket is given up.
FETCH_TIMEOUT_SECONDS = 120

# File name of a downloaded chunk; the manifest copy is
# ``manifest_<date>.json`` in the same directory.
FETCH_CHUNK_SUFFIX = ".jsonl.gz"
# Name of the file inside a ``.partial`` directory that records which manifest
# (release date and hash of the part list) the chunks belong to.
FETCH_IDENTITY_NAME = ".manifest_identity.json"
# Suffixes of a single-file `openalex` value, which the fetch cannot create.
FETCH_FILE_SUFFIXES = (".jsonl", ".gz")

# --- Evaluation ---------------------------------------------------------------
# Shared statistics of the evaluation tools.

# The two-sided 95 percent quantile of the standard normal distribution, used
# for every Wilson score interval of the evaluation tools.
WILSON_Z = 1.959963984540054

# The cutoffs k of the recall at k; ``None`` stands for every rank, including
# the tied works behind the last place of the retrieval.
RECALL_CUTOFFS: tuple[int | None, ...] = (1, 5, 10, 20, 50, None)

# --- Legacy records -----------------------------------------------------------
# Values that only older run records contain.

# The decision status that older runs wrote for an entry that was not linked
# for lack of a title or evidence. It was merged into ``no_match`` on
# 2026-10-18; readers map it to NO_MATCH, and nothing writes it any more.
LEGACY_ABSTAIN_STATUS = "abstain"

# --- Paper sampling -----------------------------------------------------------
# Split share and key purposes of the paper sampler.

# The share of the sampled papers that goes to the development split; the
# rest forms the test split. It is fixed before any run is scored.
SAMPLE_DEV_SHARE = 0.3

# The purposes that keep the keyed random choices of the paper sampler
# independent: one decides the split of a paper, the other orders the papers
# within a split.
SAMPLE_PURPOSE_SPLIT = "split"
SAMPLE_PURPOSE_SAMPLE = "sample"

# --- Citation types -----------------------------------------------------------
# Labelling, thresholds and title detection of the citation-type tools.

# The temperature of the labelling request; the answers must be repeatable.
LABEL_TEMPERATURE = 0.0
# The confidence level of the percentile intervals, as the two tail masses.
LOWER_QUANTILE = 0.025
UPPER_QUANTILE = 0.975
# The label that stands for a paper without a discipline in its metadata.
UNKNOWN_DISCIPLINE = "Unknown"
# The stratum name used when the whole sample is one stratum.
SINGLE_STRATUM = "all"
# The key of the answer object that holds the type.
ANSWER_KEY = "type"
# A body fragment needs at least this many words of running text.
MIN_BODY_WORDS = 3
# A reference string with this many segments that carry a year is a merged one.
MIN_MERGED_SEGMENTS = 2
# A raw string longer than this is not a plain journal citation.
MAX_PLAIN_JOURNAL_CHARS = 200
# Title detection: a word counts as content from this many characters on.
MIN_CONTENT_WORD_CHARS = 3
# A run of words needs at least this many content words that are not venue
# words before it can be a title.
MIN_FREE_TITLE_WORDS = 2
# A run with this many such words is a title even without lowercase words.
ENOUGH_FREE_TITLE_WORDS = 3
# A run with this many lowercase content words is a title.
MIN_LOWER_TITLE_WORDS = 2
# A run that mentions a preprint server is not a title if it is this short.
SHORT_PREPRINT_RUN_WORDS = 5
# --- Interval and strata evaluation -------------------------------------------
# Confidence intervals, strata defaults and era bins of the silver evaluation.

# A class with fewer entries than this gets a point value but no interval.
MIN_ENTRIES_FOR_INTERVAL = 20
# The defaults of the per-class evaluation of a silver set.
STRATA_SEED = 42
STRATA_RESAMPLES = 2000
# The largest difference in percentage points between set and real share.
STRATA_TOLERANCE_PP = 5.0
# The stratum of the natural negatives, and the axis of the real class shares.
STRATA_NEGATIVE_CLASS = "N2"
STRATA_CLASS_AXIS = "rule_target"
# The era bins of the headline of a silver evaluation, as name, first and last
# year of the citing paper; ``None`` as the last year leaves the bin open. The
# standardised headline weights the accuracy of each bin with the real share
# of the references of that bin.
HEADLINE_ERA_BINS: tuple[tuple[str, int, int | None], ...] = (
    ("2000-2014", 2000, 2014),
    ("2015-2022", 2015, 2022),
    ("2023+", 2023, None),
)
# The same-title lenient scoring of EvaluateStrata: titles count as the same
# from this difflib similarity ratio of their normalised forms.
LENIENT_TITLE_RATIO = 0.8
# --- Duplicate-aware scoring --------------------------------------------------
# Rules that group duplicate works (tools/dataset/BuildDuplicateClasses.py).

# Duplicate-aware scoring (tools/dataset/BuildDuplicateClasses.py): another index
# work counts as a duplicate of a gold work if it has the same normalised title
# and the same first-author surname; editions are versions of the work, so the
# year may differ by any amount. A number here would limit the years apart (the
# tool's --window option does the same).
DUPLICATE_YEAR_WINDOW: int | None = None
# Guards against generic titles ("Introduction", "Preface"): a gold work gets no
# duplicate class if its normalised title has fewer than this many content words
# (words that are not in DUPLICATE_STOPWORDS), or if its class would have more
# than DUPLICATE_MAX_CLASS_SIZE members.
DUPLICATE_MIN_TITLE_WORDS = 3
DUPLICATE_MAX_CLASS_SIZE = 10
DUPLICATE_STOPWORDS = frozenset(
    {"a", "an", "the", "of", "and", "in", "on", "for", "to", "with", "by"}
)
# --- Hand stratum -------------------------------------------------------------
# The judged hand stratum of the gold sample (tools/dataset/HandStratum.py).

# The judged hand stratum (tools/dataset/HandStratum.py): the rule flags that
# make a reference eligible, in priority order. An entry counts for the first
# flag that applies to it. The quotas below are the share of entries per flag
# in a sheet of about 300 entries; a flag with too few candidates yields fewer.
HAND_FLAG_NEGATIVE_CUE = "negative_cue"
HAND_FLAG_THESIS = "thesis"
HAND_FLAG_REPORT = "report"
HAND_FLAG_BOOK_CHAPTER = "book_chapter"
HAND_FLAG_WEB = "web"
HAND_FLAG_OLD_STYLE = "old_style"
HAND_FLAG_QUOTAS = (
    (HAND_FLAG_NEGATIVE_CUE, 60),
    (HAND_FLAG_THESIS, 30),
    (HAND_FLAG_REPORT, 30),
    (HAND_FLAG_BOOK_CHAPTER, 50),
    (HAND_FLAG_WEB, 30),
    (HAND_FLAG_OLD_STYLE, 100),
)
# At most this many entries of one paper go on the sheet, because the entries
# of one paper share a citation style.
HAND_MAX_PER_PAPER = 3
# The year bins of the per-era quotas of the hand stratum, as name, first and
# last year of the citing paper. With ``--era-quotas`` the quota of every flag
# is split equally across the bins (the remainder goes to the first bins); a
# bin with too few candidates yields all it has, and the rest is not moved to
# another bin. Papers outside every bin are not selected.
HAND_ERA_BINS: tuple[tuple[str, int, int], ...] = (
    ("2000-2009", 2000, 2009),
    ("2010-2022", 2010, 2022),
    ("2023-2024", 2023, 2024),
)
# The key purposes of the hand stratum are this prefix plus a flag, and the
# purpose that orders the items of the sheet.
HAND_PURPOSE_PREFIX = "hand-"
HAND_PURPOSE_SHEET = "hand-sheet"
# The number of judges, and the two verdicts that are not a work id.
HAND_JUDGE_COUNT = 3
HAND_VERDICT_ABSENT = "ABSENT"
HAND_VERDICT_UNSURE = "UNSURE"

# --- Synthetic stress set -----------------------------------------------------
# Service limits and venue abbreviation of the synthetic stress set.

# The seconds between two requests to the same service, so that the tool stays
# polite, and the seconds after which a request is given up.
SYNTH_REQUEST_INTERVAL_SECONDS = 0.2
SYNTH_REQUEST_TIMEOUT_SECONDS = 60
# How often a request is tried before it counts as failed, and the pause before
# the first retry in seconds (it doubles with every further retry).
SYNTH_REQUEST_ATTEMPTS = 4
SYNTH_RETRY_PAUSE_SECONDS = 2.0
# How many entries form one synthetic citing paper, and the paper prefix.
SYNTH_ENTRIES_PER_PAPER = 10
SYNTH_PAPER_PREFIX = "synth"
# The words of an ISO 4 style venue abbreviation, and the words it drops.
SYNTH_VENUE_ABBREVIATIONS = {
    "journal": "J.",
    "physical": "Phys.",
    "review": "Rev.",
    "letters": "Lett.",
    "international": "Int.",
    "conference": "Conf.",
    "proceedings": "Proc.",
    "transactions": "Trans.",
    "applied": "Appl.",
    "society": "Soc.",
    "science": "Sci.",
    "sciences": "Sci.",
    "research": "Res.",
    "mathematical": "Math.",
    "mathematics": "Math.",
    "chemical": "Chem.",
    "chemistry": "Chem.",
    "engineering": "Eng.",
    "technology": "Technol.",
    "national": "Natl.",
    "academy": "Acad.",
    "american": "Am.",
    "european": "Eur.",
    "annual": "Annu.",
    "quarterly": "Q.",
    "computer": "Comput.",
    "computing": "Comput.",
    "information": "Inf.",
    "communications": "Commun.",
    "symposium": "Symp.",
    "advances": "Adv.",
    "astrophysical": "Astrophys.",
    "astronomy": "Astron.",
    "biology": "Biol.",
    "medicine": "Med.",
    "materials": "Mater.",
    "nuclear": "Nucl.",
    "modern": "Mod.",
    "theoretical": "Theor.",
    "experimental": "Exp.",
    "statistical": "Stat.",
    "analysis": "Anal.",
}
SYNTH_VENUE_DROPPED_WORDS = frozenset({"of", "the", "and", "for", "in", "on", "a"})
# A venue name that lists alternatives gives its first one.
SYNTH_VENUE_ALTERNATIVE_SEPARATOR = "/"
# A venue name of fewer words than this is never abbreviated.
SYNTH_VENUE_MIN_WORDS = 2
# Only a word of more letters than this is cut short in a venue name.
SYNTH_VENUE_CUT_AFTER_LETTERS = 5
# A cut word keeps this many letters, then a full stop.
SYNTH_VENUE_KEPT_LETTERS = 4

# --- Silver set (tools/dataset/BuildSilverSet.py) -----------------------------
# Strata, sources, residue patterns and reject reasons of the silver set.

SILVER_MANIFEST_NAME = "manifest.json"
SILVER_DEFAULT_SEED = 42
SILVER_DEFAULT_PER_STRATUM = 25

# The purpose of the keyed hash that orders the entries of one stratum.
SILVER_PURPOSE_QUOTA = "quota"

# The parts of a stratum name are joined with this text.
SILVER_STRATUM_SEPARATOR = "|"

# The era axis of the classification shares and of the silver set. A citing
# paper of SILVER_ERA_LAST_EARLY_YEAR or earlier is in the early era, a later
# one in the recent era. The names are the values written to the outputs.
SILVER_ERA_LAST_EARLY_YEAR = 2022
SILVER_ERA_EARLY = "<=2022"
SILVER_ERA_RECENT = ">=2023"


# The names of the places an identifier of an entry can come from, in the
# order in which ``resolve_ids`` trusts them.
SILVER_SOURCE_CONTAINED_DOI = "contained_doi"
SILVER_SOURCE_CONTAINED_ARXIV = "contained_arxiv"
SILVER_SOURCE_RAW_DOI = "raw_doi"
SILVER_SOURCE_RAW_ARXIV = "raw_arxiv"

# The residue that must not be left in a masked string. Each name is
# reported in the manifest. The patterns are searched case-insensitively.
SILVER_ARXIV_ARCHIVES = (
    r"astro-ph|cond-mat|gr-qc|hep-(?:ex|lat|ph|th)|math-ph|nlin|nucl-(?:ex|th)"
    r"|physics|quant-ph|math|cs|stat|q-bio|q-fin|eess|econ"
)
SILVER_RESIDUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("arxiv_colon", re.compile(r"arxiv\s*(?:\.org)?\s*:", re.IGNORECASE)),
    ("doi_colon", re.compile(r"\bdoi\s*:", re.IGNORECASE)),
    ("eprint", re.compile(r"\be-?prints?\b", re.IGNORECASE)),
    (
        "category_tag",
        re.compile(rf"\[(?:{SILVER_ARXIV_ARCHIVES})(?:\.[A-Za-z-]+)?\]", re.IGNORECASE),
    ),
    # The words that a reference style leaves where the DOI and the URL were.
    ("doi_url_words", re.compile(r"\bDOI\.\s*URL\b\.?", re.IGNORECASE)),
    # A DOI that a stray space broke after the slash; resolve_ids cannot match it.
    ("broken_doi", re.compile(r"\b10\.\d{4,9}/\s+[^\s,;]*[^\s,;.)\]]")),
    # A retraction note whose DOI was cut, leaving "retraction in/. 2021.12505".
    (
        "retraction_note",
        re.compile(r"\bretraction\s+in\s*/\.?(?:\s*\d[\d.]*\d)?", re.IGNORECASE),
    ),
    ("doi_pattern", DOI_HINT),
    ("arxiv_pattern", ARXIV_HINT),
)
SILVER_DANGLING_BRACKET = "dangling_bracket"

# The cues of a work that is probably absent from OpenAlex: in preparation,
# submitted, unpublished or a private communication. A URL, software or a thesis
# is no cue, because OpenAlex holds such works. Absence is never verified by
# the cue alone; the judges' ABSENT verdicts verify it.
SILVER_VERIFICATION_AXIS = "verification"
SILVER_UNVERIFIED = "unverified"
SILVER_JUDGED = "judged"
SILVER_NEGATIVE_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "in_preparation",
        re.compile(
            r"in preparation|in prep\.|to be published|forthcoming|unpublished"
            r"|submitted to|to appear",
            re.IGNORECASE,
        ),
    ),
    (
        "private_communication",
        re.compile(
            r"private communication|personal communication|priv\. comm",
            re.IGNORECASE,
        ),
    ),
)

# The reasons for which an entry is left out, as written in the manifest.
SILVER_REJECT_AMBIGUOUS_LABEL = "ambiguous_label"
SILVER_REJECT_LABEL_NOT_IN_STRING = "label_not_in_string"
SILVER_REJECT_EMPTY_AFTER_MASKING = "empty_after_masking"
SILVER_REJECT_RESIDUE = "residue"
# An entry with a further DOI or arXiv id that the index does not hold, so the
# tool cannot check that it names the gold work.
SILVER_REJECT_IDS_UNRESOLVED = "ids_unresolved"
# An entry with a further DOI or arXiv id that names a record outside the
# version class of the gold work, so the entry names more than one work.
SILVER_REJECT_IDS_DIFFERENT_WORKS = "ids_different_works"
# A judge-verified negative that still shows identifier residue.
SILVER_REJECT_JUDGED_NEGATIVE_RESIDUE = "judged_negative_residue"

# --- Dataset tools: shared ----------------------------------------------------
# Settings that more than one dataset tool reads.

# The environment variable that names the index cache directory for
# tools/dataset/SearchOpenAlex.py, when no --index-dir is given.
INDEX_DIR_ENV = "CITEMATCH_INDEX_DIR"

# --- Donor string profiles (tools/dataset/FitStringProfiles.py) ---------------
# Cell sizes and text patterns of the donor string profiles.

# The only split whose entries may be donors; the test split is never read.
PROFILE_SPLIT = "dev"
# Only entries of these forms are donors; the others are counted and skipped.
PROFILE_DONOR_FORMS = ("titled", "titleless_journal")
# A cell of class, era and discipline with fewer donors than this falls back to
# class and era, and then to the class alone.
PROFILE_MIN_CELL_DONORS = 20
# The title counts as present when the matched words cover at least this share
# of the gold title words, and at least two words for titles of two or more.
PROFILE_TITLE_MIN_SHARE = 0.5
# Matched word runs of the title join into one title span if at most this many
# string words lie between them.
PROFILE_TITLE_MAX_GAP = 4
# Characters that, right after a gold title word, start a subtitle.
PROFILE_SUBTITLE_SEPARATORS = (":", " - ", " – ", " — ", ". ", "? ", "! ")
# A pair of differing words is a typo if both have at least this many
# characters and their edit distance is at most a third of the longer one.
PROFILE_TYPO_MIN_LETTERS = 3
# The placeholder by which unarXive replaces a formula in a reference string.
PROFILE_FORMULA_PATTERN = re.compile(r"\{\{formula:[0-9a-f-]+\}\}")
# LaTeX that the extraction of unarXive left in a reference string.
PROFILE_LATEX_PATTERN = re.compile(r"\\[A-Za-z]+|[\^_]\{|\$|\\[^A-Za-z\s]")
# The phrases that cut an author list short.
PROFILE_ET_AL_PATTERN = re.compile(r"\bet\.?\s*al\b|\band\s+others\b", re.IGNORECASE)
# What the masking of identifiers leaves behind in a masked string: the words
# that stood next to an identifier, and the punctuation of an emptied slot.
PROFILE_ARTEFACT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("arxiv_word", re.compile(r"\barxiv\b", re.IGNORECASE)),
    ("preprint_word", re.compile(r"\bpre-?print\b", re.IGNORECASE)),
    ("url_word", re.compile(r"\burl\b", re.IGNORECASE)),
    ("doi_word", re.compile(r"\bdoi\b", re.IGNORECASE)),
    (
        "archive_prefix",
        re.compile(rf"\b(?:{SILVER_ARXIV_ARCHIVES})\s*[:/]", re.IGNORECASE),
    ),
    (
        "available_at",
        re.compile(r"\bavailable\s+(?:at|online|from|on)\b", re.IGNORECASE),
    ),
    ("empty_slot", re.compile(r"[,;:]\s*,")),
    ("trailing_colon", re.compile(r":\s*$")),
)

# --- Robustness perturbations (tools/dataset/PerturbStrings.py) ---------------
# Rates, limits and restyle prompts of the string perturbations.

PERTURB_DEFAULT_SEED = 42
PERTURB_DEFAULT_ENTRIES = 300
# Every silver class keeps at least this many entries in the subsample (or all
# of them, if the class is smaller), so that a rare class is not lost.
PERTURB_MIN_PER_CLASS = 10
PERTURB_PURPOSE_SAMPLE = "perturb-sample"
PERTURB_BASE_VARIANT = "base"
PERTURB_MANIFEST_NAME = "manifest.json"
PERTURB_EXAMPLES_NAME = "examples.md"
PERTURB_EXAMPLES_PER_FAMILY = 3
# The separator of the bib key and the variant name in a perturbed entry id.
PERTURB_KEY_SEPARATOR = "~"
# Share of the title letters that a typo changes, for severity 1 and 2.
PERTURB_TYPO_RATES = (0.03, 0.08)
PERTURB_MIN_TITLE_WORDS_DROP = 5
# Severity 1 drops one title word; severity 2 drops this share of the words
# (at least two) and swaps this many pairs of neighbouring words.
PERTURB_DROP_SHARE = 0.25
PERTURB_DROP_SWAPS = 2
PERTURB_MIN_TITLE_WORDS_TRUNCATE = 6
# Share of the title words that a truncated title keeps, for severity 1 and 2.
PERTURB_TRUNCATE_KEEP = (0.7, 0.4)
# How far the year moves, for severity 1 and 2. The sign is drawn.
PERTURB_YEAR_SHIFTS = (1, 2)
PERTURB_MIN_SURNAME_LETTERS = 4
# Share of the characters that OCR-like noise touches, for severity 1 and 2;
# the severity is also the number of word-space edits (a merge and a split).
PERTURB_OCR_RATES = (0.02, 0.06)
PERTURB_OCR_CONFUSIONS = {
    "l": "1",
    "1": "l",
    "O": "0",
    "0": "O",
    "o": "0",
    "e": "c",
    "c": "e",
    "S": "5",
    "5": "S",
    "B": "8",
    "m": "rn",
    "w": "vv",
    "d": "cl",
}
# Wrong but plausible venues, for severity 2 of the venue family.
PERTURB_WRONG_VENUES = (
    "Phys. Rev. B",
    "J. Chem. Phys.",
    "Nature",
    "Science",
    "IEEE Trans. Inf. Theory",
    "Proc. Natl. Acad. Sci. USA",
    "Astrophys. J.",
    "Nucl. Phys. B",
    "J. Math. Phys.",
    "Appl. Phys. Lett.",
    "Commun. ACM",
    "J. Mach. Learn. Res.",
    "Phys. Lett. B",
    "Lecture Notes in Computer Science",
)
# The restyle family: the language model rewrites the string and adds no facts.
PERTURB_RESTYLE_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
PERTURB_RESTYLE_ANSWER_KEY = "reference"
PERTURB_RESTYLE_STYLES = ("APA", "IEEE", "Vancouver", "Harvard", "Chicago", "ACS")
PERTURB_RESTYLE_MAX_LENGTH_RATIO = 2.0
PERTURB_RESTYLE_MIN_LENGTH_RATIO = 0.3
_PERTURB_RESTYLE_RULES = (
    ' Answer with one JSON object {"reference": "<the rewritten reference>"}. '
    "Use only facts that are in the given reference: add no author, word, "
    "number, volume, page, year, venue or identifier that it does not contain. "
    "Keep the title wording."
)
PERTURB_RESTYLE_PROMPT_STYLE = (
    "Rewrite the given bibliographic reference in the {style} citation style."
    + _PERTURB_RESTYLE_RULES
)
PERTURB_RESTYLE_PROMPT_ABBREVIATE = (
    "Rewrite the given bibliographic reference with abbreviations: abbreviate "
    "the journal or venue name, reduce given names to initials, and write "
    "'et al.' for more than three authors." + _PERTURB_RESTYLE_RULES
)
# The model whose cached extraction answers locate the spans of a string.
PERTURB_EXTRACTION_MODEL = "google/gemma-4-26B-A4B-it"

# --- Identity buckets ---------------------------------------------------------
# The sidecar file of the same-version identity buckets.

# The identity buckets of the same-version rule carry a sidecar file next to
# them, named by the buckets file name plus this suffix. It holds the format
# name and the SHA-256 of the buckets and of their version groups, so that a
# scoring tool refuses these buckets without the matching version groups.
BUCKETS_META_SUFFIX = ".meta.json"
BUCKETS_FORMAT = "same-version-v1"

# --- Type sample of OpenAlex works --------------------------------------------
# Targets, API settings and field selection of the type sample.

# The User-Agent that every request of ``FetchTypeSample`` sends. It names the
# tool only; no contact address is sent anywhere.
TYPE_SAMPLE_USER_AGENT = "citematch-synthetic-sample"
# The works endpoint of the public OpenAlex API, and the environment variables
# that hold the optional OpenAlex key and the directory of the local index.
TYPE_SAMPLE_WORKS_URL = "https://api.openalex.org/works"
TYPE_SAMPLE_API_KEY_ENV = "OPENALEX_API_KEY"
TYPE_SAMPLE_INDEX_DIR_ENV = "CITEMATCH_INDEX_DIR"
# The seed of the first sampling round. Every further round adds one to it.
TYPE_SAMPLE_SEED = 42
# Each class is fetched at this multiple of its target. When fewer than the
# minimum multiple of the target are present in the local index, up to the
# given number of further rounds with new seeds are fetched.
TYPE_SAMPLE_OVERSAMPLE = 4
TYPE_SAMPLE_MIN_PRESENT_FACTOR = 2
TYPE_SAMPLE_EXTRA_ROUNDS = 3
# The number of works each class should finally contribute to the synthetic
# set, keyed by the name of the class.
TYPE_SAMPLE_TARGETS: dict[str, int] = {
    "journal": 1042,
    "conference": 180,
    "arxiv_preprint": 178,
    "book_chapter": 150,
    "thesis": 150,
    "report": 150,
    "software_data_web": 150,
}
# The OpenAlex work types of each class. The classes journal and conference
# share their types and differ by the type of the primary source.
TYPE_SAMPLE_WORK_TYPES: dict[str, tuple[str, ...]] = {
    "journal": ("article", "review", "letter"),
    "conference": ("article", "review", "letter"),
    "arxiv_preprint": ("preprint",),
    "book_chapter": ("book", "book-chapter"),
    "thesis": ("dissertation",),
    "report": ("report", "standard"),
    "software_data_web": ("dataset", "software"),
}
# The primary source type that a class requires, where it requires one.
TYPE_SAMPLE_SOURCE_TYPES: dict[str, str] = {
    "journal": "journal",
    "conference": "conference",
}
# The OpenAlex source id of arXiv and the DOI prefix that arXiv assigns. A
# preprint has a published twin when one of its locations is a journal or a
# conference, or when its DOI is not an arXiv DOI.
TYPE_SAMPLE_ARXIV_SOURCE_ID = "S4306400194"
TYPE_SAMPLE_ARXIV_DOI_PREFIX = "10.48550/arxiv."
TYPE_SAMPLE_TWIN_SOURCE_TYPES = ("journal", "conference")
# The number of silver gold works whose fields give the field mix, and the
# number of ids looked up per request.
TYPE_SAMPLE_FIELD_MIX_WORKS = 300
TYPE_SAMPLE_ID_BATCH = 50
# The page size of a sample request, and the largest sample OpenAlex accepts.
TYPE_SAMPLE_PER_PAGE = 200
TYPE_SAMPLE_MAX_SAMPLE = 10000
# The fields requested for every sampled work.
TYPE_SAMPLE_SELECT = (
    "id",
    "doi",
    "type",
    "cited_by_count",
    "primary_location",
    "locations",
    "primary_topic",
)
# The prefix of an OpenAlex field id, which the filter does not take.
TYPE_SAMPLE_FIELD_PREFIX = "https://openalex.org/fields/"

# --- Closeness of synthetic targets -------------------------------------------
# How near the neighbours of a synthetic target are (evaluation/closeness.py).

# Target selection of the synthetic set (tools/dataset/SampleSyntheticTargets.py
# with evaluation/closeness.py). The near neighbours of a target are the works
# with its exact title key plus the best BM25 hits for its title, of which there
# are this many.
CLOSENESS_BM25_LIMIT = 50
# Content words of a title are its folded words without these stopwords.
CLOSENESS_STOPWORDS = DUPLICATE_STOPWORDS
# Another record is a duplicate of a version of the target if their person
# author sets overlap by at least this share of the smaller set (or one set is
# unknown: empty, without a Latin letter, or only organisations), their years
# are at most this many years apart, and the content-word Jaccard of their
# titles is at least this value.
CLOSENESS_AUTHOR_OVERLAP = 0.8
CLOSENESS_DUPLICATE_YEAR_GAP = 3
CLOSENESS_DUPLICATE_TITLE_JACCARD = 0.9
# Without a known author set, two records count as duplicates only if both
# titles have at least this many content words, so generic titles such as
# "Introduction" do not join unrelated works.
CLOSENESS_UNKNOWN_AUTHOR_MIN_TITLE_WORDS = DUPLICATE_MIN_TITLE_WORDS
# An author name with one of these words names a collaboration or organisation.
# Its key is its folded words without the generic words, so "The ATLAS
# Collaboration" and "ATLAS collaboration" share the key.
CLOSENESS_ORGANISATION_WORDS = frozenset(
    {
        "collaboration",
        "collab",
        "consortium",
        "team",
        "group",
        "project",
        "survey",
        "organization",
        "organisation",
        "association",
        "institute",
        "society",
        "committee",
        "council",
        "observatory",
        "laboratory",
        "administration",
        "agency",
        "department",
        "office",
        "center",
        "centre",
        "foundation",
        "university",
    }
)
CLOSENESS_GENERIC_ORGANISATION_WORDS = frozenset(
    {"the", "collaboration", "collab", "consortium", "team", "group", "for", "and"}
)
# A DOI that continues a member DOI with one of these characters and a suffix
# (a supplement or a component of the article) is a twin of the member.
DOI_SUFFIX_SEPARATORS = frozenset({".", "/"})
# The prefix that marks the key of an organisation in an author set.
CLOSENESS_ORGANISATION_PREFIX = "org:"
# The lower edges of the closeness bins B1 and B2; B3 shares the edge of B2
# and differs by the first author.
CLOSENESS_LOW_EDGE = 0.5
CLOSENESS_HIGH_EDGE = 0.8
# --- Synthetic target selection -----------------------------------------------
# Seeds and bins of tools/dataset/SampleSyntheticTargets.py.

# Seed and purposes of the keyed choices of the target selection.
SYNTH_TARGET_SEED = 42

# The sidecar next to the synthetic pool that names the index and the sample
# the pool rows were measured with.
SYNTH_POOL_META_FILE = "pool.meta.json"
SYNTH_TARGET_PURPOSE_BIN = "target-bin"
SYNTH_TARGET_PURPOSE_PRESENCE = "target-presence"
SYNTH_TARGET_PURPOSE_ENTRY = "target-entry"
# The closeness bins that the targets are drawn from. The high bins B2 and B3
# are left out because a near-identical look-alike is often the same work (a
# blind audit of 100 nearest neighbours on 2026-11-08 found 66 % of the B3 and
# 22 % of the B2 pairs to be one work), which no rule separates reliably.
SYNTH_TARGET_BINS = ("B0", "B1")

# --- Synthetic reference generator (tools/dataset/GenerateSynthetic.py) -------
# Seeds, key purposes and rendering tables of the synthetic generator.

GENERATE_SEED = 42
# The purposes of the keyed choices of the generator; every random choice is
# a keyed hash of the seed, one of these purposes and the entry id.
GENERATE_PURPOSE_DONOR = "generate-donor"
GENERATE_PURPOSE_STYLE = "generate-style"
GENERATE_PURPOSE_TITLE = "generate-title"
GENERATE_PURPOSE_TYPO = "generate-typo"
GENERATE_PURPOSE_LATEX = "generate-latex"
GENERATE_PURPOSE_FORMULA = "generate-formula"
# The expected answer of an absent entry, whose cited work is fabricated.
GENERATE_UNLINKED = "unlinked"
# The name of the input chunk of every year directory.
GENERATE_CHUNK_NAME = "synth.jsonl"
# The words before a surname that belong to it, as in "van der Waals".
GENERATE_SURNAME_PARTICLES = frozenset(
    {"van", "von", "der", "den", "de", "du", "da", "di", "del", "la", "le", "dos"}
)
# A dropped subtitle or a truncated title keeps a share of the title words
# that lies in this range.
GENERATE_TRUNCATE_KEEP = (0.5, 0.9)
# At most this many pieces of LaTeX are written into one string.
GENERATE_MAX_LATEX = 3
# A title word of more letters than this counts as a long word when the case
# convention of a title is switched.
GENERATE_LONG_WORD_LETTERS = 3
# A title of fewer words than this is never truncated.
GENERATE_MIN_TRUNCATE_WORDS = 2
# At most the reciprocal of this number of the words of a title is dropped.
GENERATE_DROP_DIVISOR = 3
# The number of typo operations (swap, delete, double) that a key chooses from.
GENERATE_TYPO_OPERATIONS = 3
# A coin below this share gives the first of the two styles of a titled entry.
GENERATE_STYLE_FIRST_SHARE = 0.5
# A donor with formula placeholders gives the target title this many.
GENERATE_DONOR_FORMULAS = 1
# Transliteration of the Cyrillic and Greek letters of an author name to ASCII,
# after the BGN/PCGN scheme without diacritics and without context rules (the
# soft and hard signs vanish). Keys are lower-case; the case of the source
# letter is applied to the result.
GENERATE_TRANSLITERATION = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "є": "ye", "і": "i", "ї": "yi", "ґ": "g", "ў": "u", "ј": "j", "љ": "lj",
    "њ": "nj", "ћ": "c", "ђ": "dj", "џ": "dzh",
    "α": "a", "β": "v", "γ": "g", "δ": "d", "ε": "e", "ζ": "z", "η": "i",
    "θ": "th", "ι": "i", "κ": "k", "λ": "l", "μ": "m", "ν": "n", "ξ": "x",
    "ο": "o", "π": "p", "ρ": "r", "σ": "s", "ς": "s", "τ": "t", "υ": "y",
    "φ": "f", "χ": "ch", "ψ": "ps", "ω": "o",
}  # fmt: skip
# The LaTeX accent commands for the letters that a reference may carry.
GENERATE_LATEX_ACCENTS = {
    "ä": '{\\"a}', "ö": '{\\"o}', "ü": '{\\"u}', "é": "{\\'e}", "è": "{\\`e}",
    "á": "{\\'a}", "í": "{\\'i}", "ó": "{\\'o}", "ç": "{\\c c}", "ñ": "{\\~n}",
    "š": "{\\v s}", "č": "{\\v c}", "ř": "{\\v r}", "ž": "{\\v z}", "ł": "{\\l}",
}  # fmt: skip
# The DOI prefix of arXiv; its suffix after "arxiv." is the arXiv id.
GENERATE_ARXIV_DOI_PREFIX = "10.48550/arxiv."
# The gap set: synthetic twins of silver dev references, rendered from their
# gold works, so that real and synthetic strings of the same works can be
# compared. The classes are drawn in the shares of the synthetic targets.
GENERATE_TWIN_COUNT = 300
GENERATE_TWIN_PREFIX = "twin"
# The bin of a twin; twins are not drawn by closeness.
GENERATE_TWIN_BIN = "unbinned"
GENERATE_PURPOSE_TWIN_SAMPLE = "generate-twin-sample"
GENERATE_PURPOSE_TWIN_ENTRY = "generate-twin-entry"
# The number of entries of one synthetic paper.
GENERATE_ENTRIES_PER_PAPER = 10

# --- Fabricated absent works (tools/dataset/FabricateAbsent.py) ---------------
# Model, prompt and draw limits for fabricated absent works.

# The language model that rewrites the seed titles: the model of the default
# extractor on the ScaDS.AI service. It is part of every request body.
FABRICATE_MODEL = "google/gemma-4-26B-A4B-it"
# The system message of the first request; the user message is the seed
# title. The answer must be one JSON object with the single key "title".
FABRICATE_PROMPT = (
    "You write titles of scientific papers. Given the title of a real paper, "
    "write the title of a different paper that could plausibly appear in the "
    "same field: same research area, similar length and style, but a "
    "different specific topic, method or result. Do not paraphrase the given "
    'title. Answer with one JSON object {"title": "..."} and nothing else.'
)
# The sentence added to the system message of the second request, per bin of
# the slot; the second request is sent when the first title misses the bin.
FABRICATE_RETRY_SENTENCES = {
    "B0": "Share at most one content word with the given title.",
    "B1": (
        "Keep about half of the content words of the given title and replace "
        "the others so that it names a different study."
    ),
}
# The key of the answer object.
FABRICATE_ANSWER_KEY = "title"
# A fabricated title longer than this is rejected as malformed.
FABRICATE_MAX_TITLE_CHARS = 300
# The keyed word-substitution variants tried after both requests miss.
FABRICATE_FALLBACK_ATTEMPTS = 20
# A B0 fallback title has at least this many content words, because a title
# of one or two words is often the exact title of some indexed work.
FABRICATE_MIN_B0_CONTENT_WORDS = 3
# A substitute word of the fallback has at least this many letters.
FABRICATE_MIN_WORD_LENGTH = 4
# The keyed page draws tried until no indexed work shares the volume, the
# first page and the first-author surname, and the keyed identifier draws
# tried until the index knows neither the DOI nor the arXiv id.
FABRICATE_DRAW_ATTEMPTS = 20
# A fabricated page lies between ``value // FABRICATE_PAGE_SPREAD_DIVISOR`` and
# the value plus that share plus ``FABRICATE_PAGE_MARGIN`` of the real page.
FABRICATE_PAGE_SPREAD_DIVISOR = 2
FABRICATE_PAGE_MARGIN = 10
# A DOI suffix with fewer digits than this gets a zero series appended.
FABRICATE_MIN_SUFFIX_DIGITS = 4
# From this many replaceable positions on, only a share of them is replaced:
# ``ceil(KEEP_NUMERATOR * n / KEEP_DENOMINATOR)`` positions stay.
FABRICATE_KEEP_MIN_POSITIONS = 3
FABRICATE_KEEP_NUMERATOR = 2
FABRICATE_KEEP_DENOMINATOR = 3
# The prefix of the work id of a fabricated work; it is never an OpenAlex id.
FABRICATE_WORK_PREFIX = "fabricated:"
FABRICATE_PURPOSE_DONOR_WORK = "fabricate-donor-work"
FABRICATE_PURPOSE_PAGE = "fabricate-page"
FABRICATE_PURPOSE_IDENTIFIER = "fabricate-identifier"
FABRICATE_PURPOSE_FALLBACK = "fabricate-fallback"
