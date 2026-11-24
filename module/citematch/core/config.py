"""Typed pipeline configuration.

Every stage needs a few settings that change its results: how many
candidates to retrieve, whether the identifier bypass is enabled, how
many failures a stage tolerates, and how much
detail results keep. This module holds them in one immutable record so
that the settings travel from the config file through the stage to the
component that uses them without being passed as loose values.

Nothing here reads files; ``citematch.storage.jsonl.load_config`` builds the record.

The required keys have no defaults, and the error ratio is required; its
denominator is the items of one batch call.

The retrieval step also decides which work an entry cites. ``keep_top_k``
makes the step write the candidate lists as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from citematch.core.constants import (
    DEFAULT_KEEP_TOP_K,
)
from citematch.core.contracts import CacheStore, LogLevel, RetrievalMode


@dataclass(frozen=True)
class ExtractParams:
    """Settings of the extraction step.

    Attributes
    ----------
    prompt_version:
        Guard, not a key input: extraction raises ``ConfigError`` unless
        it equals ``PROMPT_VERSION`` of ``linking.extract``. The cache
        key hashes ``PROMPT_VERSION`` and the full request body.
    model:
        Name of the language model; part of the request body, hence of the
        cache key.
    cache_dir:
        Directory that holds the cached answers.
    endpoint:
        Address of the model service, or ``None`` if only the cache is
        used.
    workers:
        Number of threads that send model requests at the same time inside
        one call of ``extract_batch``. It is not part of the cache key and
        does not change the output.
    cache_store:
        How the answers in ``cache_dir`` are stored: ``files`` (one file per
        answer, the default) or ``sqlite`` (one file ``answers.sqlite``).
        Both replay the same answers; it is not part of the cache key.
    """

    prompt_version: int
    model: str
    cache_dir: Path
    endpoint: str | None = None
    workers: int = 8
    cache_store: CacheStore = CacheStore.FILES


@dataclass(frozen=True)
class RetrievalStep:
    """One step of the retrieval chain.

    Attributes
    ----------
    retrieval:
        The candidate search of this step (see ``RetrievalMode``).
    """

    retrieval: RetrievalMode


@dataclass(frozen=True)
class PipelineConfig:
    """Settings shared by all stages.

    Attributes
    ----------
    extract:
        Settings of the language-model extraction.
    top_k:
        How many candidates retrieval returns (plus any ties at the cut).
    use_resolve_ids:
        Whether the DOI/arXiv bypass runs. Turn it off to test the
        decision alone.
    max_error_ratio:
        Fraction of failed entries above which a stage stops.
    log_level:
        Detail setting that decides how many candidates results keep.
    retrieval:
        Which candidate search runs: ``TITLE_BM25`` (the default),
        ``EXACT_TITLE`` or ``BIBLIO`` (see ``RetrievalMode``). It is the config key
        ``retrieval``; if the key
        is absent, the default applies.
    steps:
        The retrieval chain: an ordered list of ``RetrievalStep``. Each step
        retries only the entries that the steps before it left undecided
        (NO_MATCH). The config key ``steps`` and the single-step
        key ``retrieval`` exclude each
        other; with no ``steps`` the single-step key defines a chain of one
        step (see ``get_steps``).
    keep_top_k:
        True: the retrieval step also writes the candidate lists
        (``retrievals.jsonl``) for the recall evaluations. False (the
        default): it writes the decisions only.
    """

    extract: ExtractParams
    top_k: int
    use_resolve_ids: bool
    max_error_ratio: float
    log_level: LogLevel
    retrieval: RetrievalMode = RetrievalMode.TITLE_BM25
    keep_top_k: bool = DEFAULT_KEEP_TOP_K
    steps: tuple[RetrievalStep, ...] = ()

    def get_steps(self) -> tuple[RetrievalStep, ...]:
        """Return the retrieval chain, a single step from the keys if unset."""
        if self.steps:
            return self.steps
        return (RetrievalStep(self.retrieval),)
