"""Contract tests of the by-hand tool ``tools/evaluation/EvaluateTitleless.py``.

The tool is loaded by path because nothing may import a tool by name.
"""

from pathlib import Path

import builders as b
from citematch.core.contracts import (
    BibEntry,
    Candidate,
    ErrorInfo,
    ErrorKind,
    Extraction,
    ExtractStatus,
    GoldLabel,
    KeyScheme,
    OpenAlexId,
    VersionClass,
    Work,
    WorkKey,
)
from citematch.evaluation.scoring import Judge
from citematch.linking.retrieve import retrieve_biblio_candidates
from golden import load_script
from linking_helpers import make_index

tool = load_script("tools", "evaluation/EvaluateTitleless")


def _article(n: int, page: str, authors: tuple[str, ...]) -> Work:
    return Work(
        OpenAlexId(f"W{n}"),
        title=f"Title {n}",
        authors=authors,
        year=1996,
        volume="54",
        first_page=page,
    )


def test_evaluate_model_counts_correct_wrong_and_not_linked(tmp_path: Path) -> None:
    # expects: of five title-less references one is linked correctly, one wrongly, one
    # is not linked on two candidates, one cannot be looked up and one has an error
    index = make_index(
        tmp_path,
        [
            _article(1, "100", ("Creutz, M.",)),
            _article(2, "200", ("Weber, W.",)),
            _article(3, "300", ("Dirac, P.",)),
            _article(4, "300", ("Dirac, P.",)),
        ],
    )
    raws = {
        1: "M. Creutz, Phys. Rev. A 54, 100 (1996)",
        2: "W. Weber, Phys. Rev. A 54, 200 (1996)",
        3: "P. Dirac, Phys. Rev. A 54, 300 (1996)",
        4: "No numbers here",
        5: "M. Creutz, Phys. Rev. A 54, 100 (1996)",
    }
    entries = {b.entry_id(n): b.bib(n, raw) for n, raw in raws.items()}
    names = {1: "Creutz", 2: "Weber", 3: "Dirac", 4: "Creutz"}
    extractions = [
        Extraction(
            b.entry_id(n),
            ExtractStatus.NO_RESULT,
            authors=(name,),
            venue="Phys. Rev. A",
            year=1996,
        )
        for n, name in names.items()
    ] + [
        Extraction(
            b.entry_id(5),
            ExtractStatus.ERROR,
            error=ErrorInfo(ErrorKind.PERMANENT, "PermanentItemError", "x"),
        )
    ]
    gold = [
        GoldLabel(b.entry_id(1), WorkKey(KeyScheme.OPENALEX, "W1")),
        GoldLabel(b.entry_id(2), WorkKey(KeyScheme.OPENALEX, "W1")),
        GoldLabel(b.entry_id(3), WorkKey(KeyScheme.OPENALEX, "W3")),
    ]
    judge = Judge(gold, [VersionClass(WorkKey(KeyScheme.OPENALEX, "W1"), ())], [])

    def lookup(entry: BibEntry, extraction: Extraction) -> tuple[Candidate, ...] | None:
        return retrieve_biblio_candidates(index, entry, extraction)

    result = tool.evaluate_model(entries, extractions, judge, lookup)
    assert result.n_titleless == 5
    assert result.n_searched == 3
    assert result.n_found == 3
    assert result.n_gold_in_candidates == 2
    assert (result.linked, result.correct, result.wrong) == (2, 1, 1)
    assert "correct   1" in tool.format_report({"m": result})
    assert "not linked   1" in tool.format_report({"m": result})
