"""Tests of the identifier masking rule and the masked benchmark input.

The tools are loaded by path because nothing may import a tool by name.
"""

import json
from pathlib import Path

import pytest
from citematch.evaluation.masking import mask_identifiers
from citematch.integration.prep import prepare_chunk
from golden import load_script

ROOT = Path(__file__).parents[1]
GOLD = ROOT / "data" / "dev207" / "gold" / "source" / "gold_dev_seed42.jsonl"
MASKED = ROOT / "data" / "dev207" / "gold" / "source" / "titles-dev207-llm.jsonl"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        # doi: bare, with prefix, and as a resolver URL
        ("A. B, Title. J. 1 (2000). 10.1103/PhysRevA.1.2", "A. B, Title. J. 1 (2000)."),
        ("A. B, Title. doi:10.1103/PhysRevA.1.2.", "A. B, Title."),
        ("A. B, T. https://doi.org/10.1103/X.1, 2001", "A. B, T. 2001"),
        # arxiv_url and doi_host
        ("A. B, T. http://arxiv.org/abs/hep-th/9703023", "A. B, T."),
        ("A. B, T. See doi.org", "A. B, T. See"),
        # corr_abs
        ("A. B, T. CoRR, abs/1234.5678, 2012", "A. B, T. 2012"),
        # arxiv_prefix with category and version
        ("A. B, T. arXiv:1234.56789v2 [math.AG] (2010)", "A. B, T. (2010)"),
        ("A. B, T. arXiv: quant-ph/0409127", "A. B, T."),
        # other_url keeps the trailing period out of the match
        ("A. B, T. Available at www.example.org/x.", "A. B, T. Available at."),
        # mr_zbl: MR, Zbl and ACL ids
        ("A. B, T. MR 1234567 (2000)", "A. B, T. (2000)"),
        ("A. B, T. Zbl 1234.12345", "A. B, T."),
        ("A. B, T. In ACL, P19-1234", "A. B, T. In ACL"),
        # old_id and new_id
        ("A. B, T. hep-th/9703023 (1997)", "A. B, T. (1997)"),
        ("A. B, T. 1809.00001v3", "A. B, T."),
        # category_tag
        ("A. B, T. [cs.LG] 2018", "A. B, T. 2018"),
    ],
)
def test_each_rule_removes_its_surface_form(raw: str, expected: str) -> None:
    # expects: the identifier is removed and the rest of the text is tidied
    assert mask_identifiers(raw) == expected


def test_text_without_identifier_is_returned_unchanged() -> None:
    # expects: no tidying when nothing matches (double spaces survive)
    raw = "A.  B, Title ,  J. 1 (2000)."
    assert mask_identifiers(raw) == raw


def test_venue_words_stay() -> None:
    # expects: the words preprint, arXiv and e-print are not masked
    assert mask_identifiers("A. B, preprint 1809.00001 (2018)") == (
        "A. B, preprint (2018)"
    )
    assert mask_identifiers("A. B, arXiv e-print") == "A. B, arXiv e-print"


def test_url_is_removed_whole_around_a_doi() -> None:
    # expects: overlapping spans merge, so no URL remnant stays
    assert mask_identifiers("T. http://dx.doi.org/10.1/abc.def end") == "T. end"


def test_empty_brackets_and_punctuation_runs_are_tidied() -> None:
    # expects: brackets left empty vanish, ", ," collapses, ends are stripped
    assert mask_identifiers("T. (arXiv:1234.5678), ; end") == "T. end"
    assert mask_identifiers("T. [1809.00001] , 2018") == "T. 2018"


def test_build_benchmark_input_masks_from_gold(tmp_path: Path) -> None:
    # expects: --mask-gold builds the same input text as the masked file
    tool = load_script("tools", "openalex-subset/BuildBenchmarkInput")
    out = tmp_path / "out"
    code = tool.main(  # type: ignore[attr-defined]
        ["--gold", str(GOLD), "--mask-gold", "--out", str(out)]
    )
    assert code == 0
    stored = {
        row["entry_id"]: row["bib_entry"]
        for row in map(json.loads, MASKED.read_text(encoding="utf-8").splitlines())
    }
    got = {
        str(e.entry_id): e.raw
        for chunk in sorted((out / "in").glob("*/dev207.jsonl"))
        for e in prepare_chunk(chunk)
    }
    assert got == stored


def test_cut_tidy_keeps_author_separators_and_seams() -> None:
    from citematch.evaluation.masking import mask_identifiers_at_cuts

    # expects: author lists survive byte for byte, only the cut seams are tidied
    authors = "Fratini, S.; Mayou, D. Title. J. Phys. 3 (2020)"
    assert mask_identifiers_at_cuts(authors + " doi:10.1234/abc") == authors
    assert (
        mask_identifiers_at_cuts("Fratini, S.; Mayou, D., arXiv:1234.5678 [math.AG]")
        == "Fratini, S.; Mayou, D."
    )
    # expects: a bracket pair emptied by the cut goes, a punctuation run collapses
    assert mask_identifiers_at_cuts("Foo (doi:10.1234/abc) Bar") == "Foo Bar"
    assert mask_identifiers_at_cuts("Foo, doi:10.1234/abc, Bar") == "Foo, Bar"
    assert mask_identifiers_at_cuts("Foo 2020. 10.1234/abc. Bar") == "Foo 2020. Bar"
    assert mask_identifiers_at_cuts("doi:10.1234/abc, Foo") == "Foo"
    assert mask_identifiers_at_cuts("no id;  here") == "no id;  here"
