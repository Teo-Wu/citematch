"""Tests of the renderer of synthetic references, ``citematch.evaluation.synthetic``.

The works and donor profiles are written by hand. Every function under test
is pure, so no file, index or network is involved.
"""

from dataclasses import replace

import pytest
from citematch.core.contracts import EntryId, OpenAlexId, Work
from citematch.evaluation.masking import find_mask_spans, mask_like_silver
from citematch.evaluation.synthetic import (
    AuthorFormat,
    CitationStyle,
    Donor,
    Target,
    TitleStatus,
    TwinSource,
    VenueStatus,
    abbreviate_venue,
    add_typos,
    change_case,
    count_listed_authors,
    drop_non_latin_parts,
    drop_subtitle,
    format_author,
    get_arxiv_id,
    get_entry_order,
    get_paper_years,
    get_quotas,
    pick_donor,
    render_entry,
    select_twins,
    split_name,
)
from citematch.storage.records import Fields

ENTRY = EntryId("synth-0001#b3")
SEED = 42
PRL = Work(
    work_id=OpenAlexId("W1"),
    title="Mobile and Immobile Effective-Mass-Particle Complexes in Nonmetallic Solids",
    authors=("Murray A. Lampert", "Johannes van der Waals", "Hui Li"),
    venue="Physical Review Letters",
    year=1958,
    doi="10.1103/physrevlett.1.450",
    volume="1",
    first_page="450",
    last_page="452",
)
PREPRINT = Work(
    work_id=OpenAlexId("W2"),
    title="Rossby Wave Instability: Keplerian Accretion Disks",
    authors=("R. V. E. Lovelace", "Stirling A. Colgate"),
    year=2021,
    doi="10.48550/arxiv.2101.01234",
)
DONOR = Donor(
    entry_id="hep-th/0304035#086f",
    donor_class="journal",
    era="<=2022",
    discipline="Physics",
    citing_year=2003,
    title=TitleStatus.VERBATIM,
    title_typo_rate=0.0,
    title_word_edits=0,
    venue=VenueStatus.FULL,
    author_format=AuthorFormat.INITIALS_SURNAME,
    authors_gold=3,
    authors_listed=3,
    et_al=False,
    year=True,
    volume=True,
    pages=True,
    latex_residue=0,
    formula_placeholders=0,
    cut_kinds=(),
    artefacts=(),
)


def test_donor_reads_a_profile_row() -> None:
    # expects: a row of profiles.jsonl becomes a Donor with typed fields
    row = {
        "entry_id": "p#1",
        "class": "journal",
        "era": "<=2022",
        "discipline": "Physics",
        "citing_year": 2001,
        "title": "missing",
        "title_typo_rate": None,
        "title_word_edits": None,
        "venue": "abbreviated",
        "author_format": "initials_surname",
        "authors_gold": 2,
        "authors_listed": 2,
        "et_al": False,
        "year": False,
        "volume": None,
        "pages": True,
        "latex_residue": 0,
        "formula_placeholders": 0,
        "cut_kinds": ["old_id"],
        "artefacts": ["preprint_word"],
    }
    donor = Donor.from_fields(Fields(row))
    assert donor.title is TitleStatus.MISSING
    assert donor.venue is VenueStatus.ABBREVIATED
    assert donor.volume is None
    assert donor.cut_kinds == ("old_id",)
    with pytest.raises(ValueError):
        Donor.from_fields(Fields({**row, "venue": "somewhere"}))


def test_target_reads_presence() -> None:
    # expects: presence is parsed to a flag and an unknown value raises
    row = {
        "entry_id": "synth-0000#b1",
        "work_id": "W5",
        "class": "thesis",
        "bin": "B2",
        "presence": "absent",
    }
    target = Target.from_fields(Fields(row))
    assert not target.is_present and target.get_presence() == "absent"
    with pytest.raises(ValueError):
        Target.from_fields(Fields({**row, "presence": "maybe"}))


def test_pick_donor_respects_the_work_year_and_is_keyed() -> None:
    # expects: no donor cites a work younger than its own paper; same key, same donor
    donors = [
        replace(DONOR, entry_id=f"d{y}", citing_year=y) for y in (2001, 2010, 2020)
    ]
    for number in range(30):
        entry = EntryId(f"synth-{number:04d}#b0")
        assert pick_donor(entry, 2015, donors, SEED).citing_year == 2020
        assert pick_donor(entry, None, donors, SEED) == pick_donor(
            entry, None, donors, SEED
        )
    # A work younger than every donor takes the donors of the latest year.
    assert pick_donor(ENTRY, 2030, donors, SEED).citing_year == 2020
    with pytest.raises(ValueError):
        pick_donor(ENTRY, 2000, [], SEED)


def test_names_and_author_formats() -> None:
    # expects: particles stay with the surname, each format writes its shape
    assert split_name("Johannes van der Waals") == ("Johannes", "van der Waals")
    name = "Jean-Pierre Paul Serre"
    assert format_author(name, AuthorFormat.INITIALS_SURNAME) == "J.-P. P. Serre"
    assert format_author(name, AuthorFormat.SURNAME_INITIALS) == "Serre, J.-P. P."
    assert format_author(name, AuthorFormat.FULL_NAME) == name
    assert format_author(name, AuthorFormat.SURNAME_ONLY) == "Serre"
    assert format_author(name, AuthorFormat.OTHER) == "J.-P.P. Serre"
    assert format_author("Plato", AuthorFormat.SURNAME_INITIALS) == "Plato"
    # A given name without Latin letters has no initial.
    assert format_author("张景华 Zhang", AuthorFormat.INITIALS_SURNAME) == "Zhang"


def test_listed_authors_scale_with_the_donor_share() -> None:
    # expects: the donor's share of listed authors is scaled; et al. needs a cut
    half = replace(DONOR, authors_gold=4, authors_listed=2)
    assert count_listed_authors(half, 10) == (5, False)
    et_al = replace(DONOR, authors_gold=4, authors_listed=4, et_al=True)
    assert count_listed_authors(et_al, 3) == (2, True)
    assert count_listed_authors(et_al, 1) == (1, False)
    assert count_listed_authors(replace(DONOR, authors_listed=0), 3) == (0, False)


def test_title_transformations() -> None:
    # expects: case flips between title and sentence case, subtitles are cut
    assert change_case("Quantum Field Theory Today") == "Quantum field theory today"
    assert change_case("quantum field theory today") == "Quantum Field Theory Today"
    assert drop_subtitle("Main part: the rest", ENTRY, SEED) == "Main part"
    title, typos = add_typos(
        "Rossby Wave Instability of Keplerian Disks", 0.05, ENTRY, SEED
    )
    assert typos == 2 and title != "Rossby Wave Instability of Keplerian Disks"
    assert len(title.split()) == 6


def test_venue_abbreviation() -> None:
    # expects: known words take ISO 4 forms, small words go, long words are cut
    assert abbreviate_venue("Physical Review Letters") == "Phys. Rev. Lett."
    assert abbreviate_venue("Journal of Magnetism") == "J. Magn."
    assert abbreviate_venue("Nature") == "Nature"


def test_render_verbatim_physics_string() -> None:
    # expects: the donor's features are applied: initials, full venue, all fields
    rendered = render_entry(ENTRY, PRL, "journal", DONOR, SEED)
    assert rendered.style in (CitationStyle.APS, CitationStyle.IEEE)
    assert "M. A. Lampert" in rendered.raw
    assert "J. van der Waals" in rendered.raw
    assert PRL.title is not None and PRL.title in rendered.raw
    assert "Physical Review Letters" in rendered.raw
    assert "1958" in rendered.raw and "450" in rendered.raw
    assert rendered.applied.venue is VenueStatus.FULL
    assert rendered.applied.authors_listed == 3


def test_render_titleless_with_lost_venue_macro() -> None:
    # expects: an emptied venue leaves an empty slot, the title is omitted
    donor = replace(
        DONOR,
        title=TitleStatus.MISSING,
        venue=VenueStatus.MACRO_LOST,
        author_format=AuthorFormat.SURNAME_INITIALS,
    )
    rendered = render_entry(ENTRY, PRL, "journal", donor, SEED)
    assert rendered.style is CitationStyle.TITLELESS_YEAR_FIRST
    assert rendered.raw.startswith(
        "Lampert, M. A., van der Waals, J., Li, H., 1958, , 1,"
    )
    assert "Mobile" not in rendered.raw


def test_render_masks_identifiers_like_silver() -> None:
    # expects: the target's arXiv id and DOI are written, and the silver
    # masking removes them and leaves the artefact words of the donor
    donor = replace(
        DONOR,
        donor_class="arxiv_preprint",
        cut_kinds=("arxiv_prefix", "doi", "other_url"),
        artefacts=("arxiv_word", "preprint_word", "url_word"),
    )
    rendered = render_entry(ENTRY, PREPRINT, "arxiv_preprint", donor, SEED)
    assert get_arxiv_id(PREPRINT) == "2101.01234"
    assert "arXiv:2101.01234" in rendered.raw
    masked = mask_like_silver(rendered.raw)
    assert "2101.01234" not in masked and "10.48550" not in masked
    assert "arXiv preprint" in masked and "URL" in masked
    assert not find_mask_spans(masked)
    assert set(rendered.applied.identifiers) == {"arxiv_prefix", "doi", "other_url"}


def test_render_noise_features() -> None:
    # expects: et al., dropped venue, missing year, LaTeX and a placeholder
    donor = replace(
        DONOR,
        title=TitleStatus.CASE_CHANGED,
        venue=VenueStatus.DROPPED,
        authors_gold=3,
        authors_listed=1,
        et_al=True,
        year=False,
        latex_residue=1,
        formula_placeholders=2,
    )
    rendered = render_entry(ENTRY, PRL, "journal", donor, SEED)
    assert "et al." in rendered.raw
    assert "Physical Review" not in rendered.raw
    assert "1958" not in rendered.raw
    assert "\\textit{" in rendered.raw
    assert rendered.raw.count("{{formula:") == 1
    assert rendered.applied.et_al and rendered.applied.authors_listed == 1


def test_render_is_deterministic_and_seeded() -> None:
    # expects: the same seed gives the same string; the seed keys the choices
    donor = replace(DONOR, title_typo_rate=0.05, title=TitleStatus.WORD_EDITS)
    donor = replace(donor, title_word_edits=2)
    first = render_entry(ENTRY, PRL, "journal", donor, SEED)
    assert first == render_entry(ENTRY, PRL, "journal", donor, SEED)
    others = {
        render_entry(ENTRY, PRL, "journal", donor, seed).raw
        for seed in range(8)
    }
    assert len(others) > 1


def test_kind_words_and_missing_venue() -> None:
    # expects: a thesis says so, and a target without venue is no_gold
    rendered = render_entry(ENTRY, PREPRINT, "thesis", DONOR, SEED)
    assert "PhD thesis" in rendered.raw
    assert rendered.applied.venue is VenueStatus.NO_GOLD


def test_paper_years_and_entry_order() -> None:
    # expects: a paper takes the latest year; entries sort by their number
    years = get_paper_years(
        {EntryId("synth-0000#b0"): 2003, EntryId("synth-0000#b9"): 2019}
    )
    assert years == {"synth-0000": 2019}
    ids = [EntryId("synth-0000#b10"), EntryId("synth-0000#b2")]
    assert sorted(ids, key=get_entry_order) == ids[::-1]


def test_empty_slot_artefact_is_written() -> None:
    # expects: a donor with an empty slot gets ", ," before the last field
    donor = replace(
        DONOR,
        title=TitleStatus.MISSING,
        venue=VenueStatus.DROPPED,
        author_format=AuthorFormat.SURNAME_INITIALS,
        artefacts=("empty_slot",),
    )
    rendered = render_entry(ENTRY, PRL, "journal", donor, SEED)
    assert rendered.raw.endswith("1958, 1, , 450.")


def test_quotas_follow_the_shares() -> None:
    # expects: largest remainders, ties to the first class name, exact total
    quotas = get_quotas({"journal": 1042, "thesis": 150, "report": 150}, 300)
    assert sum(quotas.values()) == 300
    assert quotas == {"journal": 233, "thesis": 33, "report": 34}
    with pytest.raises(ValueError):
        get_quotas({}, 10)


def test_select_twins_draws_per_class_and_numbers_entries() -> None:
    # expects: the quota per class, ten entries per paper, the source named,
    # the same draw for the same keys, an error for a short class
    candidates = [
        TwinSource(f"p{i}#k", OpenAlexId(f"W{i}"), "journal" if i % 3 else "thesis")
        for i in range(30)
    ]
    twins = select_twins(candidates, {"journal": 8, "thesis": 4}, SEED)
    assert len(twins) == 12
    assert sum(t.target_class == "thesis" for t in twins) == 4
    assert [t.entry_id for t in twins][9:11] == ["twin-0000#b9", "twin-0001#b0"]
    by_source = {c.entry_id: c for c in candidates}
    for twin in twins:
        assert by_source[twin.source].work_id == twin.work_id
        assert twin.is_present and twin.closeness_bin == "unbinned"
    assert twins == select_twins(candidates, {"journal": 8, "thesis": 4}, SEED)
    with pytest.raises(ValueError):
        select_twins(candidates, {"thesis": 11}, SEED)


def test_transliteration_of_cyrillic_and_greek_names() -> None:
    assert drop_non_latin_parts("Нефедов") == "Nefedov"
    assert drop_non_latin_parts("X. Ортега-и-Гассет") == "X. Ortega-i-Gasset"
    assert drop_non_latin_parts("Георгий Жуков") == "Georgiy Zhukov"
    assert drop_non_latin_parts("ЖУКОВ Щ.") == "ZHUKOV Shch."
    assert drop_non_latin_parts("Παπαδόπουλος Γιώργος") == "Papadopoulos Giorgos"


def test_names_in_other_scripts_lose_only_the_non_latin_parts() -> None:
    assert drop_non_latin_parts("Wei Zhang 张伟") == "Wei Zhang"
    assert drop_non_latin_parts("文忠") == "文忠"
    assert drop_non_latin_parts("C. 文忠") == "C. 文忠"
