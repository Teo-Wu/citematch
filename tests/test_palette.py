"""Tests of ``citematch.evaluation.palette``."""

import pytest
from citematch.evaluation.palette import CREST, crest


def test_five_colours_are_the_seaborn_crest_values() -> None:
    assert crest(5) == ["#76b791", "#509e90", "#33858d", "#1d6c8a", "#234f81"]


def test_the_colormap_has_256_hex_colours() -> None:
    assert len(CREST) == 256
    assert all(c.startswith("#") and len(c) == 7 for c in CREST)


def test_the_colours_run_from_light_to_dark() -> None:
    colors = crest(9)
    assert len(colors) == 9
    assert CREST.index(colors[0]) < CREST.index(colors[-1])


def test_crest_needs_a_colour() -> None:
    with pytest.raises(ValueError):
        crest(0)


def test_the_values_equal_the_seaborn_palette() -> None:
    seaborn = pytest.importorskip("seaborn")
    for n in range(1, 25):
        assert crest(n) == seaborn.color_palette("crest", n).as_hex()
