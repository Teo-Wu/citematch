"""Tests of the shared label placement of the stacked bar figures."""

import pytest

from citematch.evaluation.plotting import SegmentLabel, label_segments, load_pyplot


def _bar_texts(labels: list[SegmentLabel]) -> tuple[list[str], list[str]]:
    """Draw one bar of 100 units and return its inside and outside labels."""
    plt = load_pyplot()
    fig, ax = plt.subplots(figsize=(5.0, 1.0))
    left = 0.0
    for label in labels:
        ax.barh(0, label.width, left=left, height=0.5)
        left += label.width
    ax.set_xlim(0, 100)
    ax.set_ylim(0.6, -0.9)
    label_segments(ax, 0, 0.5, labels, 8, 9)
    from matplotlib.text import Annotation

    inside = [t.get_text() for t in ax.texts if not isinstance(t, Annotation)]
    outside = [t.get_text() for t in ax.texts if isinstance(t, Annotation)]
    plt.close(fig)
    return inside, outside


@pytest.mark.plots
def test_wide_segment_is_labelled_inside_narrow_one_above() -> None:
    pytest.importorskip("matplotlib")
    inside, outside = _bar_texts(
        [
            SegmentLabel(0, 90, "13,886"),
            SegmentLabel(90, 2, "1,040"),
            SegmentLabel(92, 8, "8"),
        ]
    )
    assert inside == ["13,886", "8"]
    assert outside == ["1,040"]


@pytest.mark.plots
def test_forced_and_empty_segments() -> None:
    pytest.importorskip("matplotlib")
    inside, outside = _bar_texts(
        [SegmentLabel(0, 60, "60", force_outside=True), SegmentLabel(60, 0, "0")]
    )
    assert inside == []
    assert outside == ["60"]
