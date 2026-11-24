"""The matplotlib set-up that every figure tool of ``tools/plots/`` shares.

It lives next to ``palette`` so that the tools import one helper instead of
each carrying a copy.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# The space between two outside labels of one bar, in points.
LABEL_GAP_POINTS = 6.0
# The share of a segment that a label inside it may take at most, so that the
# colour of the segment stays visible on both sides of the label.
INSIDE_FILL = 0.6


def load_pyplot(use_style: bool = False) -> ModuleType:
    """Import matplotlib headless, optionally with the betterplots style.

    Parameters
    ----------
    use_style:
        If True the betterplots style is applied when that package is
        installed; without it the plain matplotlib style is kept.

    Raises
    ------
    ImportError:
        If matplotlib is not installed (``uv sync --group plots``).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if use_style:
        try:
            import betterplots

            betterplots.set_style()
        except ImportError:
            pass
    module: ModuleType = plt
    return module


@dataclass(frozen=True)
class SegmentLabel:
    """One segment of a horizontal stacked bar and the text of its label.

    Attributes
    ----------
    left:
        The left end of the segment, in data units.
    width:
        The width of the segment, in data units.
    text:
        The label.
    force_outside:
        If True the label is drawn outside even if it fits inside.
    """

    left: float
    width: float
    text: str
    force_outside: bool = False


def label_segments(
    ax: "Axes",
    position: float,
    bar_height: float,
    labels: Sequence[SegmentLabel],
    inside_font: float,
    outside_font: float,
) -> None:
    """Write the label of every segment of one bar, inside or above it.

    A label is written inside its segment, bold on a white box, if its box
    fits into the segment. Otherwise it is written above the bar with an arrow
    that points at the segment. Outside labels of one bar are spread so that
    they do not overlap. The y axis must be inverted (first bar on top) and
    the gap above the bar must hold one line of ``outside_font``.

    Parameters
    ----------
    ax:
        The axes of the bars; its limits must be final.
    position:
        The y of the bar centre, in data units.
    bar_height:
        The height of the bar, in data units.
    labels:
        The segments, left to right; segments of width 0 get no label.
    inside_font:
        The font size of labels inside a segment, in points.
    outside_font:
        The font size of labels above the bar, in points.
    """
    figure = ax.figure
    # Drawing once gives every text a measurable extent.
    figure.canvas.draw()
    to_points = 72.0 / figure.dpi
    outside: list[tuple[SegmentLabel, float]] = []
    for label in labels:
        if label.width <= 0:
            continue
        x0, _ = ax.transData.transform((label.left, position))
        x1, _ = ax.transData.transform((label.left + label.width, position))
        text = ax.text(
            label.left + label.width / 2,
            position,
            label.text,
            ha="center",
            va="center",
            fontsize=inside_font,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"},
        )
        box = text.get_window_extent()
        if label.force_outside or box.width > INSIDE_FILL * abs(x1 - x0):
            text.remove()
            probe = ax.text(0, 0, label.text, fontsize=outside_font)
            width = probe.get_window_extent().width * to_points
            probe.remove()
            outside.append((label, width))
    if not outside:
        return
    _, top = ax.transData.transform((0, position - bar_height / 2))
    _, centre = ax.transData.transform((0, position))
    rise = abs(top - centre) * to_points + outside_font * 0.9
    placed: list[float] = []
    right = float("-inf")
    for label, width in outside:
        x, _ = ax.transData.transform((label.left + label.width / 2, position))
        target = x * to_points
        start = max(target - width / 2, right + LABEL_GAP_POINTS)
        placed.append(start + width / 2)
        right = start + width
    x_end, _ = ax.transData.transform((ax.get_xlim()[1], position))
    overflow = right - x_end * to_points
    if overflow > 0:
        placed = [x - overflow for x in placed]
    for (label, _), x in zip(outside, placed, strict=True):
        anchor = label.left + label.width / 2
        x_anchor, _ = ax.transData.transform((anchor, position))
        ax.annotate(
            label.text,
            (anchor, position - bar_height / 2),
            xytext=(x - x_anchor * to_points, rise - abs(top - centre) * to_points),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=outside_font,
            arrowprops={
                "arrowstyle": "-|>",
                "lw": 0.6,
                "mutation_scale": 6,
                "shrinkA": 1,
                "shrinkB": 0,
                "color": "black",
            },
        )
