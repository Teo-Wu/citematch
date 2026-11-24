"""The colour palette of every figure of the thesis: seaborn's ``crest``.

The figure tools in ``tools/plots/`` take their colours from here when they
are called with ``--palette crest``. The colours are fixed values, so that the
same input gives the same figure on every machine whether or not seaborn is
installed. ``CREST`` holds the 256 colours of seaborn's ``crest`` colormap
(seaborn 0.13.2, matplotlib 3.11.2), sampled once with
``to_hex(colormap(i / 255))`` for ``i`` in 0 to 255, where ``to_hex`` is from
``matplotlib.colors`` and ``colormap`` is
``seaborn.color_palette("crest", as_cmap=True)``. ``crest(n)`` picks colours
from it exactly as ``seaborn.color_palette("crest", n)`` does: at the interior
points ``linspace(0, 1, n + 2)[1:-1]`` of the colormap, light to dark.
"""

CREST = (
    "#a5cd90", "#a4cc90", "#a3cc91", "#a2cb91", "#a0cb91", "#9fca91",
    "#9eca91", "#9dc991", "#9cc891", "#9bc891", "#9ac791", "#99c791",
    "#98c691", "#96c691", "#95c591", "#94c591", "#93c491", "#92c491",
    "#91c391", "#90c391", "#8fc291", "#8ec291", "#8dc191", "#8bc191",
    "#8ac091", "#89bf91", "#88bf91", "#87be91", "#86be91", "#85bd91",
    "#84bd91", "#82bc91", "#81bc91", "#80bb91", "#7fbb91", "#7eba91",
    "#7dba91", "#7cb991", "#7bb991", "#79b891", "#78b891", "#77b791",
    "#76b791", "#75b690", "#74b690", "#73b590", "#72b490", "#71b490",
    "#70b390", "#6fb390", "#6eb290", "#6db290", "#6cb190", "#6bb190",
    "#6ab090", "#69b090", "#68af90", "#67ae90", "#66ae90", "#65ad90",
    "#64ad90", "#63ac90", "#62ac90", "#62ab90", "#61aa90", "#60aa90",
    "#5fa990", "#5ea990", "#5da890", "#5ca890", "#5ba790", "#5ba690",
    "#5aa690", "#59a590", "#58a590", "#57a490", "#57a490", "#56a390",
    "#55a290", "#54a290", "#53a190", "#53a190", "#52a090", "#519f90",
    "#509f90", "#509e90", "#4f9e90", "#4e9d90", "#4e9d90", "#4d9c90",
    "#4c9b90", "#4b9b90", "#4b9a8f", "#4a9a8f", "#49998f", "#49988f",
    "#48988f", "#47978f", "#47978f", "#46968f", "#45958f", "#45958f",
    "#44948f", "#43948f", "#43938f", "#42928f", "#41928f", "#41918f",
    "#40918f", "#40908e", "#3f8f8e", "#3e8f8e", "#3e8e8e", "#3d8e8e",
    "#3c8d8e", "#3c8c8e", "#3b8c8e", "#3a8b8e", "#3a8b8e", "#398a8e",
    "#388a8e", "#38898e", "#37888e", "#37888d", "#36878d", "#35878d",
    "#35868d", "#34858d", "#33858d", "#33848d", "#32848d", "#31838d",
    "#31828d", "#30828d", "#2f818d", "#2f818d", "#2e808d", "#2d808c",
    "#2d7f8c", "#2c7e8c", "#2c7e8c", "#2b7d8c", "#2a7d8c", "#2a7c8c",
    "#297b8c", "#287b8c", "#287a8c", "#277a8c", "#27798c", "#26788c",
    "#25788c", "#25778c", "#24778b", "#24768b", "#23758b", "#23758b",
    "#22748b", "#22748b", "#21738b", "#21728b", "#20728b", "#20718b",
    "#20718b", "#1f708b", "#1f6f8a", "#1e6f8a", "#1e6e8a", "#1e6d8a",
    "#1e6d8a", "#1d6c8a", "#1d6c8a", "#1d6b8a", "#1d6a8a", "#1d6a8a",
    "#1c6989", "#1c6889", "#1c6889", "#1c6789", "#1c6689", "#1c6689",
    "#1c6589", "#1c6488", "#1c6488", "#1c6388", "#1d6388", "#1d6288",
    "#1d6188", "#1d6187", "#1d6087", "#1d5f87", "#1d5f87", "#1e5e87",
    "#1e5d86", "#1e5d86", "#1e5c86", "#1e5b86", "#1f5b86", "#1f5a85",
    "#1f5985", "#1f5985", "#205885", "#205784", "#205784", "#205684",
    "#215584", "#215583", "#215483", "#225383", "#225283", "#225282",
    "#225182", "#235082", "#235081", "#234f81", "#244e81", "#244e80",
    "#244d80", "#254c80", "#254c7f", "#254b7f", "#254a7f", "#26497e",
    "#26497e", "#26487e", "#27477d", "#27477d", "#27467c", "#27457c",
    "#28457c", "#28447b", "#28437b", "#28427a", "#29427a", "#29417a",
    "#294079", "#294079", "#2a3f78", "#2a3e78", "#2a3d78", "#2a3d77",
    "#2a3c77", "#2a3b76", "#2b3b76", "#2b3a76", "#2b3975", "#2b3875",
    "#2b3875", "#2b3774", "#2b3674", "#2c3574", "#2c3573", "#2c3473",
    "#2c3373", "#2c3272", "#2c3172", "#2c3172",
)


def crest(n: int) -> list[str]:
    """Return ``n`` colours of the crest palette as ``#rrggbb`` strings.

    Raises
    ------
    ValueError:
        If ``n`` is below one.
    """
    if n < 1:
        raise ValueError(f"a palette needs at least one colour, got {n}")
    last = len(CREST) - 1
    return [CREST[min((k + 1) * len(CREST) // (n + 1), last)] for k in range(n)]
