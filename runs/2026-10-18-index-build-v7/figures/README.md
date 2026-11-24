# Index build figure

One bar to scale of the six build phases of `../phases.json`; phases too
narrow for a label get an arrow. Drawn by `tools/plots/PlotThesis.py`
(`uv sync --group plots` first), from the repository root:

    PYTHONPATH=module uv run python tools/plots/PlotThesis.py index-build \
        --phases=runs/2026-10-18-index-build-v7/phases.json \
        --out=runs/2026-10-18-index-build-v7/figures/index-build.pdf

sha256 of `index-build.pdf`: `55946389b382597137c89fcea3a11c1006352266d3a68aa0367b4b7e1096c592`
