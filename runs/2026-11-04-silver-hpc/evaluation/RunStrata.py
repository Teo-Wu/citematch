"""H6b: stratified scoring of the silver test and dev splits by era and year.

Runs ``tools/evaluation/EvaluateStrata.py`` once per slice (all, era <=2022,
era >=2023 and each year with at least 20 entries) and per split, from the
decisions of ``chain-<split>``. The slice filters the strata file and the
joint entries of the real distribution; the era slices use the distribution
of that era (``by_era`` of ``classify/M/report.json``). Output goes to
``runs/2026-11-04-silver-hpc/evaluation/strata-<split>-<slice>.{json,txt}``.
Run from the repository root root with ``python3`` (it calls ``uv run``).
"""

from __future__ import annotations

import glob
import gzip
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

R = Path("runs/2026-11-04-silver-hpc")
OUT = R / "evaluation"
CT = "chain_exact_title+title_bm25+biblio"
MIN_YEAR_ENTRIES = 20
ERAS = {"le2022": "<=2022", "ge2023": ">=2023"}


def main() -> None:
    report = json.loads((R / "classify/M/report.json").read_text())
    joint = [
        json.loads(line)
        for line in gzip.open(R / "classify/M/entries.jsonl.gz", "rt")
    ]
    meta = {
        json.loads(line)["entry_id"]: json.loads(line)["year"]
        for line in (R / "silver/silver_meta.jsonl").open()
    }
    tmp = Path(tempfile.mkdtemp(prefix="h6b-"))
    dists = {}
    for tag, era in ERAS.items():
        body = report["by_era"][era]
        path = tmp / f"dist-{tag}.json"
        path.write_text(json.dumps({k: body[k] for k in ("form", "identifier", "rule_target")}))
        dists[tag] = path
        with gzip.open(tmp / f"joint-{tag}.jsonl.gz", "wt") as out:
            for row in joint:
                if row["era"] == era:
                    out.write(json.dumps(row) + "\n")
    for split in sys.argv[1:]:
        c = R / f"chain-{split}"
        strata = [json.loads(x) for x in (c / "input/strata.jsonl").open()]
        years = Counter(meta[s["entry_id"]] for s in strata if s["class"] != "N2")
        slices = {"all": (strata, None), }
        for tag, era in ERAS.items():
            slices[tag] = ([s for s in strata if s["axes"].get("era") == era], tag)
        for y, n in sorted(years.items()):
            if n >= MIN_YEAR_ENTRIES and y != 1998:
                slices[f"y{y}"] = (
                    [s for s in strata if s["class"] != "N2" and meta[s["entry_id"]] == y],
                    None,
                )
        for name, (rows, era) in slices.items():
            sp = tmp / f"strata-{split}-{name}.jsonl"
            sp.write_text("".join(json.dumps(s) + "\n" for s in rows))
            p = c / "pipeline"
            ents = glob.glob(f"{p}/prep/*/{split}/entries.jsonl") + glob.glob(f"{p}/prep/*/n2/entries.jsonl")
            decs = glob.glob(f"{p}/{CT}/*/{split}/decisions.jsonl") + glob.glob(f"{p}/{CT}/*/n2/decisions.jsonl")
            g = c / "input/gold"
            e = c / "evaluation"
            cmd = [
                "uv", "run", "--frozen", "python", "tools/evaluation/EvaluateStrata.py",
                "--entries", *sorted(ents), "--decisions", *sorted(decs),
                "--labels", str(g / "labels.jsonl"), "--classes", str(g / "version_classes.jsonl"),
                "--buckets", str(e / "buckets.jsonl"), "--strata", str(sp),
                "--distribution", str(dists[era] if era else R / "classify/M/report.json"),
                "--duplicate-classes", str(g / "duplicate_classes.jsonl"),
                "--joint-entries", str(tmp / f"joint-{era}.jsonl.gz" if era else R / "classify/M/entries.jsonl.gz"),
                "--works", str(e / "works-extended.jsonl.gz"),
                "--out", str(OUT / f"strata-{split}-{name}.json"),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            (OUT / f"strata-{split}-{name}.txt").write_text(res.stdout)
            print(split, name, len(rows), res.returncode, res.stderr[-300:], flush=True)


if __name__ == "__main__":
    main()
