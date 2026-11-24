"""Write the list of dev207 references whose text carries no title, by hand.

This tool is not part of the pipeline. It wrote ``data/dev207/no-title.jsonl``
once. A reference belongs to the list if its text names no title of the cited
paper, so that title retrieval cannot find the gold work whatever the
extractor. The figures of the thesis exclude these references from the
denominator of recall and accuracy, the same set for every extractor.

The ids are the entries that the title_bm25 retrieval of the Llama-3.3-70B
run skipped because extraction gave no title. Each was read by hand, and the
reason below says what the text carries instead of a title:

- ``journal_ref_only``: authors and a journal reference.
- ``author_year``: authors and a year, perhaps with "preprint" or "arXiv".
- ``authors_only``: authors without a year.
- ``container``: authors and the name of a conference or proceedings volume.

The other extractors differ from this set only through their own errors:
Gemma-4-26B-A4B also skips two references that name a book or proceedings
volume, and GROBID 0.8.2 skips five references that do carry a title and
searches three of this list with the venue as title. The tool checks that
the skipped entries of the run and the reasons below are the same set, so a
changed run cannot silently change the list. Running it twice gives
identical bytes.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

REASONS = {
    "quant-ph/0502077#9ba14143b91f52b7690b83b8b4852a0c081ffbee": "author_year",
    "quant-ph/0504108#80a339a624db37da8b5e5afc754343367929ec80": "authors_only",
    "quant-ph/0504051#664d3bc3890fe019ba9697f042b06e32e275cdbc": "authors_only",
    "quant-ph/0505151#43f8736d53c7571b74c358111eb17f0c3071e5da": "author_year",
    "quant-ph/0506170#f2359c647937f9593c7c12ccb5ff986de9dc04ec": "journal_ref_only",
    "quant-ph/0509049#6c3fc8a8738bc777e62f9bf1aa2682e14b10e851": "journal_ref_only",
    "quant-ph/0510132#8e3ba5b50f11d0b95fe1a006479a3039473ac615": "authors_only",
    "quant-ph/0510064#5adff2bea3dc31d9ed4e3d682537aa305ec6e68e": "authors_only",
    "quant-ph/0511178#628f4da4c67bb8ba35495c4f11dc26eba3ee48a4": "author_year",
    "quant-ph/0511103#2f0a247ebb67433d79e8a978eae66284508e2b38": "authors_only",
    "quant-ph/0511065#085dead40305d01a5d0a0f3f7b7e76466c192cd4": "container",
    "1202.2639#2990f5033b9d2df9f2f37fb83dc7ac4dd2023988": "journal_ref_only",
    "1202.5518#e20c7e888b3301ea94e08507b93c3ba8a3ccb6fb": "author_year",
    "1203.3096#b4bc9443e5077b5962d742b68216ab2bc54d7fe1": "journal_ref_only",
    "1203.6149#c95487fe1f5b6a3b81c5ede8a732b21821499665": "author_year",
    "1204.0565#46d66fc7b7ec2e5b8ebe24ff3b3b64a59ad677a4": "author_year",
    "1204.6271#a1eb94176f5c7614f5544fdb5cea2140c40ad69e": "journal_ref_only",
    "1205.1850#7e188ed18026e455a6166ad58c24c8360000c944": "container",
    "1206.6253#29d62d71dc89e2f8d43ce4adda7e13c798d79710": "author_year",
    "1209.0119#5dd8d4fb3e6413fe595d9876c2f877dbc739701b": "journal_ref_only",
    "1210.5681#273208810e3a3ba094015671581493a3c1a582a8": "journal_ref_only",
    "1211.0933#16de32047ac237e4342ca4df01bd47680ea6007c": "author_year",
    "1212.1945#17c6cb08de6d87c63606509b868db4d183745900": "container",
    "1802.05996#2358634986da8c8cc99f95c2824494af90ce633b": "authors_only",
    "1802.07215#39c9f6c308dbce9712c5535a7431791ea6b59e96": "authors_only",
    "1804.01122#232fc1c67412b23c499731e9294a63fc2ef09e33": "journal_ref_only",
    "1804.01697#cd117bac5e9c56a1e651c290f196d73cde4d7b4f": "journal_ref_only",
    "1805.00586#0641fa1b6a1950f06fdb5f14751d1a7a59afb823": "journal_ref_only",
    "1807.08768#5d150a0d03aa0059bdb0d7eff6e1c3a6eba476f3": "author_year",
    "1808.04636#4dbea1111e0944c6d1116b8bdfc6913870349da8": "author_year",
    "1809.06542#8971bb55be8d4470424047cd4d9f8ca3424a62a8": "journal_ref_only",
    "1811.03988#fd9b84a78ba780c75e4cf876ae436a2cd464d9f3": "journal_ref_only",
    "1811.03988#d2d538e115ec0eeb385a339127d037ab936eca41": "journal_ref_only",
    "1812.08821#fce59a41512445a5b07e737e98a4bf6d823aaba7": "author_year",
    "2202.13714#aea973a3efaa99d5dfd209fbc9cbb7d60d6a47d6": "author_year",
    "2205.09767#6e4839af8515195de6e71de1b35b80bb3d901360": "author_year",
    "2209.11783#50cda405b72894421d1550427c7810837ba68653": "author_year",
    "2210.08862#f12be290747e3ff57684d697f013f2b5ac509cab": "author_year",
}


def skipped_entries(retrieve: Path) -> set[str]:
    """Return the entries whose retrieval under ``retrieve`` is not ok.

    Parameters
    ----------
    retrieve:
        The directory of one retrieval variant, holding
        ``<year>/<chunk>/retrievals.jsonl``.
    """
    skipped: set[str] = set()
    for path in sorted(retrieve.glob("*/*/retrievals.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["status"] != "ok":
                skipped.add(record["entry_id"])
    return skipped


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildNoTitleList", description=__doc__)
    parser.add_argument("--retrieve", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser


def main(argv: Sequence[str]) -> int:
    """Check the skipped entries against the reasons and write the list.

    Returns
    -------
    int:
        The process exit code; 1 if the skipped entries and the reasons
        are not the same set.
    """
    args = build_parser().parse_args(argv)
    skipped = skipped_entries(args.retrieve)
    if differing := sorted(skipped ^ REASONS.keys()):
        print(f"skipped and classified entries differ: {differing}", file=sys.stderr)
        return 1
    lines = [
        json.dumps({"entry_id": entry_id, "reason": REASONS[entry_id]}) + "\n"
        for entry_id in sorted(REASONS)
    ]
    args.out.write_text("".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
