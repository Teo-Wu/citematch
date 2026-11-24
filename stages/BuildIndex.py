"""Make sure ``results/index`` holds the search index (rule ``index``).

The index is what every search of the pipeline runs against. A reference
can only be found if the index and the query treat text the same way: if the
index stored "Müller" but the query asked for "muller", the work would never
be found, and nothing would report an error. That is why the index fields are
prepared by the same Python code that later turns references into queries.
A fingerprint of that preparation (``get_text_fingerprint``) is part of the
cache key, so when it changes the old index is no longer used. ``SCHEMA_TAG``
in ``core/constants.py`` still covers the layout of the fields.

Building the index takes about two hours, so a finished index is kept in a
cache folder and reused by every later run on the same OpenAlex data.

What this script does:

1. Compute a cache key from the corpus hash, the index schema and the builder
   version. Same data and same code give the same key.
2. If the cache already holds an index under that key, link ``--out-dir`` to
   it and stop. This is the normal case and takes a second.
3. Otherwise build the index (``build_into`` below), store it in the cache
   under the key and link ``--out-dir`` to it.

How a build works (``build_into``):

a. Python reads the OpenAlex data and turns each work into one line of index
   fields: the title as normalised words and as one comparison key, the
   author surnames, the year, the venue words, the DOI and arXiv id, and the
   full record. The normalisation is the same code that turns a reference
   into a query, so both sides match. The lines go to a temporary folder
   ``.index-docs-<key>`` next to the index.
b. The Rust program ``tools/index-builder`` reads only these files and
   writes the Tantivy index.
c. The temporary folder is deleted.

Callchain for a:
    ``write_index_docs`` -> ``prepare_doc_chunk`` (one worker per chunk, in
   ``storage/index_cache.py``) -> ``get_index_fields`` (per work, in
   ``storage/index_store.py``) -> ``tokenise``, ``author_surname`` and
   ``normalise_title`` (all in ``core/text.py``).

If a build is interrupted, the temporary folder stays. The next run with the
same key finds it and only writes the files that are still missing.

Steps a to c run inside this script and not as their own Snakemake rule,
because they are needed only when the cache has no index, and only this
script knows that.

Without ``--cache-dir``, steps 2 and 3 are skipped and the index is built
straight into ``--out-dir``.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from citematch.core.constants import INDEX_DOCS_DIR_PREFIX
from citematch.storage.index_cache import (
    make_cache_key,
    provide_index,
    read_builder_version,
    run_index_builder,
    write_index_docs,
)
from citematch.storage.openalex import read_corpus_hash
from citematch.storage.stage_io import run_stage


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser of this script."""
    parser = argparse.ArgumentParser(prog="BuildIndex")
    parser.add_argument(
        "--openalex",
        type=Path,
        required=True,
        help="an OpenAlex file, or a directory of *.jsonl / *.jsonl.gz chunks",
    )
    parser.add_argument("--corpus-hash-file", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--builder", type=Path, required=True, help="the index-builder binary"
    )
    parser.add_argument(
        "--builder-manifest",
        type=Path,
        required=True,
        help="Cargo.toml of the builder (its tantivy version is part of the key)",
    )
    parser.add_argument(
        "--cache-dir",
        type=_optional_path,
        default=None,
        help="index cache; an empty value means no cache",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="builder threads, and also the processes that write the documents",
    )
    return parser


def _optional_path(text: str) -> Path | None:
    """Turn a command-line value into a path; the empty string is ``None``."""
    return Path(text) if text else None


def run(args: argparse.Namespace) -> int:
    """Run the job of this script with the parsed arguments."""
    corpus_hash = read_corpus_hash(args.corpus_hash_file)
    version = read_builder_version(args.builder_manifest)
    out_dir: Path = args.out_dir

    key = make_cache_key(corpus_hash, version)

    def build_into(index_dir: Path) -> None:
        # Steps a to c of the module docstring. The temporary folder is kept if
        # the build fails, so that the next run with the same key resumes.
        docs = index_dir.parent / f"{INDEX_DOCS_DIR_PREFIX}{key}"
        docs.mkdir(parents=True, exist_ok=True)
        print(f"index: document chunks in {docs}", file=sys.stderr)
        # Step A: perform normalization, writes to the temporary docs folder
        write_index_docs(args.openalex, docs, args.threads)
        # Step B: build the tantivy index, result is in index-cache/{hash}
        run_index_builder(args.builder, docs, index_dir, args.threads)
        # Step C: remove the temporary directory
        shutil.rmtree(docs)

    print(f"index: builder {version}, corpus {corpus_hash}", file=sys.stderr)
    outcome = provide_index(corpus_hash, version, out_dir, args.cache_dir, build_into)
    print(f"index: {outcome.value}", file=sys.stderr)
    return 0


def main(argv: Sequence[str]) -> int:
    """Parse ``argv``, run the job and return the process exit code."""
    return run_stage(__file__, build_parser(), run, argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
