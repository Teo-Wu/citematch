# Full index build, schema v7 (2026-10-18)

The full OpenAlex index rebuilt on the downloaded corpus
`<openalex-root>/works-v6` (release of 2026-10-14, 464,765,485
works; download record `runs/2026-10-17-openalex-download-v6`). The build ran at
commit `7e828e2` with `SCHEMA_TAG` v7. The old index `6ce18246` was deleted
before the build.

```
sh runs/2026-10-18-index-build-v7/run.sh <workdir>
```

which runs `.venv/bin/snakemake -c 15 results/index -d <workdir> --configfile
<workdir>/config.yaml` with `config.yaml` (the dev207 config with `openalex`
pointing to `works-v6` and `index_threads: 15`).

- Start 2026-10-17 23:22:10, end 2026-10-18 00:59:18, elapsed 1:37:08.
- Index key `634d4392061c3d7ca69e50e3bf96ab0f5072d3d386127442671f75e6b0c47538`.
  Index size 129 GB.
- Read, duplicates dropped, indexed: 464,765,485, 0 duplicates.
- The index is made read-only after the build, except the two tantivy lock
  files, which tantivy must open writable.

## Phase times

From `logs/snakemake.log` and `benchmarks/`, in seconds:

| Phase | Seconds | Source |
|---|---|---|
| Corpus hash | 10.45 | `benchmarks/corpus_hash.tsv` |
| Index rule, wall time | 5817.4 | `benchmarks/index.tsv` (max RSS 26.5 GB) |
| Index documents | 3115.6 | index rule minus builder (derived) |
| Builder pass 1 | 102.6 | log line `pass 1` |
| Builder pass 2 (indexing) | 1895.2 | log line `pass 2` |
| Commit | 73.5 | log line `commit done` at 2071.3 cumulative, minus pass 1 and 2 (derived) |
| Final merges | 630.5 | log line `merges done` at 2701.8 cumulative, minus commit (derived) |

The builder total is 2701.8 s. The derived values are differences of the logged
cumulative times. The timings are orientation only.

The download and projection of the corpus is not part of this run. Its time is
taken from the download record: started 20:58:15, finished 23:20:21 on
2026-10-17, 8526 s.

## Files

- `logs/snakemake.log`: the Snakemake log. The host and user lines of the
  header are redacted as in the other records.
- `logs/df.log`: the free-space sampling taken during the build (287 GB free
  at the start, 68 GB at the end of the sampling).
- `benchmarks/`: `corpus_hash.tsv`, `index.tsv`.
- `config.yaml`: the config of the run.
- `phases.json`: the phase list for the figure, from the table above and the download record.
- `run.sh`: the command above.

## Figure

`phases.json` lists the phases of the table above in the form that
`tools/plots/PlotThesis.py index-build` reads (the two builder passes and the
corpus hash are exact, "index documents" is derived and marked so; commit and
final merges are one phase of 704.0 s). The first phase, download and
projection, is 8526 s from the start and end times in
`runs/2026-10-17-openalex-download-v6/README.md` and is marked as approximate.
The command is

```
tools/plots/PlotThesis.py index-build \
  --phases runs/2026-10-18-index-build-v7/phases.json --out indexbuild.pdf
```
