# Per-step retrieval latency on the v7 index (2026-10-18)

Per-reference latency of the three retrieval steps `exact_title`,
`title_bm25` and `biblio` on dev207 against the index
`634d4392061c…` (OpenAlex release 2026-10-14, works-v6), measured with
`tools/evaluation/RuntimeLatency.py` (chunk T119) at code commit `bc1baab`. The measurement is an
orientation about this machine at this time, not a benchmark and not a basis
for any scaling claim. An earlier record (removed on 2026-10-18)
used an older index and also timed extraction and a worker sweep; neither is
repeated here.

## Protocol

Same as the grid of the earlier (removed) record: one process, one worker (N=1), the
step functions timed in one process, a cold probe and 5 untimed warm-up
queries per retriever (the first measured entries), page cache not dropped,
one run per retriever. The extractions are the stored Gemma extractions of
the dev207 rerun (copied to `inputs/gemma/`, kind `citations`), so extraction is not timed
here. The earlier record timed extraction only live, which needs the LLM
endpoint; no call was made (`SCADS_API_KEY` unset), so there is no new
extraction latency. Retrieval-time `top_k` is 50, guard on (config of the
`inputs/config/gemma-<step>.yaml`).

Machine: AMD Ryzen 9 PRO 7940HS, 16 threads, 30 GB. Two measurements with
the same protocol and the same `run.sh` (`TAG=under-load` for the first):

- Second, idle (`out-idle/`, the one to cite): load average before 0.13 (1
  min), after 0.97; no other jobs. title_bm25 is single-threaded, so the
  measurement itself adds about 1 to the load.
- First, under load (`out-under-load/`, kept for the record): load average
  before 2.9, right after 13.1, and 7.5 minutes later with the runs ended, so
  other heavy jobs ran during it. Its figures are inflated, see below.

## Result (per reference, milliseconds)

"Executed": the 166 references with a usable title for the two title steps,
the 40 with volume and page for `biblio` (the other references are skipped at
0 s). `compute_total` adds decide and export (about 0.2 ms for exact_title,
0.1 ms for the others). Idle measurement:

| Step | executed | median retrieve | p90 retrieve | mean | median compute_total | p90 compute_total | cold first query |
|---|---|---|---|---|---|---|---|
| exact_title | 166 | 0.32 | 0.53 | 0.34 | 0.56 | 0.78 | 1 ms |
| title_bm25 | 166 | 1050 | 2172 | 1080 | 1051 | 2173 | 725 ms |
| biblio | 40 | 34.3 | 56.0 | 36.8 | 34.5 | 56.3 | not recorded |

Wall time of the runs: 0.11 s, 186.0 s and 1.50 s. The earlier (removed) record
measured title_bm25 at N=1 with about 0.98 s per reference (203 s over 207),
so the v7 index costs about the same (median 1.05 s).

Under load (first measurement): retrieve median/p90 0.56/0.93 ms, 1580/4396
ms and 38.5/61.7 ms; title_bm25 wall 356.5 s. Under load the title step was
1.5 times slower and the tail longer; the idle values replace it.

## Added time per step in the chain on dev207

The chain `exact_title`, `title_bm25`, `biblio` sends to each step only the
references the earlier steps left undecided (207, 54, 41). The sets come from the stored
alone decisions of the dev207 rerun (`inputs/gemma/<step>/`), the times from this record (`chain.py`,
`chain-added-idle.csv`). References without a title cost 0 s.

| Step | references in | added time (s), idle | mean ms per reference in | p90 ms | added (s), under load |
|---|---|---|---|---|---|
| exact_title | 207 | 0.09 | 0.44 | 0.8 | 0.16 |
| title_bm25 | 54 | 17.3 | 320 | 1414 | 35.2 |
| biblio | 41 | 0.46 | 11.1 | 44.2 | 0.51 |
| chain (sum) | 207 | 17.8 | 86 | | 35.8 |

`title_bm25` is 97 % of the chain's time. The idle sum (17.8 s) agrees with
the 19.2 s of the chain run in the dev207 rerun, so cache warmth does not matter here: the entries the chain sends to title_bm25
are cheaper on average (320 ms) than all 166 titled references (1080 ms).
Median and p90 over the references in the chain are skewed by the many 0 s
entries (references without a title).

## Files

- `run.sh`: the three measurements and the summary. Needs `inputs/` (Gemma
  extractions, configs and alone decisions copied from the dev207 rerun) and the index cache entry (read-only except lock files).
- `out-idle/`, `out-under-load/`: run files (JSONL) and logs of the tool.
- `summary-idle.json`, `summary-under-load.json`: `RuntimeLatency.py summarize` over the three runs (it
  reports p95, not p90, and the 95 % bootstrap interval of the median).
- `stats.py`, `step-latency-<tag>.csv`: median, p90, mean and sum per step from the
  run files (`.venv/bin/python stats.py out-idle > step-latency-idle.csv`).
- `chain.py`, `chain-added-<tag>.csv`: added time per step in the chain
  (`python3 chain.py out-idle inputs/gemma`).
- `load-before-<tag>.txt`, `load-after-<tag>.txt`: `uptime` of the machine.

## Thesis figure

`tools/plots/PlotThesis.py latency` draws the latency figure of the thesis from
`out-idle/`: per step the median and the 10th to 90th percentile of
`compute_total` over the executed references (166, 166 and 40), on a log axis.
It was regenerated on this record (chunk T120) with

```
.venv/bin/python tools/plots/PlotThesis.py latency \
  --record runs/2026-10-18-runtime-latency-v7 --out latency.pdf
```

Extraction is not drawn, because this record does not time it.
