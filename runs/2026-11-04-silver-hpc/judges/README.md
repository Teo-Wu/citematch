# Judge sheets of stage H5a

- `hand288/`: the 288 items of the judged stratum (`hand/sheet.jsonl`,
  copied unchanged). Blind: raw string only. Key: `hand/key.jsonl`. Process
  as in R7 of the POC (`runs/2026-11-03-silver-poc/`): three judges, local
  search tool, one verdict file each, merge with `tools/dataset/HandStratum.py
  merge`.
- `silvercheck100/`: 100 silver entries for the label-correctness check, 71
  from the era `<=2022` and 29 from `>=2023` (proportional, seed 42,
  `random.Random(42)` over the sorted entry ids of each era, then shuffled).
  The sheet shows the masked string and the metadata of the claimed gold work
  (framing of the dev207 gold check, `data/dev207/gold-check/README.md`, with
  the verdicts `correct`, `version-of`, `wrong`, `unsure`). The POC had no
  silver label check, so this framing is new. The key (`keys/
  silvercheck100_key.jsonl`: entry, era, class, label source and automatic
  check result per item) is not to be read by judges.
- `keys/`: keys that judges must not read.
- `BuildJudgeSheets.py`: rebuilds the sheets (needs `labelcheck/results.jsonl.gz`
  and the local index); output is deterministic.

Each judge writes `judges/<sheet>/judge<X>.jsonl` (see its `JUDGE_README.md`).
The silver estimate of the label error rate is `wrong / answered` with a Wilson
interval, with `version-of` counted as right (scoring is version-aware) and
also reported apart; the era shares are weighted back to the silver set.
