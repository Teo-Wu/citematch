# Gap set: 300 synthetic twins of silver dev references (2026-11-08)

The synthetic-versus-real gap set. 300 references of the silver **dev**
split (the donors of `../profiles/`; the test split is never read) are drawn
per class in the shares of the synthetic targets (`../targets/`). The gold
work of each is rendered again from the local index with the noise profile
of another donor of its class (never the reference itself) and masked the
same way as the synthetic set. Scoring the twins and the 300 real strings on
the same works measures how far the synthetic strings are from real ones.
Producer: `tools/dataset/GenerateSynthetic.py --twins 300`, rules in
`module/citematch/evaluation/synthetic.py`. Seed 42; no request, no language
model; a second run gave the same bytes in every file.

## Command

```
CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/GenerateSynthetic.py --twins 300 \
    --targets runs/2026-11-08-synthetic/targets \
    --profiles runs/2026-11-08-synthetic/profiles \
    --out runs/2026-11-08-synthetic/twins
```

## Files

The layout of `../generated/`, all entries present, so there is no
`hidden.jsonl`:

- `in/<year>/synth.jsonl`: the twins, entry ids `twin-NNNN#bK`.
- `gold/labels.jsonl`, `gold/expected.jsonl`: the gold work of each twin
  (the silver gold work of its source).
- `strata.jsonl`: `class` is `<type>|unbinned|present`.
- `records.jsonl`: donor, style and applied features, and the silver entry
  as `source`.
- `sources.jsonl`: twin entry id, silver entry id, work id and class.
- `silver_entries.txt`: the 300 silver dev entry ids, for scoring the real
  strings (their input and labels are in the silver dev split).
- `counts.json`, `manifest.json`.

## Counts

journal 156, conference 27, arxiv_preprint 27, book_chapter 23, report 23,
thesis 22, software_data_web 22 (the largest-remainder split of 300 in the
shares 1042 : 180 : 178 : 150 : 150 : 150 : 150).

## Real against twin, measured the same way

The features of the real strings (from `../profiles/profiles.jsonl`) and of
the twins (measured again with the profile measurement), real / twin:

| feature | values |
| --- | --- |
| title | verbatim 122 / 142, case changed 82 / 82, missing 86 / 61, word edits 6 / 7, formula 2 / 5, truncated 2 / 3 |
| venue | abbreviated 121 / 95, full 76 / 87, dropped 36 / 63, macro lost 25 / 13, no gold 42 / 42 |
| first author | initials first 157 / 172, surname first 76 / 63, full name 62 / 52, other 5 / 13 |
| et al. | 35 / 20 |
| year present | 266 / 270 |

Median length: 144.5 characters real, 147.5 twin. The twins show the title
more often (the donors of a class are drawn without regard to the form of
the source) and lose fewer venues to a macro. An abbreviated real venue such
as `JCAP` cannot be reproduced from the OpenAlex name, so the twin writes
the ISO 4 form or the full name.

## Example pairs (real, then twin)

- `K. W. Tsang, A. Ghosh, ... and C. Van Den Broeck, “A morphology-independent
  search for gravitational wave echoes ...,” Phys. Rev. D 101 no. 6, (2020)
  064012`
- `K. W. Tsang, A. Ghosh, ... and C. Van Den Broeck, "A morphology-independent
  search for gravitational wave echoes ...," Phys. review. D/Physical review.
  D., vol. 101, 2020.`
- `G. X. Ni, A. S. McLeod, ... and D. N. Basov, Fundamental limits to graphene
  plasmonics, Nature 557, 530 (2018).`
- `G. Ni, A. S. McLeod, ... and D. N. Basov, "Fundamental Limits to Graphene
  Plasmonics," Nature, vol. 557, pp. 530–533, 2018.`

## Regenerated 2026-11-15 (review round 2, S-5 and S-5b)

The set was regenerated with the final rendering code before any chain run of
`runs/2026-11-15-synthetic-run/` and after its expectations were committed:
slash venue names keep their first alternative (S-5), and Cyrillic and Greek
name parts are transliterated with a fixed BGN/PCGN-style table (S-5b; CJK and
other scripts unchanged). 17 entries changed; their ids are in
`changed-2026-11-15.txt`. Targets, donors and labels are unchanged. The examples
above show the first rendering.
