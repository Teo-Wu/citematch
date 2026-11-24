# Fabricated absent works of the synthetic set, 2026-11-08

The cited works of the 994 absent entries of the synthetic reference set. Each
one is a work that does not exist, so the expected answer of its reference is
`unlinked`; no work is hidden from the index and the pipeline is unchanged.
Producer: `tools/dataset/FabricateAbsent.py`, with the rules in
`module/citematch/evaluation/fabricate.py`. Seed 42. The index was opened
read-only. The language model was asked once (with the key from
`SCADS_API_KEY`); every answer is in `llm-cache/`, and two cache-only reruns
gave the same bytes in every file.

## Commands

The language-model run:

```
SCADS_API_KEY=... CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/FabricateAbsent.py \
    --targets runs/2026-11-08-synthetic/targets \
    --cache runs/2026-11-08-synthetic/fabricated/llm-cache \
    --out runs/2026-11-08-synthetic/fabricated \
    --endpoint <service address> --workers 8
```

The cache-only rerun that wrote these files is the same command without
`--endpoint` and without the key.

## How a work is made

Each absent target of `../targets/` is a slot with its class and bin; its
target work is the seed T.

- Donor work U: a keyed choice among the pool works of the same class
  (`../targets/pool.jsonl`) that are no target, have a year and have another
  first-author surname than T. The fabricated work takes U's authors, year,
  venue and volume.
- Pages: U's first page gets a keyed new number of the same shape (prefix
  and zero padding kept, between half and one and a half times the old value,
  never the old value); a last page keeps U's page count. A draw is repeated
  while the index holds a work with the same venue, volume, first page and a
  first author who shares a surname reading with U's, as found by the
  bibliographic lookup of the metadata step (with U's year and with no year).
- Identifiers: a DOI or arXiv id only if U has one, so that absent and
  present strings lose the same kinds of text to the masking. The DOI keeps
  U's registrant prefix and gets new digits (a suffix with fewer than four
  digits gets four digits appended); the arXiv id keeps its year and month,
  and its sequence number starts with a 9. A draw is repeated while the index
  knows the identifier. The generator masks them away like real ones.
- Title: the model `google/gemma-4-26B-A4B-it` (the default extractor's
  model on the ScaDS.AI service, temperature 0) rewrites T's title. The title
  is kept if its closeness to the whole index lands in the slot's bin (B0
  below 0.5, B1 from 0.5 to below 0.8). Closeness is the highest content-word
  Jaccard with the exact-title matches and the 50 best BM25 hits; nothing is
  left out, so T itself counts and a paraphrase of T is caught.
  1. First request, system message (the user message is T's title):
     "You write titles of scientific papers. Given the title of a real
     paper, write the title of a different paper that could plausibly appear
     in the same field: same research area, similar length and style, but a
     different specific topic, method or result. Do not paraphrase the given
     title. Answer with one JSON object {"title": "..."} and nothing else."
  2. Second request, when the first title misses the bin: the same message
     plus one fixed sentence. B0: "Share at most one content word with the
     given title." B1: "Keep about half of the content words of the given
     title and replace the others so that it names a different study."
  3. Fallback, when the second title misses too: up to 20 keyed word
     substitutions of T's title with content words of other titles of the
     class. B0 replaces every content word (and lengthens a title to at least
     three content words); B1 keeps two thirds of them (a title with fewer
     than three keeps all and gets one word appended).

## Files

- `fabricated.jsonl`: one row per slot in entry order: entry id, class, bin,
  `seed_work` (T), `donor_work` (U), `path` (`first_prompt`,
  `second_prompt` or `fallback`), the closeness and nearest neighbour of the
  kept title, every attempt with its title, closeness, neighbour and bin
  test, the page check and the fabricated `work`.
- `counts.json`: slots per path, overall and per class and bin, and the
  redraw counts.
- `manifest.json`: seed, model, prompts, commit, corpus hash, input and
  output hashes.
- `llm-cache/`: the 1,394 raw answers (994 first and 400 second requests),
  in the answer-cache layout of the extraction step.

## Counts

| path | B0 | B1 | all | share |
| --- | ---: | ---: | ---: | ---: |
| first request | 317 | 277 | 594 | 59.8 % |
| second request | 62 | 110 | 172 | 17.3 % |
| fallback | 118 | 110 | 228 | 22.9 % |
| all | 497 | 497 | 994 | |

- No answer was unusable (every answer was one JSON object with a title).
- First titles: 525 had closeness below 0.5, 457 from 0.5 to below 0.8 and
  12 at or above 0.8; none of these 12 near-identical neighbours was T.
- Fallback: 220 slots took the first substitution, 7 the second, 1 the
  third. Per class: journal 115, software 25, arXiv 24, conference 21,
  report 18, chapter 13, thesis 12.
- Pages: 573 works have a first page and 527 a volume; 453 allow a
  bibliographic lookup. 2 page draws were repeated. In 140 slots the index
  holds a work of another venue with the same volume, page and first-author
  surname; these are counted, not avoided.
- Identifiers: 837 works have a DOI and 202 an arXiv id; 40 identifier draws
  were repeated because the index knew the first draw.

## Examples

- `synth-0000#b2` (journal, B1, first request): T "Characterization of the
  gravitational wave emission of three black holes" is rewritten to
  "Numerical relativity simulations of binary black hole mergers with high
  mass ratios" (closeness 0.7).
- `synth-0000#b0` (journal, B1, second request): the first title "On the
  Symplectic Geometry of Moduli Spaces of Riemann Surfaces" was
  near-identical to an indexed work (0.83); the second, "On Symplectic
  Structures of Compact Riemann Surfaces", lands at 0.6.
- `synth-0002#b6` (report, B0, second request): "Electromagnetic production
  of hypernuclei in the S-shell: A new investigation at MAMI" (0.33), after a
  first title at 0.5.
- `synth-0000#b7` (journal, B1, fallback): both model titles were too far
  from every indexed work (0.28, 0.30); the substitution "The study of
  gradient eikonal and gross β-radioactivity of some grain vegetables and
  medicinal plants in plagiarism modern systems and stealth culture in
  Ararat Valley" lands at 0.57.

## Limitations

- The absent cases are constructed and their titles are written by a
  language model or by word substitution. The 228 fallback titles read as
  word salad, which a human, and perhaps the extractor, can tell from a real
  title.
- The title and the authors come from different works, so a title may not
  fit its authors or venue (a Polish astronomy title with Korean authors).
- The fabricated work carries U's authors, year and venue. A title-less
  metadata search can therefore still find U itself, which would be a wrong
  link, not a missed absent case.
- A few model titles carry LaTeX whose backslash commands were lost in the
  JSON answer (for example "$ heta$"); they are kept as written.
