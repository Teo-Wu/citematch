# Exact bibliographic lookup on the title-less references (2026-10-18)

The dev207 references without a title, looked up by the volume and first page
of their reference text in the index of the 2026-10-14 release (chunk T141,
tool `tools/evaluation/EvaluateTitleless.py`). An entry is linked only if
exactly one work passes the lookup; otherwise it abstains. Scoring uses the
gold alias map of `runs/2026-10-18-gold-coverage-v6/alias-map/` and the buckets
of the new index, `inputs/buckets.jsonl` (copied from the dev207 rerun).

## What was run

- Extractions: the stored LLM answers only. Llama-3.3-70B from
  `data/dev207/llm-cache`, Gemma-4-26B-A4B from the cache committed in
  `runs/2026-10-18-dev207-final/inputs/llm-cache-gemma` (byte-identical
  to `<openalex-root>/run-gemma/llm-cache`, checked with
  `diff -r`; no new cache copy was needed). `SCADS_API_KEY` is unset and no
  endpoint is configured, so a cache miss cannot be answered. Llama ran with
  `max_error_ratio: 0.0` and had no error. Gemma has one cached malformed
  answer (`malformed_extraction`, entry `1802.05996#2358634986...`), so its
  ratio is 0.05; `run.sh` fails if any other error kind occurs.
- Index: `index-cache/634d4392...` (read only), guardrail of the lookup on
  (`retrieve_biblio_candidates`, as in the pipeline).
- Command: `run.sh`. Configs in `config/`. The numbers of this first variant
  come from the tool at commit `3edcb37`; at later commits the tool contains
  the multi-location rule of the second variant, so `run.sh` must be run at
  `3edcb37` to reproduce them (code commit named in `run.sh`).
- Buckets: both variants were first scored with the buckets of the earlier
  index (`runs/2026-10-18-dev207-biblio/inputs/buckets-all5.jsonl`)
  and were rescored with the new `buckets.jsonl` (2026-10-18). Nothing changed:
  every count and `titleless.json` (first variant, rescored with the tool at
  `3edcb37`) and `multi-abstain/` (rescored at the current commit) are identical.
  The scripts now name the new buckets.

## Layout

- `extractions/<model>/<year>.jsonl`: the extractions that were searched.
- `titleless.txt`, `titleless.json`: tool output (counts, one record per
  looked-up reference with a candidate).
- `config/`, `run.sh`.

## Result

"Searched" is every reference without a usable title (extraction status
no_result or error). "Eligible" is the tool's "looked up": a volume and first
page were read and an author was kept. Abstained is searched minus linked, so
it includes the references that are not eligible.

| | Llama | Gemma |
|---|---|---|
| searched | 38 | 41 |
| eligible | 13 | 14 |
| with a candidate | 8 | 10 |
| linked | 8 | 10 |
| correct | 6 | 6 |
| wrong | 2 | 4 |
| abstained | 30 | 31 |
| gold work among candidates | 6 | 6 |
| fuzzy search, chosen guard (correct / wrong) | 5 / 0 | 6 / 3 |

The fuzzy numbers are from an earlier record (removed on 2026-10-18) on the earlier
release (and without the alias map), where Gemma had 40 searched because the
malformed answer was not counted. Release and scoring differ, so the
comparison is indicative only.

Definitions. "Searched" counts the references without a usable title in the
extraction (status no_result or error): 38 for Llama, 41 for Gemma (40 no_result
plus the one malformed answer). It is a different set from the outcome classes
of the dev207 rerun (`no_title` 32 plus 6 `correct`, 38 per
extractor): that set puts a reference into a class by its final result. For
Llama the two agree (38 = 32 + 6). For Gemma the 41 are the 32 `no_title` (31
no_result and the error), the 6 `correct`, 2 `container` and 1
`extraction_failure` (no_result references whose class is decided by the
container and failure rules, which come first). So Gemma has 38 + 3 = 41, not
a discrepancy. The tool's own report line "abstain" is looked up minus linked
(4 for Gemma), not the table's abstained (searched minus linked).

Plausibility: 6 + 2 + 30 = 38 and 6 + 4 + 31 = 41; eligible (13, 14) is at
most searched; linked equals with-a-candidate, so every candidate list had
exactly one work or none.

## Hand check of every linked entry

Raw string against the linked work (title, venue, volume, page). Every link
is the right paper for the first volume and page of the string. Verdict
"scored wrong" means the tool counted it wrong against the gold.

| Entry | Raw (start) | Linked work | Hand verdict | Scored | Models |
|---|---|---|---|---|---|
| 1202.2639#2990f503 | Raussendorf et al., New J. Phys. 9, 199 (2007) | Topological fault-tolerance in cluster state quantum computation, NJP 9, 199 | right | correct | both |
| 1204.6271#a1eb94176 | Wilde, Hayden, Guha, PRL 108, 140501 (2012) | Information Trade-Offs for Optical Quantum Communication, PRL 108, 140501 | right | correct | both |
| 1210.5681#27320881 | Halvorson, J. Math. Phys. 45 (2004) 4920 | Remote preparation of arbitrary ensembles and quantum bit commitment, JMP 45, 4920 | right | correct | both |
| 1805.00586#0641fa1b | Mostafazadeh, J. Math. Phys. 43, 205 (2002) | Pseudo-Hermiticity versus PT symmetry, JMP 43, 205 | right | correct | both |
| 1811.03988#fd9b84a7 | Osterloh et al. 2002 Nature 416 608 | Scaling of entanglement close to a quantum phase transition, Nature 416, 608 | right | correct | both |
| 1811.03988#d2d538e1 | Maletinsky et al. 2012 Nat. Nanotechnol. 7 320-324 | A robust scanning diamond sensor ..., Nat. Nanotechnol. 7, 320 | right | correct | both |
| quant-ph/0509049#6c3fc8a8 | Anfossi, Giorda, Montorsi, Traversa, PRL 95, 056402 (2005); Anfossi, Boschi, ... | Two-Point Versus Multipartite Entanglement in Quantum Phase Transitions, PRL 95, 056402 | right (first item) | wrong | both |
| 1209.0119#5dd8d4fb | Gottesman, PRA 54, 1862 (1996); Gottesman, Ph.D. thesis (1997) | Class of quantum error-correcting codes saturating the quantum Hamming bound, PRA 54, 1862 | right (first item) | wrong | both |
| quant-ph/0505175#dbea8571 | Milburn, PRA 44, 5401-5406 (1991); see also Milburn, Lorentz invariant intrinsic decoherence (2003) | Intrinsic decoherence in quantum mechanics, PRA 44, 5401 | right (first item) | wrong | Gemma |
| quant-ph/0506170#f2359c64 | Badziag et al., PRL 91, 117901 (2003); Horodecki et al., PRL 93, 170503 (2004); ... | Locally Accessible Information: How Much Can the Parties Gain by Cooperating?, PRL 91, 117901 | right (first item) | wrong | Gemma |

Llama linked the first eight rows (6 correct, 2 wrong); Gemma linked all ten.

## The four wrong links

None is a wrong paper for the string. Each raw string cites several works, the lookup reads
the first volume and page and finds that first work, but the gold label of
the entry is another work of the string. Checked in the index:

- Gottesman: gold is `W4394672652` (Stabilizer Codes and Quantum Error
  Correction, the Ph.D. thesis, second item); linked is the 1996 PRA paper.
- Milburn: gold maps to `W2113621917` (Lorentz invariant intrinsic
  decoherence, the "see also" item); linked is the 1991 PRA paper.
- Badziag: gold maps to `W1977027553` (Locally accessible information and
  distillation of entanglement, PRL 93 item); linked is the PRL 91 paper.
- Anfossi: gold is the old id `W6891905181` (arXiv cond-mat/0503600),
  which the alias map sends to `W2012002860`; in this release that is
  "Single-site entanglement at the superconductor-insulator transition in
  the Hirsch model" (PRB 73), not a paper of the string. I take the gold to
  be the second item of the string (the Anfossi, Boschi, Montorsi, Ortolani
  paper) and the alias target to be doubtful, but did not verify this
  further. Linked is the first item, the Giorda paper.

So the 2 / 4 wrong counts are a property of multi-citation strings with one
gold label, not of the lookup finding wrong papers. The lookup cannot tell
which item of such a string the gold label means.

## Second variant: abstain on multi-location references (T149)

Commit `683fff6` makes the lookup abstain when the raw string holds two or
more distinct volume and first-page locations (decision in
found on dev207, so test89 confirms). The
first variant above stays unchanged. This variant reuses its stored
extractions (no model call, `SCADS_API_KEY` unset), same index and alias map;
command `run-multi-abstain.sh` (code commit `683fff6`), output in `multi-abstain/`.

| | Llama | Gemma |
|---|---|---|
| searched | 38 | 41 |
| eligible | 12 | 13 |
| with a candidate | 8 | 9 |
| linked | 8 | 9 |
| correct | 6 | 6 |
| wrong | 2 | 3 |
| abstained | 30 | 32 |

Only one link changed: Badziag (`quant-ph/0506170#f2359c64`, Gemma) now
abstains, because its string holds PRL 91, 117901 and PRL 93, 170503. The
other three multi-citation strings are still linked, because the parser finds
no second location in them: Gottesman's second item is a thesis without volume
and page, Milburn's second item has none either, and the stored Anfossi raw
string is cut off after the second author list. So the rule removes 1 of the 4
wrong Gemma links and none of the 2 wrong Llama links, with no loss of correct
links. Tuning the rule to catch the others would need the second item to be
recognised without a volume and page, which is a different rule and was not
tried.
