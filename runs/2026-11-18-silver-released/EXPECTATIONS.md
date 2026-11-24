# Expectations for the released-links comparison (written 2026-11-18, before any 2024 number exists)

Written and committed before the export of the unarXive 2024 release was run
and before the citematch drop-in runs. No 2024 link and no drop-in result had
been seen. Numbers of earlier records used below: dev207 full chain (masked)
164 of 207 correct, 11 wrong (79.2 %); unarXive 2022 released links on dev207
103 correct, 7 wrong (49.8 %); test89 full chain (masked) 75 of 89 correct;
silver test part full chain (masked) 19,462 of 28,432 correct (68.5 %).

## What is compared

- **unarXive 2022 released links** (existing, dev207 and test89).
- **unarXive 2024 released links** (new; dev207, test89, silver test part).
  Their matching code is published only in part (the Falcon-3 title extractor
  used for the release is missing), so only the released links can be compared,
  not the method.
- **citematch, masked** (existing): identifiers deleted from the reference
  text, ResolveIds off. Measures matching from the other fields.
- **citematch, drop-in** (new; dev207 and test89 only): reference text as
  released, ResolveIds on, same chain and extractor (Gemma). This is how
  citematch runs in real use.

Every gold and silver reference carries a DOI or an arXiv identifier, and its
expected record comes from that identifier. Both releases saw the identifier.
A system that reads it is therefore correct almost by construction on these
sets. The drop-in run is not done on silver: silver keeps only references for
which ResolveIds finds one record from its own identifier, so a drop-in run
there is correct by definition.

## Expectations

**R1 — 2024 against 2022 (dev207, test89).** The 2024 release links more
references correctly than the 2022 release (103 on dev207), because it
extracts titles with an LLM and, by the description of its paper, counts a DOI
read from the reference as a link, while the 2022 code does not link
references that carry a DOI or URL (Section 4.1). Its precision stays at 90 %
or above, because it verifies the author list.

**R2 — 2024 against the masked chain (dev207, test89).** The 2024 release
links at least as many references correctly as the masked full chain (164 on
dev207, 75 on test89), because it can read the identifier that the masked chain
does not see. A lower count would mean that the 2024 release does not use the
identifiers in the reference text.

**R3 — drop-in against everything (dev207, test89).** The drop-in chain links
at least 190 of the 207 dev207 references correctly (92 %) and at least as many
as the 2024 release, because ResolveIds reads the identifier from which the
expected record was taken. Its misses are references whose identifier no
longer resolves in the current OpenAlex release (for example the 136 deleted
preprint records, Section 6.2.1) and that the chain then misses on the text.

**R4 — silver against 2024 (silver test part, masked chain only).** On the
silver entries that join with the 2024 release, the release links more
references correctly than the masked chain. On references whose masked
identifier was a DOI, it links at least 90 % correctly, because it counts the
DOI read from the string. Most of the 28,432 entries join (status found or
whitespace-only); join losses are reported, not hidden.

**R5 — what the comparison can show.** On these sets, a system that reads
identifiers wins by construction, so R1–R4 show how much each release uses
the identifiers, not how well it matches references without them. The
matching quality without identifiers is measured only by the masked chain
(Sections 7.1, 7.2); the released links have no masked counterpart.

## Note of 2026-11-18, added before any 2024 link was scored

R4 (silver test part against the 2024 release) was judged near-trivial on
2026-11-18, before the export was scored: the silver labels come from the
identifier of each reference (in the text for about 70 % of the test
references, only in a structured field for about 30 %), and the 2024 release
carries a layer of identifiers read from the references. The 2024 export
(received 2026-11-18) stores its links in three layers: `identifiers`,
`unarxive2022` (carried over) and `unarxive2024_falcon` (the new matcher).
R1–R5 are kept as written; they are judged per layer when the scores exist.
