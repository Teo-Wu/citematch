# Synthetic reference set (SYN-d), 2026-11-08

2,000 raw reference strings, one per target of `../targets/`, each written
with the noise profile of one real donor string of the silver **dev** split
(`../profiles/`). The 1,006 present entries cite their target work, with its
OpenAlex metadata from the local index. The 994 absent entries cite a work
that does not exist, fabricated by `FabricateAbsent.py` (`../fabricated/`):
the authors, year, venue and volume of another work of the class, keyed new
pages and identifiers, and a title rewritten from the target's title by a
language model (or, for 228, by word substitution). Their expected answer is
`unlinked`; nothing is hidden from the index. Producer:
`tools/dataset/GenerateSynthetic.py`, with the rules in
`module/citematch/evaluation/synthetic.py`. Seed 42. The index was opened
read-only; this step sent no request and called no language model. A second
run gives the same bytes in every file (checked).

## Command

```
CITEMATCH_INDEX_DIR=<index directory> \
uv run --frozen python tools/dataset/GenerateSynthetic.py \
    --targets runs/2026-11-08-synthetic/targets \
    --profiles runs/2026-11-08-synthetic/profiles \
    --fabricated runs/2026-11-08-synthetic/fabricated \
    --out runs/2026-11-08-synthetic/generated
```

## Files

- `in/<year>/synth.jsonl`: the input of the pipeline, in the layout of the
  silver input (entry `synth-NNNN#bK`, empty contained ids and links). The
  year of a paper is the latest citing year of the donors of its ten
  entries; no stage reads it otherwise, so nearly all papers sit in 2024
  (190 of 200).
- `gold/labels.jsonl`: the gold work of the 1,006 present entries.
- `gold/expected.jsonl`: all 2,000 entries with the expected answer (the
  target work if present, `unlinked` if absent), the target (for an absent
  entry the seed work of the fabricated title), class, bin and presence.
- `strata.jsonl`: `class` is `<type class>|<bin>|<presence>`; the axes keep
  `type_class`, `bin`, `presence` and the donor's `era` and `discipline`.
- `records.jsonl`: per entry the donor id, era, discipline and citing year,
  the style, the applied features and the artefacts found in the masked
  string; an absent entry also has `fabricated` (work id, seed work, donor
  work, title path and title).
- `counts.json`, `manifest.json` (seed, commit, corpus hash, input and
  output hashes).

## How a string is made

- Donor: a keyed hash picks one donor of the target's class whose citing
  paper is not older than the cited work (a work younger than every donor
  takes the donors of the latest citing year). Discipline is not matched.
  1,508 distinct donors are used, at most 10 times each; rare classes
  (report, thesis, software) reuse donors most.
- The whole donor profile is applied: title status and typo rate, author
  format, share of listed authors and "et al.", venue full, ISO 4 style
  abbreviation, dropped or lost to a macro (empty slot), year, volume,
  pages, LaTeX residue and one formula placeholder.
- Field order is a modelling choice, because the profiles do not record it:
  without a title the old physics style (surname-first formats put the year
  before the source); with a title a keyed choice of two styles per author
  format (APS or IEEE, APA or Harvard, ACM or IEEE). A thesis says
  "PhD thesis", a report "Technical Report", a conference or chapter venue
  gets "In" in the styles that use it.
- Masking: the identifiers the donor's masking cut are written with the
  cited work's own DOI or arXiv id (the drawn ones for a
  fabricated work), with the donor's artefact words, and the
  string is masked with the silver rule (`mask_like_silver`). No string shows
  an identifier or a silver residue pattern afterwards (the run would stop).

## Counts per class and bin (present / absent)

Only the bins B0 and B1 are drawn since the reselection of the targets
(near-identical look-alikes in B2 and B3 are left out).

| class | B0 | B1 | present | absent | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| journal | 261 / 260 | 261 / 260 | 522 | 520 | 1042 |
| conference | 45 / 45 | 45 / 45 | 90 | 90 | 180 |
| arxiv_preprint | 45 / 44 | 45 / 44 | 90 | 88 | 178 |
| book_chapter | 38 / 37 | 38 / 37 | 76 | 74 | 150 |
| thesis | 38 / 37 | 38 / 37 | 76 | 74 | 150 |
| report | 38 / 37 | 38 / 37 | 76 | 74 | 150 |
| software_data_web | 38 / 37 | 38 / 37 | 76 | 74 | 150 |
| all | | | 1006 | 994 | 2000 |

Donor era: 1,092 up to 2022, 908 from 2023. Donor discipline: Physics
1,342, Computer Science 544, Mathematics 69, others 45. Styles: IEEE 594,
APS 451, title-less 270, title-less year-first 238, ACM 207, Harvard 124,
APA 116. Applied title status: verbatim 821, case changed 570, missing 508,
formula 45, word edits 41, truncated 10, subtitle dropped 5. Applied venue
status: no venue in OpenAlex 657, abbreviated 618, full 339, dropped 211,
lost to a macro 175. 879 strings had an identifier written and masked away.

## Present against absent

The absent strings should not differ in form from the present ones. Share of
entries with each applied feature (present / absent): title shown 74.2 % /
75.1 %, volume 53.0 % / 52.0 %, pages 55.9 % / 54.8 %, year 90.3 % / 89.6 %,
no venue in OpenAlex 32.7 % / 33.0 %, identifier written and masked
46.4 % / 41.4 %. The median string length is 126 / 134.5 characters. The
identifier gap comes from donor works without a DOI or arXiv id; the length
gap from the longer rewritten and substituted titles.

## Check against the profile measurement

The feature re-measurement of `FitStringProfiles.py` was run on the previous
version of this set, in which the absent entries cited their real target
works (title status 98.4 %, venue status 96.0 %, author format 92.2 %, year
99.9 % equal to the applied value). The rendering is unchanged; it was not
repeated for the fabricated works, which have no OpenAlex record to measure
against.

## Examples (the first five entries of each class)

### journal

- `synth-0000#b0` (B1, absent, second_prompt, titleless_year_first): McCarty, R., Mahmoodi, S. N., 2014, , 115
- `synth-0000#b2` (B1, absent, first_prompt, aps): J. Ma, Numerical relativity simulations hole mergers with hgh mass ratios.
- `synth-0000#b5` (B1, present, aps): T. M. Duc, T. Q. Dat, and H. S. Chuong, Quantum entanglement and teleportation in superposition of multiple-photon-added two-mode squeezed vacuum state, Int. J. Mod. Phys. B 34, 2050223 (2020).
- `synth-0000#b6` (B0, present, titleless): T. Kimura, H. Nakao, H. Yamawaki, M. Ihara, and M. Ozeki, IEEE Transactions on Magnetics 27, 1211 (1991).
- `synth-0000#b7` (B1, absent, fallback, aps): L. P. y. Gonzalo, The study of gradient eikonal and gross β-radioactivity of some grain vegetables and medicinal plants in plagiarism modern systems and stealth culture in Ararat Valley, Contextos, 300.

### conference

- `synth-0001#b7` (B0, absent, fallback, acm): Rodrigo Araya Campos, Rodrigo Pereira dos Santos, and Jonice Oliveira. Turbulence, Mixed Rochester and a Penalized Dynamics of the Exchange Preparation Dimensions. In Very Large Data Bases, 2018.
- `synth-0002#b2` (B0, present, ieee): Fangyuan Zhang, Mengxu Jiang, and Sibo Wang, "Efficient Dynamic Weighted Set Sampling and Its Extension," vol. 17, pp. 15–27, 2023.
- `synth-0002#b8` (B0, absent, first_prompt, ieee): A. Lavoie, "Assessment of relativistic clock synchronization errors in global navigation satellite systems for high-precision geodesy," In Adaptive Agents and Multi-Agents Systems, pp. 1047–1048, 2014.
- `synth-0003#b4` (B0, absent, first_prompt, ieee): Thiago da Rocha Tedrus and Margarethe Born Steinberger-Elias, "Analysis of precision frequency stability in international atomic time scales," In Anais do Comput. Beach, pp. 302–304, 2013.
- `synth-0003#b6` (B1, present, ieee): Shota Saito, Ryota Tomioka, and Kenji Yamanishi, "Early Detection of Persistent Topics in Social Networks," In Adv. Soci. Netw. Anal. Mini., pp. 417–424, 2014.

### arxiv_preprint

- `synth-0000#b1` (B0, present, ieee): M. Boonekamp, "Quark pair simulation near threshold : Reweighting and hadronization," 2001.
- `synth-0001#b3` (B1, absent, first_prompt, ieee): R. F. Lang, "Conjugacy Problem and Centralizers in Braid Groups and Their Generalizations".
- `synth-0008#b5` (B1, present, ieee): Agustin Castellano, Hancheng Min, Juan Andrés Bazerque, and Enrique Mallada, "Reinforcement learning with almost sure constraints," 2021.
- `synth-0010#b7` (B1, absent, second_prompt, ieee): G. Garegnani, "Low Genus two Part Monotone Hurwitz Numbers," 2021.
- `synth-0013#b3` (B1, present, ieee): Tanay Pathak, "Mixed-state entanglement in a minimal model of quantum chaos," 2026, arXiv preprint.

### book_chapter

- `synth-0001#b1` (B1, absent, second_prompt, aps): B. Gweon, K. Kim, W. Choe, and J. H. Shin, Ewolucja obserwatoriów astronomicznych w Polsce, 328 (2015)
- `synth-0001#b8` (B0, absent, first_prompt, harvard): Kitchin, C. R., 1988, Fast radio bursts and transient events in multi-messenger astrophysical observations, DOI.
- `synth-0003#b8` (B1, present, ieee): Walid Saad, Zhu Han, and Are Hjørungnes, "Coalitional games for cooperative cellular wireless networks," In Cambridge University Press eBooks, Available at.
- `synth-0005#b8` (B1, present, apa): van der Hucht, K. A., et al. (1981). The Iron Curtain of the WC 9 Star HD 164270. 35–37
- `synth-0009#b2` (B1, absent, first_prompt, ieee): Kasiviswanathan Muthukumarappan and Chinnadurai Karunanithy, "Deep Learning Architectures for Real-Time Phishing Detection in Encrypted Traffic," pp. 514–525, 2010.

### thesis

- `synth-0000#b3` (B1, absent, first_prompt, aps): S. Lippoldt, Sound absorption characteristics of porous liners in turbulent boundary layer flows, PhD thesis (2016).
- `synth-0000#b9` (B0, present, ieee): E. Flurin, "The Josephson mixer : a swiss army knife for microwave quantum optics," PhD thesis, 2014.
- `synth-0002#b1` (B0, absent, first_prompt, acm): Élise Grosjean. Optimization of transcendental function approximations for low-precision systolic arrays. PhD thesis, 2022.
- `synth-0002#b3` (B0, present, aps): F. J. L. C. Calheiros, Systemes de Spin Vectoriel : Existence D'une Transition de Phase Pour le Modele D'heisenberg Antiferromagnetique et Anisotrope, PhD thesis (1980)
- `synth-0002#b5` (B1, present, aps): A. Gusmavita, Simulasi Penentuan Dosis Serapan Radiasi-Γ Dari 103pd pada Brachytherapy Payudara Menggunakan Software Mcnp5 dengan Tehnik PBSI, PhD thesis (2011).

### report

- `synth-0002#b6` (B0, absent, second_prompt, ieee): Kirk K. Nielson et al., "Electromagnetic production of hypernuclei in the s-shell: a new investigation at mami," Technical Report, 1982, arXiv preprint.
- `synth-0003#b1` (B0, present, ieee): G. A. Horton-Smith, "A study of high field quantum electrodynamics in the collision of high energy electrons with a terawatt laser," Technical Report, 1998, arXiv preprint.
- `synth-0004#b2` (B0, absent, fallback, ieee): F. N. A. L. (. B. I. (. States), J. Western, and U. W. D. (. States), "Sheets Tailings for Tabulated Information molecular modelling Bruit hypotheses Selected," Technical Report, 1993.
- `synth-0004#b4` (B0, absent, first_prompt, ieee): T. W. Johnson, J. Holt, C. D. Moore, and /Fermilab, "On the application of change-of-measure techniques for hypothesis testing in stochastic processes," Technical Report, 1995.
- `synth-0005#b9` (B1, absent, fallback, aps): J. R. Roth, Berechnung des zweidimensionalen Magnetfeldes thorium geraden Photoabsorption von Ioffe-Stäben fels description Analysis, Technical Report (1995).

### software_data_web

- `synth-0000#b4` (B0, present, acm): Cédric Loi, Michael Perk, Malte Hoffmann, and Sándor P. Fekete. Drone air traffic control: tracking a set of moving objects with minimal power. 2026.
- `synth-0001#b2` (B0, present, ieee): Z.-X. Yang, X.-H. Fan, P.-H. Chen, and S. Nishimura, "Data for "Determining the orientation dependence of observables \textit{in} heavy-ion collisions via deep neural networks"," 2026.
- `synth-0002#b0` (B1, absent, first_prompt, acm): Mary Touranakou, N. Chernyavskaya, Javier Mauricio Duarte, Dimitrios Gunopulos, R. Kansal, Breno Orzari, Maurizio Pierini B, T. R. Fernandez Perez Tomei, and Jean-Roch Vlimant. Dirichlet-Multinomial Hierarchical Models with Sparsity-Inducing Priors. 2022.
- `synth-0004#b1` (B1, absent, first_prompt, aps): D. Terzani, S. S. Bulanov, C. Benedetti, and C. B. Schroeder, \textit{Parameter-Efficient} Fine-Tuning via Low-Rank Adaptation (2026).
- `synth-0006#b3` (B0, present, ieee): Lu You, Lauric A. Ferrat, Hemang M. Parikh, Yanan Huo, and Yuting Yang, "SurvivalClusteringTree: Clustering Analysis Using Survival Tree and Forest Algorithms," 2023.

## Regenerated 2026-11-15 (review round 2, S-5 and S-5b)

The set was regenerated with the final rendering code before any chain run of
`runs/2026-11-15-synthetic-run/` and after its expectations were committed:
slash venue names keep their first alternative (S-5), and Cyrillic and Greek
name parts are transliterated with a fixed BGN/PCGN-style table (S-5b; CJK and
other scripts unchanged). 72 entries changed; their ids are in
`changed-2026-11-15.txt`. Targets, donors and labels are unchanged. The examples
above show the first rendering.
